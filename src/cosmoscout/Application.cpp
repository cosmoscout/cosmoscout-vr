////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-License-Identifier: MIT

#include "Application.hpp"

#include "../cs-core/DragNavigation.hpp"
#include "../cs-core/GraphicsEngine.hpp"
#include "../cs-core/GuiManager.hpp"
#include "../cs-core/InputManager.hpp"
#include "../cs-core/PluginBase.hpp"
#include "../cs-core/Settings.hpp"
#include "../cs-core/SolarSystem.hpp"
#include "../cs-core/TimeControl.hpp"
#include "../cs-graphics/MouseRay.hpp"
#include "../cs-gui/GuiItem.hpp"
#include "../cs-gui/WebView.hpp"
#include "../cs-scene/CelestialSurface.hpp"
#include "../cs-utils/Downloader.hpp"
#include "../cs-utils/FrameStats.hpp"
#include "../cs-utils/convert.hpp"
#include "../cs-utils/filesystem.hpp"
#include "../cs-utils/logger.hpp"
#include "../cs-utils/utils.hpp"
#include "GetSelectionStateNode.hpp"
#include "ObserverNavigationNode.hpp"
#include "logger.hpp"
#include "x11utils.hpp"

#include <VistaBase/VistaTimeUtils.h>
#include <VistaInterProcComm/Cluster/VistaClusterDataSync.h>
#include <VistaKernel/Cluster/VistaClusterMode.h>
#include <VistaKernel/DisplayManager/SDL2WindowImp/VistaSDL2WindowingToolkit.h>
#include <VistaKernel/DisplayManager/VistaDisplayManager.h>
#include <VistaKernel/EventManager/VistaEventManager.h>
#include <VistaKernel/EventManager/VistaSystemEvent.h>
#include <VistaKernel/GraphicsManager/VistaSceneGraph.h>
#include <VistaKernel/GraphicsManager/VistaTransformNode.h>
#include <VistaKernel/InteractionManager/VistaInteractionManager.h>
#include <VistaKernel/VistaSystem.h>
#include <VistaOGLExt/VistaShaderRegistry.h>

#include <chrono>
#include <format>
#include <fstream>
#include <memory>
#include <ranges>

////////////////////////////////////////////////////////////////////////////////////////////////////

#ifdef __linux__
#define OPENLIB(libname) dlopen((libname), RTLD_LAZY) // NOLINT
#define LIBFUNC(handle, fn) dlsym((handle), (fn))     // NOLINT
#define CLOSELIB(handle) dlclose((handle))            // NOLINT
#define LIBERROR() dlerror()                          // NOLINT
#define LIBFILETYPE ".so"                             // NOLINT
#define PLUGIN_PATH "../share/plugins/"               // NOLINT
#else
#define OPENLIB(libname) LoadLibrary((libname))                     // NOLINT
#define LIBFUNC(handle, fn) GetProcAddress((HMODULE)(handle), (fn)) // NOLINT
#define CLOSELIB(handle) FreeLibrary((HMODULE)(handle))             // NOLINT
#define LIBERROR() GetLastError()                                   // NOLINT
#define LIBFILETYPE ".dll"                                          // NOLINT
#define PLUGIN_PATH "..\\share\\plugins\\"                          // NOLINT
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

Application::Application(std::shared_ptr<cs::core::Settings> settings)
    : mSettings(std::move(settings)) {

  mSettings->onLoad().connect([this]() { onLoad(); });
}

////////////////////////////////////////////////////////////////////////////////////////////////////

Application::~Application() = default;

////////////////////////////////////////////////////////////////////////////////////////////////////

bool Application::Init(VistaSystem* pVistaSystem) {

#ifdef HAVE_X11
  // Setup window Icon and Title on X11. Freeglut does not support setting a window's icon on X11.
  // It also does not set the XClassHint which is required to properly show the application's name
  // in various places.
  auto* sdl2WindowingToolkit = dynamic_cast<VistaSDL2WindowingToolkit*>(
      GetVistaSystem()->GetDisplayManager()->GetWindowingToolkit());

  // We start with a quick check whether we are actually using freeglut.
  if (sdl2WindowingToolkit) {

    // Set the icon.
    x11utils::setAppIcon("../share/resources/icons/icon.png");

    // Set the title.
    auto window       = GetVistaSystem()->GetDisplayManager()->GetWindowsConstRef().begin()->second;
    std::string title = window->GetWindowProperties()->GetTitle();
    x11utils::setXClassHint(title);
  }
#endif

  // Make sure that our shaders are found by ViSTA.
  VistaShaderRegistry::GetInstance().AddSearchDirectory("../share/resources/shaders");

  // First we create all our core classes.
  mInputManager   = std::make_shared<cs::core::InputManager>(mSettings);
  mGraphicsEngine = std::make_shared<cs::core::GraphicsEngine>(mSettings);
  mGuiManager     = std::make_shared<cs::core::GuiManager>(mSettings, mInputManager);
  mSceneSync =
      std::unique_ptr<IVistaClusterDataSync>(GetVistaSystem()->GetClusterMode()->CreateDataSync());
  mTimeControl = std::make_shared<cs::core::TimeControl>(mSettings);
  mSolarSystem = std::make_shared<cs::core::SolarSystem>(mSettings, mGraphicsEngine, mTimeControl);
  mDragNavigation =
      std::make_unique<cs::core::DragNavigation>(mSolarSystem, mInputManager, mTimeControl);

  // The ObserverNavigationNode is used by several DFN networks to move the celestial observer.
  VdfnNodeFactory* pNodeFactory = VdfnNodeFactory::GetSingleton();
  pNodeFactory->SetNodeCreator( // NOLINTNEXTLINE: TODO is this a memory leak?
      "ObserverNavigationNode", new ObserverNavigationNodeCreate(mSolarSystem.get()));
  pNodeFactory->SetNodeCreator( // NOLINTNEXTLINE: TODO is this a memory leak?
      "GetSelectionStateNode", new GetSelectionStateNodeCreate(mInputManager.get()));

  // Setup user interface callbacks.
  registerGuiCallbacks();

  // initialize the mouse pointer state ------------------------------------------------------------

  mSettings->pEnableMouseRay.connectAndTouch([this](bool enable) {
    // If we are running on freeglut, we can hide the mouse pointer when the mouse ray should be
    // shown. This is determined by the settings key "enableMouseRay".
    auto* windowingToolkit = dynamic_cast<VistaSDL2WindowingToolkit*>(
        GetVistaSystem()->GetDisplayManager()->GetWindowingToolkit());

    if (windowingToolkit) {
      for (auto const& window : GetVistaSystem()->GetDisplayManager()->GetWindows()) {
        windowingToolkit->SetCursorIsEnabled(window.second, !enable);
      }
    }

    // If the settings key "enableMouseRay" is set to true, we add a cone geometry to the
    // SELECTION_NODE. The SELECTION_NODE is controlled by the users input device (via the DFN).
    if (enable) {
      mMouseRay = std::make_unique<cs::graphics::MouseRay>();
    } else {
      mMouseRay.reset();
      cs::core::GuiManager::setCursor(cs::gui::Cursor::ePointer);
    }
  });

  // Initialize some gui components
  mSettings->pEnableSensorSizeControl.connectAndTouch([this](bool enable) {
    mGuiManager->getGui()->callJavaScript(
        "CosmoScout.gui.hideElement", "#enableSensorSizeControl", !enable);
  });

  mSettings->pSpiceKernel.connect([](auto /*unused*/) {
    logger().warn("Reloading the SPICE kernels at runtime is not yet supported!");
  });

  mGuiManager->enableLoadingScreen(true);

  // open plugins ----------------------------------------------------------------------------------
  for (auto const& plugin : mSettings->mPlugins) {
    openPlugin(plugin.first);
  }

  return VistaFrameLoop::Init(pVistaSystem);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::Quit() {

  // Do not attempt to print anything to the on-screen console.
  cs::utils::onLogMessage().disconnect(mOnMessageConnection);

  // De-init all plugins first.
  for (auto const& plugin : mPlugins) {
    plugin.second.mPlugin->deInit();
  }

  // Then close all plugins.
  for (auto const& plugin : mPlugins) {
    closePlugin(plugin.first);
  }

  mPlugins.clear();

  // Then unload SPICE.
  mSolarSystem->deinit();

  // Make sure all shared pointers have been cleared nicely. Print a warning if some references are
  // still hanging around.
  mDragNavigation.reset();

  auto assertCleanUp = [](std::string const& name, size_t count) {
    if (count > 1) {
      logger().warn(
          "Failed to properly cleanup the Application: Use count of '{}' is {} but should be 0.",
          name, count - 1);
    }
  };

  unregisterGuiCallbacks();

  assertCleanUp("mSolarSystem", mSolarSystem.use_count());
  mSolarSystem.reset();

  assertCleanUp("mTimeControl", mTimeControl.use_count());
  mTimeControl.reset();

  assertCleanUp("mGuiManager", mGuiManager.use_count());
  mGuiManager.reset();

  assertCleanUp("mGraphicsEngine", mGraphicsEngine.use_count());
  mGraphicsEngine.reset();

  assertCleanUp("mInputManager", mInputManager.use_count());
  mInputManager.reset();

  VistaFrameLoop::Quit();
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::FrameUpdate() {

  // The FrameStats are used to measure the time individual parts of the frame loop require.
  cs::utils::FrameStats::get().startFrame();

  // Increase the frame count once every frame.
  ++m_iFrameCount;

  // At the beginning of each frame, the slaves (if any) are synchronized with the master.
  {
    cs::utils::FrameStats::ScopedTimer timer("ClusterMode StartFrame");
    m_pClusterMode->StartFrame();
  }

  // Emit vista events.
  if (m_pClusterMode->GetIsLeader()) {
    cs::utils::FrameStats::ScopedTimer timer("Emit VistaSystemEvents");
    EmitSystemEvent(VistaSystemEvent::VSE_POSTGRAPHICS);
    EmitSystemEvent(VistaSystemEvent::VSE_PREAPPLICATIONLOOP);
    EmitSystemEvent(VistaSystemEvent::VSE_UPDATE_INTERACTION);
    EmitSystemEvent(VistaSystemEvent::VSE_UPDATE_DISPLAYS);
    EmitSystemEvent(VistaSystemEvent::VSE_POSTAPPLICATIONLOOP);
    EmitSystemEvent(VistaSystemEvent::VSE_UPDATE_DELAYED_INTERACTION);
    EmitSystemEvent(VistaSystemEvent::VSE_PREGRAPHICS);
  }

  // update vista classes --------------------------------------------------------------------------

  {
    cs::utils::FrameStats::ScopedTimer timer("ClusterMode ProcessFrame");
    m_pClusterMode->ProcessFrame();
  }

  {
    cs::utils::FrameStats::ScopedTimer timer("ClusterMode EndFrame");
    m_pClusterMode->EndFrame();
  }

  {
    cs::utils::FrameStats::ScopedTimer timer("AvgLoopTime RecordTime");
    m_pAvgLoopTime->RecordTime();
  }

  // loading and saving ----------------------------------------------------------------------------

  if (!mSettingsToSave.empty()) {
    try {
      mSettings->saveToFile(mSettingsToSave);
      mGuiManager->getGui()->callJavaScript("CosmoScout.notifications.print", "Saved",
          "Scene saved: '" + mSettingsToSave + "'", "archive");
    } catch (std::exception const& e) {
      logger().warn("Failed to save settings to '{}': {}", mSettingsToSave, e.what());
      mGuiManager->getGui()->callJavaScript("CosmoScout.notifications.print", "Error",
          "Failed to save scene: '" + std::string(e.what()) + "'", "error");
    }
    mSettingsToSave = "";
  }

  if (!mSettingsToLoad.empty()) {
    try {
      mSettings->loadFromFile(mSettingsToLoad);
      mGuiManager->getGui()->callJavaScript("CosmoScout.notifications.print", "Loaded",
          "Scene loaded: '" + mSettingsToLoad + "'", "open_in_browser");
    } catch (std::exception const& e) {
      logger().warn("Failed to load settings from '{}': {}", mSettingsToLoad, e.what());
      mGuiManager->getGui()->callJavaScript("CosmoScout.notifications.print", "Error",
          "Failed to load scene: '" + std::string(e.what()) + "'", "error");
    }
    mSettingsToLoad = "";

    // Unload all plugins we do not need anymore.
    for (auto const& plugin : mPlugins) {
      if (mSettings->mPlugins.find(plugin.first) == mSettings->mPlugins.end()) {
        mPluginsToUnload.insert(plugin.first);
      }
    }

    // Load all plugins which were not loaded before.
    for (auto const& plugin : mSettings->mPlugins) {
      if (mPlugins.find(plugin.first) == mPlugins.end()) {
        mPluginsToLoad.insert(plugin.first);
      }
    }
  }

  // hot-reloading of plugins ----------------------------------------------------------------------

  for (auto const& plugin : mPluginsToUnload) {
    deinitPlugin(plugin);
    closePlugin(plugin);
  }
  mPluginsToUnload.clear();

  for (auto const& plugin : mPluginsToLoad) {
    openPlugin(plugin);
    initPlugin(plugin);
  }
  mPluginsToLoad.clear();

  // download datsets at application startup -------------------------------------------------------

  // At frame 25 we start to download datasets. This ensures that the loading screen is actually
  // already visible.
  int32_t const waitFrames = 25;
  if (GetFrameCount() == waitFrames) {
    if (!mSettings->mDownloadData.empty()) {
      // Download datasets in parallel. We use 10 threads to download the data.
      mDownloader = std::make_unique<cs::utils::Downloader>(10);
      for (auto const& download : mSettings->mDownloadData) {
        mDownloader->download(download.mUrl, download.mFile);
      }

      // If all files were already downloaded, this could have gone quite quickly...
      if (mDownloader->hasFinished()) {
        mDownloadedData = true;
        mDownloader.reset(nullptr);
      } else {
        // Show to the user what's going on.
        mGuiManager->setLoadingScreenStatus("Downloading data...");
      }

    } else {
      // There are actually no datasets to download, so we can just set mDownloadedData to true.
      mDownloadedData = true;
    }
  }

  // Until everything is downloaded, update the progressbar accordingly.
  if (!mDownloadedData && mDownloader) {
    mGuiManager->setLoadingScreenProgress(static_cast<float>(mDownloader->getProgress()), false);
  }

  // Once the data download has finished, we can delete our downloader.
  if (!mDownloadedData && mDownloader && mDownloader->hasFinished()) {
    mDownloadedData = true;
    mDownloader.reset(nullptr);
  }

  // If all data is available, we can initialize the SolarSystem. This can only be done after the
  // data download, as it requires SPICE kernels which might be part of the download.
  if (mDownloadedData && !mSolarSystem->getIsInitialized()) {
    try {
      mSolarSystem->init(mSettings->pSpiceKernel.get());
    } catch (std::runtime_error const& e) {
      logger().error("Failed to initialize the SolarSystem: {}", e.what());
      Quit();
    }

    // Now that SPICE is loaded, we can connect several parts of the application together.
    connectSlots();

    // Store the frame at which we should start loading the plugins.
    mStartPluginLoadingAtFrame = GetFrameCount();
  }

  // load plugins at application startup -----------------------------------------------------------

  // Once all data has been downloaded and the SolarSystem has been initialized, we can start
  // loading the plugins.
  if (mDownloadedData && !mLoadedAllPlugins) {

    // Before loading the first plugin and between loading the individual plugins, we will draw some
    // frames. This allows the loading screen to update the status message and move the progress
    // bar. For now, we wait a hard-coded number of 25 frames before and between loading of the
    // plugins.
    const int32_t cLoadingDelay = 25;

    // Every 25th frame something happens. At frame X we will show the name of the plugin on the
    // loading screen which will be loaded at frame X+25. At frame X+25 we will load the according
    // plugin and also update the loading screen to display the name of the plugin which is going to
    // be loaded at frame X+50. And so on.
    if (((GetFrameCount() - mStartPluginLoadingAtFrame) % cLoadingDelay) == 0) {

      // Calculate the index of the plugin which should be loaded this frame.
      int32_t pluginToLoad = (GetFrameCount() - mStartPluginLoadingAtFrame) / cLoadingDelay - 1;

      if (pluginToLoad >= 0 && pluginToLoad < static_cast<int32_t>(mPlugins.size())) {

        // Get an iterator pointing to the plugin handle.
        auto plugin = mPlugins.begin();
        std::advance(plugin, pluginToLoad);

        initPlugin(plugin->first);

      } else if (pluginToLoad == static_cast<int32_t>(mPlugins.size())) {

        logger().info("Ready for Takeoff!");

        // Once all plugins have been loaded, we set a boolean indicating this state.
        mLoadedAllPlugins = true;

        // Update the loading screen status.
        mGuiManager->setLoadingScreenStatus("Ready for Takeoff");
        mGuiManager->setLoadingScreenProgress(100.F, true);

        // We will keep the loading screen active for some frames, as the first frames are usually a
        // bit choppy as data is uploaded to the GPU.
        mHideLoadingScreenAtFrame = GetFrameCount() + cLoadingDelay;

        // Call code which has to be executed whenever the settings are reloaded.
        onLoad();
      }

      // If there is a plugin going to be loaded after the next cLoadingDelay frames, display its
      // name on the loading screen and update the progress accordingly.
      if (pluginToLoad + 1 < static_cast<int32_t>(mPlugins.size())) {
        auto plugin = mPlugins.begin();
        std::advance(plugin, pluginToLoad + 1);
        mGuiManager->setLoadingScreenStatus("Loading " + plugin->first + " ...");
        mGuiManager->setLoadingScreenProgress(
            100.F * static_cast<float>(pluginToLoad + 1) / mPlugins.size(), true);
      }
    }
  }

  // Main classes are only updated once all plugins have been loaded.
  if (mLoadedAllPlugins) {

    // Hide the loading screen after several frames.
    if (GetFrameCount() == mHideLoadingScreenAtFrame) {
      mGuiManager->enableLoadingScreen(false);
    }

    // update CosmoScout VR classes ----------------------------------------------------------------

    // Update the InputManager.
    {
      cs::utils::FrameStats::ScopedTimer timer(
          "Update InputManager", cs::utils::FrameStats::TimerMode::eCPU);
      mInputManager->update();
    }

    // Update the TimeControl.
    {
      cs::utils::FrameStats::ScopedTimer timer(
          "Update TimeControl", cs::utils::FrameStats::TimerMode::eCPU);
      mTimeControl->update();
    }

    // Update the navigation, SolarSystem and scene scale.
    {
      cs::utils::FrameStats::ScopedTimer timer(
          "Update SolarSystem", cs::utils::FrameStats::TimerMode::eCPU);

      // It may be that our observer is in a SPICE frame we do not have data for. If this is the
      // case, this call will bring it back to Solar System Barycenter / J2000 which should be
      // always available.
      if (mLastUpdateSimulationTime != std::numeric_limits<double>::max()) {
        mSolarSystem->fixObserverFrame(mLastUpdateSimulationTime);
      }

      // We store here the simulation time of this frame for the next one. This is used above to
      // reset the observer with SolarSystem::fixObserverFrame() if there is not enough SPICE data
      // loaded to compute the observer's position in the current frame.
      mLastUpdateSimulationTime = mTimeControl->pSimulationTime.get();

      try {
        mDragNavigation->update();
      } catch (std::runtime_error const& e) {
        logger().warn("Failed to update navigation: {}", e.what());
      }

      try {
        mSolarSystem->updateObserverFrame();
      } catch (std::runtime_error const& e) {
        logger().warn("Failed to update observer frame: {}", e.what());
      }

      try {
        mSolarSystem->updateSceneScale();
      } catch (std::runtime_error const& e) {
        logger().warn("Failed to update scene scale: {}", e.what());
      }

      try {
        mSolarSystem->update();
      } catch (std::runtime_error const& e) {
        logger().warn("Failed to update Solar System: {}", e.what());
      }
    }

    // Update the individual plugins.
    {
      cs::utils::FrameStats::ScopedTimer timer("Update Plugins");
      for (auto const& plugin : mPlugins) {
        cs::utils::FrameStats::ScopedTimer timer("Update " + plugin.first);

        try {
          plugin.second.mPlugin->update();
        } catch (std::runtime_error const& e) {
          logger().warn("Failed to update plugin '{}': {}", plugin.first, e.what());
        }
      }
    }

    // Synchronize the observer position and simulation time across the network.
    {
      cs::utils::FrameStats::ScopedTimer timer(
          "Scene Sync", cs::utils::FrameStats::TimerMode::eCPU);

      struct SyncMessage {
        glm::dvec3 mPosition;
        glm::dquat mRotation;
        double     mScale;
        double     mTime;
      } syncMessage{};

      syncMessage.mPosition = mSolarSystem->getObserver().getPosition();
      syncMessage.mRotation = mSolarSystem->getObserver().getRotation();
      syncMessage.mScale    = mSolarSystem->getObserver().getScale();
      syncMessage.mTime     = mTimeControl->pSimulationTime.get();

      std::string frame(mSolarSystem->getObserver().getFrameName());
      std::string center(mSolarSystem->getObserver().getCenterName());

      {
        std::vector<VistaType::byte> data(sizeof(SyncMessage));
        std::memcpy(&data[0], &syncMessage, sizeof(SyncMessage));
        mSceneSync->SyncData(data);
        std::memcpy(&syncMessage, &data[0], sizeof(SyncMessage));
      }

      mSceneSync->SyncData(frame);
      mSceneSync->SyncData(center);

      mSolarSystem->getObserver().setFrameName(frame);
      mSolarSystem->getObserver().setCenterName(center);

      mSolarSystem->getObserver().setPosition(syncMessage.mPosition);
      mSolarSystem->getObserver().setRotation(syncMessage.mRotation);
      mSolarSystem->getObserver().setScale(syncMessage.mScale);

      mTimeControl->pSimulationTime = syncMessage.mTime;
    }

    // Update the GraphicsEngine.
    {
      cs::utils::FrameStats::ScopedTimer timer("Update Graphics Engine");
      mGraphicsEngine->update(glm::normalize(mSolarSystem->pSunPosition.get()));
    }
  }

  // Update the user interface.
  {
    cs::utils::FrameStats::ScopedTimer timer("Update User Interface");

    // Call update on all APIs
    if (mLoadedAllPlugins) {
      mGuiManager->getGui()->callJavaScript("CosmoScout.update");
    }

    if (mSolarSystem->pActiveObject.get()) {

      // Update the user's position display in the status bar.
      auto*               pSG = GetVistaSystem()->GetGraphicsManager()->GetSceneGraph();
      VistaTransformNode* pTrans =
          dynamic_cast<VistaTransformNode*>(pSG->GetNode("Platform-User-Node"));

      auto vWorldPos = glm::vec4(1);
      pTrans->GetWorldPosition(vWorldPos.x, vWorldPos.y, vWorldPos.z);

      auto radii = mSolarSystem->pActiveObject.get()->getRadii();
      auto vPlanetPos =
          glm::inverse(mSolarSystem->pActiveObject.get()->getObserverRelativeTransform()) *
          vWorldPos;
      auto   polar         = cs::utils::convert::cartesianToLngLatHeight(vPlanetPos.xyz(), radii);
      double surfaceHeight = 0.0;

      if (mSolarSystem->pActiveObject.get()->getSurface()) {
        surfaceHeight = mSolarSystem->pActiveObject.get()->getSurface()->getHeight(polar.xy());
      }

      double heightDiff = polar.z / mSettings->mGraphics.pHeightScale.get() - surfaceHeight;

      if (!std::isnan(polar.x) && !std::isnan(polar.y) && !std::isnan(heightDiff)) {
        mGuiManager->getGui()->executeJavaScript(
            std::format("CosmoScout.state.observerLngLatHeight = [{}, {}, {}]",
                cs::utils::convert::toDegrees(polar.x), cs::utils::convert::toDegrees(polar.y),
                heightDiff));
      }

      // Update the compass in the header bar.
      try {
        auto rot = mSolarSystem->getObserver().getRelativeRotation(
            mTimeControl->pSimulationTime.get(), *mSolarSystem->pActiveObject.get());
        glm::dvec4 up(0.0, 1.0, 0.0, 0.0);
        glm::dvec4 north = rot * up;
        north.z          = 0.0;

        double angle = std::acos(glm::dot(up, glm::normalize(north)));
        if (north.x < 0.0) {
          angle = -angle;
        }

        mGuiManager->getGui()->callJavaScript("CosmoScout.timeline.setNorthDirection", angle);

      } catch (std::exception const& e) {
        // Getting the relative transformation may fail due to insufficient SPICE data.
        logger().warn("Failed to update UI compass: {}", e.what());
      }
    }

    mGuiManager->update();
  }

  // update vista classes --------------------------------------------------------------------------

  {
    cs::utils::FrameStats::ScopedTimer timer("Rendering");
    m_pDisplayManager->DrawFrame();
  }

  {
    cs::utils::FrameStats::ScopedTimer timer("ClusterMode SwapSync");
    m_pClusterMode->SwapSync();
  }

  // Measure frame time until here. If we moved this farther down, we would also measure the
  // vertical synchronization delay, which would result in wrong timings.
  cs::utils::FrameStats::get().endFrame();

  {
    cs::utils::FrameStats::ScopedTimer timer("Display Frame");
    m_pDisplayManager->DisplayFrame();
  }

  {
    cs::utils::FrameStats::ScopedTimer timer("FrameRate RecordTime");
    m_pFrameRate->RecordTime();
  }

  if (mQuitRequested) {
    Quit();
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::testLoadAllPlugins() {

  auto plugins = cs::utils::filesystem::listFiles(PLUGIN_PATH);

  for (auto const& plugin : plugins) {
    if (cs::utils::endsWith(plugin, ".so") || cs::utils::endsWith(plugin, ".dll")) {
      // Clear errors.
      LIBERROR();

      COSMOSCOUT_LIBTYPE pluginHandle = OPENLIB(plugin.c_str());

      if (pluginHandle) {
        cs::core::PluginBase* (*pluginConstructor)(){};
        pluginConstructor = // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
            reinterpret_cast<cs::core::PluginBase* (*)()>(LIBFUNC(pluginHandle, "create"));

        if (pluginConstructor) {
          logger().info("Plugin '{}' found.", plugin);
        } else {
          logger().warn("Failed to load plugin '{}': Plugin has no 'create' method.", plugin);
        }

      } else {
        logger().warn("Failed to load plugin '{}': {}", plugin, LIBERROR());
      }
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::onLoad() {

  // First unload all plugins which are not required anymore.
  for (auto const& plugin : mPlugins) {
    if (mSettings->mPlugins.find(plugin.first) == mSettings->mPlugins.end()) {
      deinitPlugin(plugin.first);
      closePlugin(plugin.first);
    }
  }

  // Then load new plugins.
  for (auto const& plugin : mSettings->mPlugins) {
    if (mPlugins.find(plugin.first) == mPlugins.end()) {
      openPlugin(plugin.first);
      initPlugin(plugin.first);
    }
  }

  // Move the observer to the new position.
  mSolarSystem->flyObserverTo(mSettings->mObserver.pCenter.get(), mSettings->mObserver.pFrame.get(),
      mSettings->mObserver.pPosition.get(), mSettings->mObserver.pRotation.get(), 5.0);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::openPlugin(std::string const& name) {
  auto plugin = mPlugins.find(name);

  if (plugin == mPlugins.end()) {
    try {

#ifdef __linux__
      std::string path = PLUGIN_PATH "lib" + name + ".so";
#else
      std::string path = PLUGIN_PATH + name + ".dll";
#endif

      // Clear errors.
      LIBERROR();

      COSMOSCOUT_LIBTYPE pluginHandle = OPENLIB(path.c_str());

      if (pluginHandle) {
        cs::core::PluginBase* (*pluginConstructor)(){};
        pluginConstructor = // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
            reinterpret_cast<cs::core::PluginBase* (*)()>(LIBFUNC(pluginHandle, "create"));

        logger().info("Opening plugin '{}'.", name);

        // Actually call the plugin's constructor and add the returned pointer to out list.
        mPlugins.insert(std::pair<std::string, Plugin>(name, {pluginHandle, pluginConstructor()}));
      } else {
        logger().warn("Failed to load plugin '{}': {}", name, LIBERROR());
      }
    } catch (std::exception const& e) {
      logger().warn("Failed to load plugin '{}': {}", name, e.what());
    }
  } else {
    logger().warn("Cannot open plugin '{}': Plugin is already opened!", name);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::initPlugin(std::string const& name) {
  auto plugin = mPlugins.find(name);

  if (plugin != mPlugins.end()) {
    if (!plugin->second.mIsInitialized) {

      // First provide the plugin with all required class instances.
      plugin->second.mPlugin->setAPI(mSettings, mSolarSystem, mGuiManager, mInputManager,
          GetVistaSystem()->GetGraphicsManager()->GetSceneGraph(), mGraphicsEngine, mTimeControl);

      // Then do the actual initialization. This may actually take a while and the application will
      // become unresponsive in the meantime.
      try {
        plugin->second.mPlugin->init();
        plugin->second.mIsInitialized = true;

        // Plugin finished loading -> init its custom components.
        mGuiManager->getGui()->callJavaScript("CosmoScout.gui.initInputs");
      } catch (std::exception const& e) {
        logger().warn("Failed to initialize plugin '{}': {}", plugin->first, e.what());
      }
    } else {
      logger().warn("Cannot initialize plugin '{}': Plugin is already initialized!", name);
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::deinitPlugin(std::string const& name) {
  auto plugin = mPlugins.find(name);

  if (plugin != mPlugins.end()) {
    if (plugin->second.mIsInitialized) {
      plugin->second.mPlugin->deInit();
      plugin->second.mIsInitialized = false;
    } else {
      logger().warn("Cannot deinitialize plugin '{}': Plugin is not initialized!", name);
    }
  } else {
    logger().warn("Cannot unload plugin '{}': No plugin loaded with this name!", name);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::closePlugin(std::string const& name) {
  auto plugin = mPlugins.find(name);

  if (plugin != mPlugins.end()) {
    logger().info("Closing plugin '{}'.", plugin->first);

    auto* handle           = plugin->second.mHandle;
    auto  pluginDestructor = // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        reinterpret_cast<void (*)(cs::core::PluginBase*)>(LIBFUNC(handle, "destroy"));

    pluginDestructor(plugin->second.mPlugin);
    CLOSELIB(handle);

    mPlugins.erase(plugin);

  } else {
    logger().warn("Failed to close plugin '{}': No plugin loaded with this name!", name);
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::connectSlots() {

  // Update mouse pointer coordinate display in the user interface.
  mInputManager->pHoveredObject.connect(
      [this](cs::core::InputManager::Intersection const& intersection) {
        if (intersection.mObject) {
          auto radii  = intersection.mObject->getRadii();
          auto polar  = cs::utils::convert::cartesianToLngLatHeight(intersection.mPosition, radii);
          auto lngLat = cs::utils::convert::toDegrees(polar.xy());

          if (!std::isnan(lngLat.x) && !std::isnan(lngLat.y) && !std::isnan(polar.z)) {
            mGuiManager->getGui()->executeJavaScript(
                std::format("CosmoScout.state.pointerPosition = [{}, {}, {}];", lngLat.x, lngLat.y,
                    polar.z / mSettings->mGraphics.pHeightScale.get()));
            return;
          }
        }
        mGuiManager->getGui()->executeJavaScript("CosmoScout.state.pointerPosition = undefined;");
      });

  // Update the time shown in the user interface when the simulation time changes.
  mTimeControl->pSimulationTime.connectAndTouch([this](double val) {
    mGuiManager->getGui()->executeJavaScript(
        std::format("CosmoScout.state.simulationTime = new Date('{}');",
            cs::utils::convert::time::toString(val)));
  });

  // Update the simulation time speed shown in the user interface.
  mSettings->pTimeSpeed.connectAndTouch([this](float val) {
    mGuiManager->getGui()->executeJavaScript(std::format("CosmoScout.state.timeSpeed = {};", val));
  });

  // Show notification when the center name of the celestial observer changes.
  mSolarSystem->pActiveObject.connectAndTouch(
      [this](std::shared_ptr<const cs::scene::CelestialObject> const& object) {
        std::string center = "Solar System Barycenter";
        glm::dvec3  radii(0.0);

        if (object) {
          center = object->getCenterName();
          radii  = object->getRadii();
        }

        mGuiManager->getGui()->executeJavaScript(
            std::format("CosmoScout.state.activePlanetCenter = '{}';", center));

        mGuiManager->getGui()->executeJavaScript(std::format(
            "CosmoScout.state.activePlanetRadius = [{}, {}, {}];", radii[0], radii[1], radii[2]));
      });

  // Show notification when the frame name of the celestial observer changes.
  mSettings->mObserver.pFrame.connectAndTouch([this](std::string const& frame) {
    mGuiManager->getGui()->executeJavaScript(
        std::format("CosmoScout.state.activePlanetFrame = '{}';", frame));
  });

  // Set the observer position state.
  mSettings->mObserver.pPosition.connectAndTouch([this](glm::dvec3 const& p) {
    mGuiManager->getGui()->executeJavaScript(
        std::format("CosmoScout.state.observerPosition = [{}, {}, {}];", p.x, p.y, p.z));
  });

  // Set the observer rotation state.
  mSettings->mObserver.pRotation.connectAndTouch([this](glm::dquat const& r) {
    mGuiManager->getGui()->executeJavaScript(
        std::format("CosmoScout.state.observerRotation = [{}, {}, {}, {}];", r.x, r.y, r.z, r.w));
  });

  // Show the current speed of the celestial observer in the user interface.
  mSolarSystem->pCurrentObserverSpeed.connect([this](float speed) {
    mGuiManager->getGui()->executeJavaScript(
        std::format("CosmoScout.state.observerSpeed = {};", speed));
  });

  // Show log messages in the user interface.
  mOnMessageConnection = cs::utils::onLogMessage().connect(
      [this](
          std::string const& logger, spdlog::level::level_enum level, std::string const& message) {
        const std::unordered_map<spdlog::level::level_enum, std::string> mapping = {
            {spdlog::level::trace, "T"}, {spdlog::level::debug, "D"}, {spdlog::level::info, "I"},
            {spdlog::level::warn, "W"}, {spdlog::level::err, "E"}, {spdlog::level::critical, "C"}};

        mGuiManager->getGui()->callJavaScript(
            "CosmoScout.statusbar.printMessage", mapping.at(level), logger, message);
      });
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::registerGuiCallbacks() {
  // core callbacks --------------------------------------------------------------------------------

  // Exits CosmoScout VR.
  mGuiManager->getGui()->registerCallback(
      "core.exit", "Exits CosmoScout VR.", std::function([this]() { mQuitRequested = true; }));

  // Saves the current scene state in a specified file.
  mGuiManager->getGui()->registerCallback("core.save",
      "Saves the current scene state to the given file.",
      std::function([this](std::string&& file) { mSettingsToSave = file; }));

  // Loads a scene state from a specified file.
  mGuiManager->getGui()->registerCallback("core.load", "Loads a scene state from the given file.",
      std::function([this](std::string&& file) { mSettingsToLoad = file; }));

  // Unloads a plugin.
  mGuiManager->getGui()->registerCallback("core.unloadPlugin",
      "Unloads the plugin with the given name.", std::function([this](std::string&& pluginName) {
        // We do not directly unload the plugin, as this callback is triggered from the
        // GuiManager->update(). Doing this here could lead to deadlocks.
        mPluginsToUnload.insert(pluginName);
      }));

  // Loads a plugin.
  mGuiManager->getGui()->registerCallback("core.loadPlugin",
      "Loads the plugin with the given name.", std::function([this](std::string&& pluginName) {
        // We do not directly load the plugin, as this callback is triggered from the
        // GuiManager->update(). Doing this here could lead to deadlocks.
        mPluginsToLoad.insert(pluginName);
      }));

  // Reloads a plugin.
  mGuiManager->getGui()->registerCallback("core.reloadPlugin",
      "Reloads the plugin with the given name.", std::function([this](std::string&& pluginName) {
        // We do not directly reload the plugin, as this callback is triggered from the
        // GuiManager->update(). Doing this here could lead to deadlocks.
        mPluginsToUnload.insert(pluginName);
        mPluginsToLoad.insert(pluginName);
      }));

  // Lists all loaded plugins.
  mGuiManager->getGui()->registerCallback(
      "core.listPlugins", "Lists all loaded plugins.", std::function([this]() {
        for (const auto& pluginName : mPlugins | std::views::keys) {
          logger().info(pluginName);
        }
      }));

  mGuiManager->getGui()->registerCallback("core.getPlugins",
      "Returns a list of plugins and if they are loaded or not.", std::function([this]() {
        std::map<std::string, bool> plugins{};
        for (const auto& pluginName : mPlugins | std::views::keys) {
          plugins.emplace(pluginName, true);
        }
        for (const auto& pluginName : mSettings->mPlugins | std::views::keys) {
          if (!plugins.contains(pluginName)) {
            plugins.emplace(pluginName, false);
          }
        }
        return plugins;
      }));

  // Lists all saved scene files.
  mGuiManager->getGui()->registerCallback(
      "core.getSceneFiles", "Returns a list of saved scene files.", std::function([] {
        std::vector<std::map<std::string, std::string>> saveFiles{};

        try {
          auto saveDir = std::filesystem::current_path();
          auto files = cs::utils::filesystem::listFiles(saveDir.string(), std::regex(".*\\.json$"));

          for (auto const& file : files) {
            std::map<std::string, std::string> fileInfo;
            auto                               filePath = saveDir / file;
            fileInfo["name"]                            = filePath.stem().string();
            fileInfo["path"] = std::filesystem::canonical(filePath).string();

            if (std::filesystem::exists(filePath)) {
              auto lastWrite  = std::filesystem::last_write_time(filePath);
              auto systemTime = std::chrono::clock_cast<std::chrono::system_clock>(lastWrite);

              // Convert to local time using the current time zone
              std::chrono::zoned_time zonedTime{std::chrono::current_zone(), systemTime};

              fileInfo["date"] = std::format("{:%Y-%m-%d %H:%M:%S}", zonedTime);
            } else {
              fileInfo["date"] = "";
            }

            saveFiles.push_back(fileInfo);
          }
        } catch (std::exception const& e) {
          logger().warn("Failed to list save files: {}", e.what());
        }

        return saveFiles;
      }));

  // graphics callbacks ----------------------------------------------------------------------------

  // Enables lighting computation globally.
  mGuiManager->getGui()->registerCallback("graphics.setEnableLighting",
      "Enables or disables lighting computations for planet surfaces.",
      std::function([this](bool enable) { mSettings->mGraphics.pEnableLighting = enable; }));
  mSettings->mGraphics.pEnableLighting.connectAndTouch(
      [this](bool enable) { mGuiManager->setCheckboxValue("graphics.setEnableLighting", enable); });

  // Shows cascaded shadow mapping debugging information on the terrain.
  mGuiManager->getGui()->registerCallback("graphics.setEnableCascadesDebug",
      "Enables or disables a debug visualization for the shadow maps.",
      std::function([this](bool enable) { mSettings->mGraphics.pEnableShadowsDebug = enable; }));
  mSettings->mGraphics.pEnableShadowsDebug.connectAndTouch([this](bool enable) {
    mGuiManager->setCheckboxValue("graphics.setEnableCascadesDebug", enable);
  });

  // Enables the calculation of shadows.
  mGuiManager->getGui()->registerCallback("graphics.setEnableShadows",
      "Enables or disables calculation of shadow maps.",
      std::function([this](bool enable) { mSettings->mGraphics.pEnableShadows = enable; }));
  mSettings->mGraphics.pEnableShadows.connectAndTouch(
      [this](bool enable) { mGuiManager->setCheckboxValue("graphics.setEnableShadows", enable); });

  // Freezes the shadow frustum.
  mGuiManager->getGui()->registerCallback("graphics.setEnableShadowFreeze",
      "If enabled, the camera frustum used for the calculation of the shadow map cascades is not "
      "updated anymore.",
      std::function([this](bool enable) { mSettings->mGraphics.pEnableShadowsFreeze = enable; }));
  mSettings->mGraphics.pEnableShadowsFreeze.connectAndTouch([this](bool enable) {
    mGuiManager->setCheckboxValue("graphics.setEnableShadowFreeze", enable);
  });

  // Sets a value which individual plugins may honor trading rendering fidelity for performance.
  mGuiManager->getGui()->registerCallback("graphics.setLightingQuality",
      "Sets the quality for lighting computations. This can be either 0, 1 or 2.",
      std::function(
          [this](double val) { mSettings->mGraphics.pLightingQuality = static_cast<int>(val); }));
  mSettings->mGraphics.pLightingQuality.connectAndTouch(
      [this](int val) { mGuiManager->setSliderValue("graphics.setLightingQuality", val); });

  // Adjusts the resolution of the shadowmap.
  mGuiManager->getGui()->registerCallback("graphics.setShadowmapResolution",
      "Sets the resolution of the shadow maps. This should be a power of two, e.g. 256, 512, 1024, "
      "etc.",
      std::function([this](double val) {
        mSettings->mGraphics.pShadowMapResolution = static_cast<int>(val);
      }));
  mSettings->mGraphics.pShadowMapResolution.connectAndTouch(
      [this](int val) { mGuiManager->setSliderValue("graphics.setShadowmapResolution", val); });

  // Adjusts the number of shadowmap cascades.
  mGuiManager->getGui()->registerCallback("graphics.setShadowmapCascades",
      "Sets the number of shadow map cascades. Should be in the range of 1-5.",
      std::function(
          [this](double val) { mSettings->mGraphics.pShadowMapCascades = static_cast<int>(val); }));
  mSettings->mGraphics.pShadowMapCascades.connectAndTouch(
      [this](int val) { mGuiManager->setSliderValue("graphics.setShadowmapCascades", val); });

  // Adjusts the depth range of the shadowmap.
  mGuiManager->getGui()->registerCallback("graphics.setShadowmapRange",
      "Sets the viewspace shadow distance range.", std::function([this](double val1, double val2) {
        mSettings->mGraphics.pShadowMapRange = glm::vec2(val1, val2);
      }));
  mSettings->mGraphics.pShadowMapRange.connectAndTouch([this](glm::dvec2 const& val) {
    mGuiManager->setSliderValue("graphics.setShadowmapRange", val);
  });

  // Adjusts the additional frustum length for shadowmap rendering in sun space.
  mGuiManager->getGui()->registerCallback("graphics.setShadowmapExtension",
      "Sets the shadow frustum range in sun direction.",
      std::function([this](double val1, double val2) {
        mSettings->mGraphics.pShadowMapExtension = glm::vec2(val1, val2);
      }));
  mSettings->mGraphics.pShadowMapExtension.connectAndTouch([this](glm::dvec2 const& val) {
    mGuiManager->setSliderValue("graphics.setShadowmapExtension", val);
  });

  // Adjusts the distribution of shadowmap cascades.
  mGuiManager->getGui()->registerCallback("graphics.setShadowmapSplitDistribution",
      "Defines an exponent for the distribution of the shadowmap cascades.",
      std::function([this](double val) {
        mSettings->mGraphics.pShadowMapSplitDistribution = static_cast<float>(val);
      }));
  mSettings->mGraphics.pShadowMapSplitDistribution.connectAndTouch([this](float val) {
    mGuiManager->setSliderValue("graphics.setShadowmapSplitDistribution", val);
  });

  // Adjusts the bias to mitigate shadow acne.
  mGuiManager->getGui()->registerCallback("graphics.setShadowmapBias",
      "Sets the bias for the shadow map lookups.", std::function([this](double val) {
        mSettings->mGraphics.pShadowMapBias = static_cast<float>(val);
      }));
  mSettings->mGraphics.pShadowMapBias.connectAndTouch(
      [this](float val) { mGuiManager->setSliderValue("graphics.setShadowmapBias", val); });

  // A global factor which plugins may honor when they render some sort of terrain.
  mGuiManager->getGui()->registerCallback("graphics.setTerrainHeight",
      "Sets a factor for the height exaggeration of the planet's surface.",
      std::function(
          [this](double val) { mSettings->mGraphics.pHeightScale = static_cast<float>(val); }));
  mSettings->mGraphics.pHeightScale.connectAndTouch(
      [this](double val) { mGuiManager->setSliderValue("graphics.setTerrainHeight", val); });

  // Adjusts the global scaling of world-space widgets.
  mGuiManager->getGui()->registerCallback("graphics.setWorldUIScale",
      "Sets a factor for the scaling of world space user interface elements.",
      std::function([this](double val) { mSettings->mGraphics.pWorldUIScale = val; }));
  mSettings->mGraphics.pWorldUIScale.connectAndTouch(
      [this](double val) { mGuiManager->setSliderValue("graphics.setWorldUIScale", val); });

  // Adjusts the global scaling of screen-space widgets.
  mGuiManager->getGui()->registerCallback("graphics.setMainUIScale",
      "Sets a factor for the scaling of main user interface elements.",
      std::function([this](double val) { mSettings->mGraphics.pMainUIScale = val; }));
  mSettings->mGraphics.pMainUIScale.connectAndTouch(
      [this](double val) { mGuiManager->setSliderValue("graphics.setMainUIScale", val); });

  // Adjusts the sensor diagonal of the virtual camera.
  mGuiManager->getGui()->registerCallback("graphics.setSensorDiagonal",
      "Sets the sensor diagonal of the virtual camera in [mm].", std::function([this](double val) {
        mSettings->mGraphics.pSensorDiagonal = static_cast<float>(val);
      }));
  mSettings->mGraphics.pSensorDiagonal.connectAndTouch(
      [this](float val) { mGuiManager->setSliderValue("graphics.setSensorDiagonal", val); });

  // Adjusts the foacl length of the virtual camera.
  mGuiManager->getGui()->registerCallback("graphics.setFocalLength",
      "Sets the focal length of the virtual camera in [mm].", std::function([this](double val) {
        mSettings->mGraphics.pFocalLength = static_cast<float>(val);
      }));
  mSettings->mGraphics.pFocalLength.connectAndTouch(
      [this](float val) { mGuiManager->setSliderValue("graphics.setFocalLength", val); });

  // Toggles HDR rendering.
  mGuiManager->getGui()->registerCallback("graphics.setEnableHDR",
      "Enables or disables HDR rendering.",
      std::function([this](bool enable) { mSettings->mGraphics.pEnableHDR = enable; }));
  mSettings->mGraphics.pEnableHDR.connectAndTouch([this](bool enable) {
    // We fire callbacks (last param) to make sure that the exposure-sliders are properly activated
    // / deactivated.
    mGuiManager->setCheckboxValue("graphics.setEnableHDR", enable, true);
  });

  // Toggles auto-exposure.
  mGuiManager->getGui()->registerCallback("graphics.setEnableAutoExposure",
      "Enables or disables automatic exposure calculation.",
      std::function([this](bool enable) { mSettings->mGraphics.pEnableAutoExposure = enable; }));
  mSettings->mGraphics.pEnableAutoExposure.connectAndTouch([this](bool enable) {
    mGuiManager->setCheckboxValue("graphics.setEnableAutoExposure", enable);
  });

  // Adjusts the exposure compensation for HDR rendering.
  mGuiManager->getGui()->registerCallback("graphics.setExposureCompensation",
      "Adds some additional exposure in [EV].", std::function([this](double val) {
        mSettings->mGraphics.pExposureCompensation = static_cast<float>(val);
      }));
  mSettings->mGraphics.pExposureCompensation.connectAndTouch(
      [this](float val) { mGuiManager->setSliderValue("graphics.setExposureCompensation", val); });

  // Adjusts the exposure of the virtual camera in HDR mode.
  mGuiManager->getGui()->registerCallback("graphics.setExposure",
      "Sets the exposure of the image in [EV]. Only available if auto-exposure is disabled.",
      std::function(
          [this](double val) { mSettings->mGraphics.pExposure = static_cast<float>(val); }));
  mSettings->mGraphics.pExposure.connectAndTouch(
      [this](float val) { mGuiManager->setSliderValue("graphics.setExposure", val); });

  // Adjusts how fast the exposure adapts to new lighting condtitions.
  mGuiManager->getGui()->registerCallback("graphics.setExposureAdaptionSpeed",
      "Adjust the quickness of auto-exposure.", std::function([this](double val) {
        mSettings->mGraphics.pExposureAdaptionSpeed = static_cast<float>(val);
      }));
  mSettings->mGraphics.pExposureAdaptionSpeed.connectAndTouch(
      [this](float val) { mGuiManager->setSliderValue("graphics.setExposureAdaptionSpeed", val); });

  // Adjusts the amount of artificial glare in HDR mode.
  mGuiManager->getGui()->registerCallback("graphics.setGlareIntensity",
      "Adjusts the amount of glare of overexposed areas.", std::function([this](double val) {
        mSettings->mGraphics.pGlareIntensity = static_cast<float>(val);
      }));
  mSettings->mGraphics.pGlareIntensity.connect(
      [this](float val) { mGuiManager->setSliderValue("graphics.setGlareIntensity", val); });

  // Adjusts the quality of the glare.
  mGuiManager->getGui()->registerCallback("graphics.setGlareQuality",
      "Adjusts the glare quality of overexposed areas.", std::function([this](double val) {
        mSettings->mGraphics.pGlareQuality = static_cast<uint32_t>(val);
      }));
  mSettings->mGraphics.pGlareQuality.connect(
      [this](uint32_t val) { mGuiManager->setSliderValue("graphics.setGlareQuality", val); });

  // Enables 32bit glare computation.
  mGuiManager->getGui()->registerCallback("graphics.setEnable32BitGlare",
      "Enables or disables 32bit glare computation.",
      std::function([this](bool enable) { mSettings->mGraphics.pEnable32BitGlare = enable; }));
  mSettings->mGraphics.pEnable32BitGlare.connectAndTouch([this](bool enable) {
    mGuiManager->setCheckboxValue("graphics.setEnable32BitGlare", enable);
  });

  // Enables bicubic glare filtering.
  mGuiManager->getGui()->registerCallback("graphics.setEnableBicubicGlareFilter",
      "Enables or disables bicubic glare filtering.", std::function([this](bool enable) {
        mSettings->mGraphics.pEnableBicubicGlareFilter = enable;
      }));
  mSettings->mGraphics.pEnableBicubicGlareFilter.connectAndTouch([this](bool enable) {
    mGuiManager->setCheckboxValue("graphics.setEnableBicubicGlareFilter", enable);
  });

  // Sets the mode used to compute the glare blur.
  mGuiManager->getGui()->registerCallback(
      "graphics.setGlareMode0", "Enables simple gaussian glare.", std::function([this]() {
        mSettings->mGraphics.pGlareMode = cs::graphics::HDRBuffer::GlareMode::eSymmetricGauss;
      }));
  mGuiManager->getGui()->registerCallback("graphics.setGlareMode1",
      "Enables more advanced elliptical gaussian blur.", std::function([this]() {
        mSettings->mGraphics.pGlareMode = cs::graphics::HDRBuffer::GlareMode::eAsymmetricGauss;
      }));
  mSettings->mGraphics.pGlareMode.connect([this](cs::graphics::HDRBuffer::GlareMode glareMode) {
    if (glareMode == cs::graphics::HDRBuffer::GlareMode::eSymmetricGauss) {
      mGuiManager->setRadioChecked("graphics.setGlareMode0");
    } else if (glareMode == cs::graphics::HDRBuffer::GlareMode::eAsymmetricGauss) {
      mGuiManager->setRadioChecked("graphics.setGlareMode1");
    }
  });

  // Sets the mode used to compute the tone mapping.
  mGuiManager->getGui()->registerCallback(
      "graphics.setToneMappingMode0", "Disables Tone Mapping.", std::function([this]() {
        mSettings->mGraphics.pToneMappingMode =
            cs::graphics::ToneMappingNode::ToneMappingMode::eNone;
      }));
  mGuiManager->getGui()->registerCallback(
      "graphics.setToneMappingMode1", "Enables only gamma correction.", std::function([this]() {
        mSettings->mGraphics.pToneMappingMode =
            cs::graphics::ToneMappingNode::ToneMappingMode::eGammaOnly;
      }));
  mGuiManager->getGui()->registerCallback(
      "graphics.setToneMappingMode2", "Enables Filmic Tone Mapping.", std::function([this]() {
        mSettings->mGraphics.pToneMappingMode =
            cs::graphics::ToneMappingNode::ToneMappingMode::eFilmic;
      }));
  mSettings->mGraphics.pToneMappingMode.connect(
      [this](cs::graphics::ToneMappingNode::ToneMappingMode toneMappingMode) {
        if (toneMappingMode == cs::graphics::ToneMappingNode::ToneMappingMode::eNone) {
          mGuiManager->setRadioChecked("graphics.setToneMappingMode0");
        } else if (toneMappingMode == cs::graphics::ToneMappingNode::ToneMappingMode::eGammaOnly) {
          mGuiManager->setRadioChecked("graphics.setToneMappingMode1");
        } else if (toneMappingMode == cs::graphics::ToneMappingNode::ToneMappingMode::eFilmic) {
          mGuiManager->setRadioChecked("graphics.setToneMappingMode2");
        }
      });

  // Sets the mode used to compute the eclipse shadows.
  mGuiManager->getGui()->registerCallback(
      "graphics.setEclipseShadowMode0", "Disables Eclipse Shadows.", std::function([this]() {
        mSettings->mGraphics.pEclipseShadowMode = cs::core::EclipseShadowMode::eNone;
      }));
  mGuiManager->getGui()->registerCallback("graphics.setEclipseShadowMode1",
      "Enables Eclipse Shadows debug visualization.", std::function([this]() {
        mSettings->mGraphics.pEclipseShadowMode = cs::core::EclipseShadowMode::eDebug;
      }));
  mGuiManager->getGui()->registerCallback("graphics.setEclipseShadowMode2",
      "Enables Eclipse Shadows based on circle intersections.", std::function([this]() {
        mSettings->mGraphics.pEclipseShadowMode = cs::core::EclipseShadowMode::eLinear;
      }));
  mGuiManager->getGui()->registerCallback("graphics.setEclipseShadowMode3",
      "Enables Eclipse Shadows based on approximated spherical cap intersections.",
      std::function([this]() {
        mSettings->mGraphics.pEclipseShadowMode = cs::core::EclipseShadowMode::eSmoothstep;
      }));
  mGuiManager->getGui()->registerCallback("graphics.setEclipseShadowMode4",
      "Enables Eclipse Shadows based on circle intersections.", std::function([this]() {
        mSettings->mGraphics.pEclipseShadowMode = cs::core::EclipseShadowMode::eCircleIntersection;
      }));
  mGuiManager->getGui()->registerCallback("graphics.setEclipseShadowMode5",
      "Enables Eclipse Shadows based on texture lookups.", std::function([this]() {
        mSettings->mGraphics.pEclipseShadowMode = cs::core::EclipseShadowMode::eTexture;
      }));
  mGuiManager->getGui()->registerCallback("graphics.setEclipseShadowMode6",
      "Enables Eclipse Shadows based on texture lookups (approximated).", std::function([this]() {
        mSettings->mGraphics.pEclipseShadowMode = cs::core::EclipseShadowMode::eFastTexture;
      }));
  mSettings->mGraphics.pEclipseShadowMode.connect([this](cs::core::EclipseShadowMode mode) {
    if (mode == cs::core::EclipseShadowMode::eNone) {
      mGuiManager->setRadioChecked("graphics.setEclipseShadowMode0");
    } else if (mode == cs::core::EclipseShadowMode::eDebug) {
      mGuiManager->setRadioChecked("graphics.setEclipseShadowMode1");
    } else if (mode == cs::core::EclipseShadowMode::eLinear) {
      mGuiManager->setRadioChecked("graphics.setEclipseShadowMode2");
    } else if (mode == cs::core::EclipseShadowMode::eSmoothstep) {
      mGuiManager->setRadioChecked("graphics.setEclipseShadowMode3");
    } else if (mode == cs::core::EclipseShadowMode::eCircleIntersection) {
      mGuiManager->setRadioChecked("graphics.setEclipseShadowMode4");
    } else if (mode == cs::core::EclipseShadowMode::eTexture) {
      mGuiManager->setRadioChecked("graphics.setEclipseShadowMode5");
    } else if (mode == cs::core::EclipseShadowMode::eFastTexture) {
      mGuiManager->setRadioChecked("graphics.setEclipseShadowMode6");
    }
  });

  // Update the side bar field showing the average luminance of the scene.
  mGraphicsEngine->pAverageLuminance.connect([this](float value) {
    mGuiManager->getGui()->callJavaScript("CosmoScout.sidebar.setAverageSceneLuminance", value);
  });

  // Update the side bar field showing the maximum luminance of the scene.
  mGraphicsEngine->pMaximumLuminance.connect([this](float value) {
    mGuiManager->getGui()->callJavaScript("CosmoScout.sidebar.setMaximumSceneLuminance", value);
  });

  // Adjusts the amount of ambient lighting.
  mGuiManager->getGui()->registerCallback("graphics.setAmbientLight",
      "Sets the amount of ambient light.", std::function([this](double val) {
        mSettings->mGraphics.pAmbientBrightness = static_cast<float>(val);
      }));
  mSettings->mGraphics.pAmbientBrightness.connect(
      [this](float val) { mGuiManager->setSliderValue("graphics.setAmbientLight", val); });

  // Adjusts the amount of ambient occlusion.
  mGuiManager->getGui()->registerCallback("graphics.setAmbientOcclusion",
      "Sets the amount of ambient occlusion.", std::function([this](double val) {
        mSettings->mGraphics.pAmbientOcclusion = static_cast<float>(val);
      }));
  mSettings->mGraphics.pAmbientOcclusion.connect(
      [this](float val) { mGuiManager->setSliderValue("graphics.setAmbientOcclusion", val); });

  // Adjusts the exposure range for auto exposure.
  mGuiManager->getGui()->registerCallback("graphics.setExposureRange",
      "Sets the minimum and maximum value in [EV] for auto-exposure.",
      std::function([this](double val1, double val2) {
        mSettings->mGraphics.pAutoExposureRange = glm::vec2(val1, val2);
      }));
  mSettings->mGraphics.pAutoExposureRange.connectAndTouch([this](glm::dvec2 const& val) {
    mGuiManager->setSliderValue("graphics.setExposureRange", val);
  });

  // Enables or disables vertical synchronization.
  mGuiManager->getGui()->registerCallback("graphics.setEnableVsync",
      "Enables or disables vertical synchronization.",
      std::function([this](bool enable) { mSettings->mGraphics.pEnableVsync = enable; }));
  mSettings->mGraphics.pEnableVsync.connectAndTouch(
      [this](bool enable) { mGuiManager->setCheckboxValue("graphics.setEnableVsync", enable); });

  // Enables or disables the fixed sun position.
  mGuiManager->getGui()->registerCallback("graphics.setFixedSunDirection",
      "This makes illumination calculations assume a fixed sun direction in the current SPICE "
      "frame. Using three zeros disables this feature.",
      std::function([this](double x, double y, double z) {
        mSettings->mGraphics.pFixedSunDirection = glm::dvec3(x, y, z);
      }));

  // Bookmark callbacks ----------------------------------------------------------------------------

  // Remove bookmarks.
  mGuiManager->getGui()->registerCallback("bookmark.remove",
      "Removes the bookmark with the given ID.", std::function([this](double bookmarkID) {
        mGuiManager->removeBookmark(static_cast<uint32_t>(bookmarkID));
      }));

  // Add new bookmarks.
  mGuiManager->getGui()->registerCallback("bookmark.add",
      "Adds a new bookmark. The parameter is a JSON string as in CosmoScout's settings.",
      std::function([this](std::string&& jsonString) {
        cs::core::Settings::Bookmark bookmark;
        auto                         json = nlohmann::json::parse(jsonString);
        json.get_to(bookmark);
        mGuiManager->addBookmark(bookmark);
      }));

  // Show the Bookmark-Editor for the given bookmark.
  mGuiManager->getGui()->registerCallback("bookmark.edit",
      "Opens the bookmark editor for the bookmark with the given ID.",
      std::function([this](double bookmarkID) {
        auto bookmark = mGuiManager->getBookmarks().find(static_cast<uint32_t>(bookmarkID));
        if (bookmark != mGuiManager->getBookmarks().end()) {
          nlohmann::json json = bookmark->second;
          mGuiManager->getGui()->callJavaScript(
              "CosmoScout.bookmarkEditor.editBookmark", bookmarkID, json.dump());
        } else {
          logger().warn("Failed to execute 'bookmark.edit' for bookmark ID '{}': No such "
                        "bookmark registered!",
              bookmarkID);
        }
      }));

  // Set the simulation time to the start date of the given bookmark.
  mGuiManager->getGui()->registerCallback("bookmark.gotoTime",
      "Sets the time to the start date of the bookmark with the given ID. If the absolute "
      "difference to the current simulation time is lower than the given threshold "
      "(optionalDouble2, default is 172800s which is 48h), there will be a transition of the given "
      "duration (optionalDouble, default is 0s).",
      std::function([this](double bookmarkID, std::optional<double> duration,
                        std::optional<double> threshold) {
        auto bookmark = mGuiManager->getBookmarks().find(static_cast<uint32_t>(bookmarkID));
        if (bookmark != mGuiManager->getBookmarks().end()) {
          if (bookmark->second.mTime) {
            const double time =
                cs::utils::convert::time::toSpice(bookmark->second.mTime.value().mStart);
            const double twoDays = 48 * 60 * 60;
            mTimeControl->setTime(time, duration.value_or(0.0), threshold.value_or(twoDays));
          } else {
            logger().warn("Failed to execute 'bookmark.gotoTime' for bookmark '{}': Bookmark does "
                          "not have a time setting!",
                bookmark->second.mName);
          }
        } else {
          logger().warn("Failed to execute 'bookmark.gotoTime' for bookmark ID '{}': No such "
                        "bookmark registered!",
              bookmarkID);
        }
      }));

  // Sets the observer position and rotation to the given bookmark.
  mGuiManager->getGui()->registerCallback("bookmark.gotoLocation",
      "Sets the observer position and rotation to the given bookmark coordinates. The optional "
      "double argument specifies the transition time in seconds (default is 5s).",
      std::function([this](double bookmarkID, std::optional<double> duration) {
        auto bookmark = mGuiManager->getBookmarks().find(static_cast<uint32_t>(bookmarkID));
        if (bookmark != mGuiManager->getBookmarks().end()) {
          if (bookmark->second.mLocation) {
            auto loc = bookmark->second.mLocation.value();

            if (loc.mRotation.has_value() && loc.mPosition.has_value()) {
              mSolarSystem->flyObserverTo(loc.mCenter, loc.mFrame, loc.mPosition.value(),
                  loc.mRotation.value(), duration.value_or(5.0));
            } else if (loc.mPosition.has_value()) {
              mSolarSystem->flyObserverTo(
                  loc.mCenter, loc.mFrame, loc.mPosition.value(), duration.value_or(5.0));
              return;
            } else {
              mSolarSystem->flyObserverTo(loc.mCenter, loc.mFrame, duration.value_or(5.0));
            }

          } else {
            logger().warn("Failed to execute 'bookmark.gotoLocation' for bookmark '{}': Bookmark "
                          "does not have a location setting!",
                bookmark->second.mName);
          }
        } else {
          logger().warn("Failed to execute 'bookmark.gotoLocation' for bookmark ID '{}': No such "
                        "bookmark registered!",
              bookmarkID);
        }
      }));

  // Show the bookmark tooltip.
  mGuiManager->getGui()->registerCallback("bookmark.showTooltip",
      "Shows a tooltip for the given bookmark ID at the given pixel position on the screen.",
      std::function([this](double bookmarkID, double x, double y) {
        auto bookmark = mGuiManager->getBookmarks().find(static_cast<uint32_t>(bookmarkID));
        if (bookmark != mGuiManager->getBookmarks().end()) {
          mGuiManager->getGui()->callJavaScript("CosmoScout.bookmarkEditor.showBookmarkTooltip",
              bookmarkID, bookmark->second.mName, bookmark->second.mDescription.value_or(""),
              bookmark->second.mLocation.has_value(), bookmark->second.mTime.has_value(), x, y);
        } else {
          logger().warn("Failed to execute 'bookmark.showTooltip' for bookmark ID '{}': No such "
                        "bookmark registered!",
              bookmarkID);
        }
      }));

  // This is the same as calling CosmoScout.bookmarkEditor.hideBookmarkTooltip directly, but we keep
  // it for API consistency when just in conjuntion with CosmoScout.callbacks.bookmark.showTooltip.
  mGuiManager->getGui()->registerCallback("bookmark.hideTooltip",
      "Hides the previously shown bookmark tooltip.", std::function([this]() {
        mGuiManager->getGui()->callJavaScript("CosmoScout.bookmarkEditor.hideBookmarkTooltip");
      }));

  // Timeline callbacks ----------------------------------------------------------------------------

  // Sets the current simulation time. The argument must be a string accepted by
  // TimeControl::setTime.
  mGuiManager->getGui()->registerCallback("time.setDate",
      "Sets the current simulation time. Format must be: '2002-01-20T23:59:59.000Z'. "
      "If the absolute difference to the current simulation time is lower than the given threshold "
      "(optionalDouble2, default is 172800s which is 48h), there will be a transition of the given "
      "duration (optionalDouble, default is 0s).",
      std::function([this](std::string&& sDate, std::optional<double> duration,
                        std::optional<double> threshold) {
        double       time    = cs::utils::convert::time::toSpice(sDate);
        double const twoDays = 48 * 60 * 60;
        mTimeControl->setTime(time, duration.value_or(0.0), threshold.value_or(twoDays));
      }));

  // Sets the current simulation time. The argument must be a double representing Barycentric
  // Dynamical Time.
  mGuiManager->getGui()->registerCallback("time.set",
      "Sets the current simulation time. The value must be in barycentric dynamical time. If the "
      "absolute difference to the current simulation time is lower than the given threshold "
      "(optionalDouble2, default is 172800s which is 48h), there will be a transition of the given "
      "duration (optionalDouble, default is 0s).",
      std::function(
          [this](double tTime, std::optional<double> duration, std::optional<double> threshold) {
            double const twoDays = 48 * 60 * 60;
            mTimeControl->setTime(tTime, duration.value_or(0.0), threshold.value_or(twoDays));
          }));

  // Resets the time to the configured start time.
  mGuiManager->getGui()->registerCallback("time.reset",
      "Resets the simulation time to the default value. If the absolute difference to the current "
      "simulation time is lower than the given threshold (optionalDouble2, default is 172800s "
      "which is 48h), there will be a transition of the given duration (optionalDouble, default is "
      "0s).",
      std::function([this](std::optional<double> duration, std::optional<double> threshold) {
        double const twoDays = 48 * 60 * 60;
        mTimeControl->resetTime(duration.value_or(0.0), threshold.value_or(twoDays));
      }));

  // Modifies the current simulation time by adding some (fractional) hours.
  mGuiManager->getGui()->registerCallback("time.addHours",
      "Adds the given amount of hours to the current simulation time. If the amount is lower than "
      "the given threshold (optionalDouble2, default is 172800s which is 48h), there will be a "
      "transition of the given duration (optionalDouble, default is 0s).",
      std::function(
          [this](double amount, std::optional<double> duration, std::optional<double> threshold) {
            double const twoDays        = 48 * 60 * 60;
            double const hoursToSeconds = 60.0 * 60.0;
            mTimeControl->setTime(mTimeControl->pSimulationTime.get() + hoursToSeconds * amount,
                duration.value_or(0.0), threshold.value_or(twoDays));
          }));

  // Adjusts the simulation time speed.
  mGuiManager->getGui()->registerCallback("time.setSpeed",
      "Sets the multiplier for the simulation time speed.",
      std::function([this](double speed) { mSettings->pTimeSpeed = static_cast<float>(speed); }));

  // navigation callbacks --------------------------------------------------------------------------

  // Sets the observer position to the given cartesian coordinates.
  mGuiManager->getGui()->registerCallback("navigation.setPosition",
      "Sets the observer position to the given cartesian coordinates. The optional double argument "
      "specifies the transition time in seconds (default is 5s).",
      std::function([this](double x, double y, double z, std::optional<double> duration) {
        double const animationTimeSeconds = 5.0;
        mSolarSystem->flyObserverTo(mSolarSystem->getObserver().getCenterName(),
            mSolarSystem->getObserver().getFrameName(), glm::dvec3(x, y, z),
            mSolarSystem->getObserver().getRotation(), duration.value_or(animationTimeSeconds));
      }));

  // Sets the observer rotation to the given quaternion coordinates.
  mGuiManager->getGui()->registerCallback("navigation.setRotation",
      "Sets the observer rotation to the given quaternion. The optional double argument specifies "
      "the transition time in seconds (default is 2s).",
      std::function([this](double x, double y, double z, double w, std::optional<double> duration) {
        mSolarSystem->flyObserverTo(mSolarSystem->getObserver().getCenterName(),
            mSolarSystem->getObserver().getFrameName(), mSolarSystem->getObserver().getPosition(),
            glm::dquat(w, x, y, z), duration.value_or(2.0));
      }));

  // Flies the observer to the given celestial body.
  mGuiManager->getGui()->registerCallback("navigation.setBody",
      "Makes the observer fly to the celestial body with the given name. The optional argument "
      "specifies the travel time in seconds (default is 10s).",
      std::function([this](std::string&& name, std::optional<double> duration) {
        auto body = mSolarSystem->getObject(name);
        if (body != nullptr) {
          mSolarSystem->flyObserverTo(
              body->getCenterName(), body->getFrameName(), duration.value_or(10.0));
          mGuiManager->showNotification("Travelling", "to " + name, "send");
        }
      }));

  // Flies the observer to the given celestial body.
  mGuiManager->getGui()->registerCallback("navigation.setBodyFull",
      "Makes the observer fly to the celestial body with the given center and frame. The first "
      "three doubles are the position, the next four doubles are the elements of the rotation "
      "quaternion. The optional argument specifies the travel time in seconds (default is 10s).",
      std::function(
          [this](std::string&& center, std::string&& frame, double px, double py, double pz,
              double rx, double ry, double rz, double rw, std::optional<double> duration) {
            mSolarSystem->flyObserverTo(center, frame, glm::dvec3(px, py, pz),
                glm::dquat(rw, rx, ry, rz), duration.value_or(10.0));
          }));

  // Flies the celestial observer to the given location in space.
  mGuiManager->getGui()->registerCallback("navigation.setBodyLongLatHeightDuration",
      "Makes the observer fly to a given postion in space. First parameter is the target bodies "
      "name, then latitude, longitude and elevation are required. The optional double argument "
      "specifies the transition time in seconds (default is 10s).",
      std::function([this](std::string&& name, double longitude, double latitude, double height,
                        std::optional<double> duration) {
        auto body = mSolarSystem->getObject(name);
        if (body != nullptr) {
          mSolarSystem->pActiveObject = body;
          mSolarSystem->flyObserverTo(body->getCenterName(), body->getFrameName(),
              cs::utils::convert::toRadians(glm::dvec2(longitude, latitude)), height,
              duration.value_or(10.0));
        }
      }));

  // Rotates the scene in such a way, that the y-axis points towards the north pole of the
  // currently active celestial body.
  mGuiManager->getGui()->registerCallback("navigation.northUp",
      "Turns the observer so that north is facing upwards. The optional argument specifies the "
      "animation time in seconds (default is 1s).",
      std::function([this](std::optional<double> duration) {
        if (!mSolarSystem->pActiveObject.get()) {
          return;
        }

        auto radii       = mSolarSystem->pActiveObject.get()->getRadii();
        auto observerPos = mSolarSystem->getObserver().getPosition();

        glm::dvec3 y = glm::vec3(0, -1, 0);
        glm::dvec3 z = cs::utils::convert::cartesianToNormal(observerPos, radii);
        glm::dvec3 x = glm::cross(z, y);
        y            = glm::cross(z, x);

        x = glm::normalize(x);
        y = glm::normalize(y);
        z = glm::normalize(z);

        auto rotation = glm::toQuat(glm::dmat3(x, y, z));

        mSolarSystem->flyObserverTo(mSolarSystem->getObserver().getCenterName(),
            mSolarSystem->getObserver().getFrameName(), observerPos, rotation,
            duration.value_or(1.0));
      }));

  // Rotates the scene in such a way, that the currently visible horizon is levelled.
  mGuiManager->getGui()->registerCallback("navigation.fixHorizon",
      "Turns the observer so that the horizon is horizontal. The optional argument specifies the "
      "animation time in seconds (default is 1s).",
      std::function([this](std::optional<double> duration) {
        if (!mSolarSystem->pActiveObject.get()) {
          return;
        }

        auto radii = mSolarSystem->pActiveObject.get()->getRadii();

        if (radii[0] == 0.0) {
          radii = glm::dvec3(1, 1, 1);
        }

        auto observerPos = mSolarSystem->getObserver().getPosition();
        auto observerRot = mSolarSystem->getObserver().getRotation();

        glm::dvec3 y = cs::utils::convert::cartesianToNormal(observerPos, radii);
        glm::dvec3 z = (observerRot * glm::dvec4(0, 0.1, -1, 0)).xyz();
        glm::dvec3 x = glm::cross(z, y);
        z            = glm::cross(x, y);

        x = glm::normalize(x);
        y = glm::normalize(y);
        z = glm::normalize(z);

        auto horizonAngle =
            glm::pi<double>() * 0.5 - std::asin(std::min(1.0, radii[0] / glm::length(observerPos)));

        auto tilt     = glm::angleAxis(-horizonAngle - 0.2, glm::dvec3(1, 0, 0));
        auto rotation = glm::toQuat(glm::dmat3(x, y, z)) * tilt;

        mSolarSystem->flyObserverTo(mSolarSystem->getObserver().getCenterName(),
            mSolarSystem->getObserver().getFrameName(), observerPos, rotation,
            duration.value_or(1.0));
      }));

  // Flies the celestial observer to 0.1% of its current height.
  mGuiManager->getGui()->registerCallback("navigation.toSurface",
      "Reduces the altitude of the observer significantly. The optional argument specifies the "
      "animation time in seconds (default is 3s).",
      std::function([this](std::optional<double> duration) {
        if (!mSolarSystem->pActiveObject.get()) {
          return;
        }

        auto radii = mSolarSystem->pActiveObject.get()->getRadii();

        if (radii[0] == 0.0 || radii[2] == 0.0) {
          radii = glm::dvec3(1, 1, 1);
        }

        auto lngLatHeight = cs::utils::convert::cartesianToLngLatHeight(
            mSolarSystem->getObserver().getPosition(), radii);

        // fly to 0.1% of current height
        double const permille = 0.001;
        double       height   = lngLatHeight.z * permille;

        // limit to at least 10% of planet radius and at most 2m
        height = glm::clamp(height, 2.0, radii[0] * 0.1);

        if (mSolarSystem->pActiveObject.get() && mSolarSystem->pActiveObject.get()->getSurface()) {
          height += mSolarSystem->pActiveObject.get()->getSurface()->getHeight(lngLatHeight.xy());
        }

        height *= mSettings->mGraphics.pHeightScale.get();

        auto observerPos = cs::utils::convert::toCartesian(lngLatHeight.xy(), radii, height);
        auto observerRot = mSolarSystem->getObserver().getRotation();

        glm::dvec3 y = cs::utils::convert::cartesianToNormal(observerPos, radii);
        glm::dvec3 z = (observerRot * glm::dvec4(0, 0.1, -1, 0)).xyz();
        glm::dvec3 x = glm::cross(z, y);
        z            = glm::cross(x, y);

        x = glm::normalize(x);
        y = glm::normalize(y);
        z = glm::normalize(z);

        auto tilt     = glm::angleAxis(-0.2, glm::dvec3(1, 0, 0));
        auto rotation = glm::toQuat(glm::dmat3(x, y, z)) * tilt;

        mSolarSystem->flyObserverTo(mSolarSystem->getObserver().getCenterName(),
            mSolarSystem->getObserver().getFrameName(), observerPos, rotation,
            duration.value_or(3.0));
      }));

  // Flies the celestial observer to an orbit at three times the radius of the currently active
  // celestial body.
  mGuiManager->getGui()->registerCallback("navigation.toOrbit",
      "Increases the altitude of the observer significantly. The optional argument specifies the "
      "animation time in seconds (default is 3s).",
      std::function([this](std::optional<double> duration) {
        auto observerPos = mSolarSystem->getObserver().getPosition();
        auto observerRot = mSolarSystem->getObserver().getRotation();
        if (!mSolarSystem->pActiveObject.get()) {
          return;
        }

        auto radii = mSolarSystem->pActiveObject.get()->getRadii();

        if (radii[0] == 0.0) {
          radii = glm::dvec3(1, 1, 1);
        }

        auto dir  = cs::utils::convert::cartesianToNormal(observerPos, radii);
        auto cart = radii[0] * 3.0 * dir;

        glm::dvec3 y = (observerRot * glm::dvec4(0, -0.1, 1, 0)).xyz();
        glm::dvec3 z = dir;
        glm::dvec3 x = glm::cross(z, y);
        y            = glm::cross(z, x);

        x = glm::normalize(x);
        y = glm::normalize(y);
        z = glm::normalize(z);

        auto rotation = glm::toQuat(glm::dmat3(x, y, z));

        mSolarSystem->flyObserverTo(mSolarSystem->getObserver().getCenterName(),
            mSolarSystem->getObserver().getFrameName(), cart, rotation, duration.value_or(3.0));
      }));

  mGuiManager->getGui()->registerCallback("input.reloadDFNs",
      "Reloads the DFNs. This can be used to hot reload the DFNs, when editing the interaction"
      "xml files.",
      std::function([] {
        auto* interactionManager = GetVistaSystem()->GetInteractionManager();
        auto  numContexts        = interactionManager->GetNumInteractionContexts();

        for (int i = 0; i < numContexts; ++i) {
          auto* context = interactionManager->GetInteractionContext(i);
          interactionManager->ReloadGraphForContext(
              context, GetVistaSystem()->GetClusterMode()->GetNodeName());
        }
      }));

  // Transfer function editor callbacks ------------------------------------------------------------

  // Reads a transfer function json file with the given name and sends its contents to the editor
  // with the given ID.
  mGuiManager->getGui()->registerCallback("transferFunctionEditor.importTransferFunction",
      "Import a saved transfer function.", std::function([this](std::string name, double editorId) {
        std::stringstream jsonTransferFunction;
        std::ifstream     i("../share/resources/transferfunctions/" + name);
        jsonTransferFunction << i.rdbuf();

        mGuiManager->getGui()->callJavaScript(
            "CosmoScout.transferFunctionEditor.loadTransferFunction", jsonTransferFunction.str(),
            editorId);
      }));

  // Saves the given transfer function in json format to a file in the transferfunctions directory.
  mGuiManager->getGui()->registerCallback("transferFunctionEditor.exportTransferFunction",
      "Export the current transfer function to a file.",
      std::function([this](std::string name, std::string jsonTransferFunction) {
        std::ofstream o("../share/resources/transferfunctions/" + name);
        o << jsonTransferFunction;

        mGuiManager->getGui()->callJavaScript(
            "CosmoScout.transferFunctionEditor.addAvailableTransferFunction", name);
      }));

  // Sends a list of all files in the transferfunctions directory to the UI.
  mGuiManager->getGui()->registerCallback("transferFunctionEditor.getAvailableTransferFunctions",
      "Requests the list of currently available transfer functions.", std::function([this]() {
        nlohmann::json j;
        for (const auto& file :
            cs::utils::filesystem::listFiles("../share/resources/transferfunctions/")) {
          std::string filename = file;
          filename.erase(0, 37);
          j.push_back(filename);

          mGuiManager->getGui()->callJavaScript(
              "CosmoScout.transferFunctionEditor.setAvailableTransferFunctions", j.dump());
        }
      }));
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void Application::unregisterGuiCallbacks() {
  mGuiManager->getGui()->unregisterCallback("core.save");
  mGuiManager->getGui()->unregisterCallback("core.load");
  mGuiManager->getGui()->unregisterCallback("core.getSaveFiles");
  mGuiManager->getGui()->unregisterCallback("core.getPlugins");
  mGuiManager->getGui()->unregisterCallback("core.listPlugins");
  mGuiManager->getGui()->unregisterCallback("core.loadPlugin");
  mGuiManager->getGui()->unregisterCallback("core.reloadPlugin");
  mGuiManager->getGui()->unregisterCallback("core.unloadPlugin");
  mGuiManager->getGui()->unregisterCallback("graphics.setAmbientLight");
  mGuiManager->getGui()->unregisterCallback("graphics.setAmbientOcclusion");
  mGuiManager->getGui()->unregisterCallback("graphics.setEnableCascadesDebug");
  mGuiManager->getGui()->unregisterCallback("graphics.setEnableLighting");
  mGuiManager->getGui()->unregisterCallback("graphics.setEnableShadowFreeze");
  mGuiManager->getGui()->unregisterCallback("graphics.setEnableShadows");
  mGuiManager->getGui()->unregisterCallback("graphics.setEnableVsync");
  mGuiManager->getGui()->unregisterCallback("graphics.setLightingQuality");
  mGuiManager->getGui()->unregisterCallback("graphics.setShadowmapBias");
  mGuiManager->getGui()->unregisterCallback("graphics.setShadowmapCascades");
  mGuiManager->getGui()->unregisterCallback("graphics.setShadowmapExtension");
  mGuiManager->getGui()->unregisterCallback("graphics.setShadowmapRange");
  mGuiManager->getGui()->unregisterCallback("graphics.setShadowmapResolution");
  mGuiManager->getGui()->unregisterCallback("graphics.setShadowmapSplitDistribution");
  mGuiManager->getGui()->unregisterCallback("graphics.setTerrainHeight");
  mGuiManager->getGui()->unregisterCallback("graphics.setMainUIScale");
  mGuiManager->getGui()->unregisterCallback("graphics.setWorldUIScale");
  mGuiManager->getGui()->unregisterCallback("graphics.setFocalLength");
  mGuiManager->getGui()->unregisterCallback("graphics.setEnableAutoExposure");
  mGuiManager->getGui()->unregisterCallback("graphics.setEnableHDR");
  mGuiManager->getGui()->unregisterCallback("graphics.setExposure");
  mGuiManager->getGui()->unregisterCallback("graphics.setExposureAdaptionSpeed");
  mGuiManager->getGui()->unregisterCallback("graphics.setExposureCompensation");
  mGuiManager->getGui()->unregisterCallback("graphics.setSensorDiagonal");
  mGuiManager->getGui()->unregisterCallback("graphics.setGlareIntensity");
  mGuiManager->getGui()->unregisterCallback("graphics.setGlareQuality");
  mGuiManager->getGui()->unregisterCallback("graphics.setExposureRange");
  mGuiManager->getGui()->unregisterCallback("graphics.setFixedSunDirection");
  mGuiManager->getGui()->unregisterCallback("input.reloadDFNs");
  mGuiManager->getGui()->unregisterCallback("navigation.fixHorizon");
  mGuiManager->getGui()->unregisterCallback("navigation.northUp");
  mGuiManager->getGui()->unregisterCallback("navigation.setBody");
  mGuiManager->getGui()->unregisterCallback("navigation.setBodyLongLatHeightDuration");
  mGuiManager->getGui()->unregisterCallback("navigation.setPosition");
  mGuiManager->getGui()->unregisterCallback("navigation.setRotation");
  mGuiManager->getGui()->unregisterCallback("navigation.toOrbit");
  mGuiManager->getGui()->unregisterCallback("navigation.toSurface");
  mGuiManager->getGui()->unregisterCallback("time.addHours");
  mGuiManager->getGui()->unregisterCallback("time.reset");
  mGuiManager->getGui()->unregisterCallback("time.set");
  mGuiManager->getGui()->unregisterCallback("time.setDate");
  mGuiManager->getGui()->unregisterCallback("time.setSpeed");
}
