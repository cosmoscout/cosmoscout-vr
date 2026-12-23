////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-License-Identifier: MIT

#include "DatasetDiscovery.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_set>

namespace csp::lodbodies {

////////////////////////////////////////////////////////////////////////////////////////////////////

bool isDatasetEligibleForDiscovery(Plugin::Settings::Dataset const& dataset) {
  return dataset.mSourceDataset.empty() && !dataset.mURL.empty() && dataset.mURL != "offline";
}

////////////////////////////////////////////////////////////////////////////////////////////////////

std::vector<WMSLayer> filterWMSLayersForChannel(std::vector<WMSLayer> layers, bool isElevation) {
  std::string const suffix = isElevation ? "dem" : "rgb";
  auto const       matchesSuffix = [&](WMSLayer const& layer) {
    if (layer.mName.size() < suffix.size()) {
      return false;
    }

    return std::equal(suffix.rbegin(), suffix.rend(), layer.mName.rbegin(),
        [](unsigned char expected, unsigned char actual) {
          return std::tolower(expected) == std::tolower(actual);
        });
  };

  layers.erase(std::remove_if(layers.begin(), layers.end(),
                   [&](WMSLayer const& layer) { return !matchesSuffix(layer); }),
      layers.end());
  return layers;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

bool isDatasetVisibleInDropdown(std::string const& datasetName,
    Plugin::Settings::Dataset const& dataset, std::string const& activeDatasetName) {
  return dataset.mSourceDataset.empty() || dataset.mIsLayerCombination ||
         datasetName == activeDatasetName;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

std::string validateLayerCombinationName(std::string name,
    std::map<std::string, Plugin::Settings::Dataset> const& datasets,
    std::string const& sourceName) {
  auto const isWhitespace = [](unsigned char character) { return std::isspace(character) != 0; };
  name.erase(name.begin(), std::find_if_not(name.begin(), name.end(), isWhitespace));
  name.erase(std::find_if_not(name.rbegin(), name.rend(), isWhitespace).base(), name.end());

  if (name.empty() || name == "None") {
    throw std::invalid_argument("Enter a non-reserved name for the user-defined layer.");
  }

  auto const existing = datasets.find(name);
  if (existing != datasets.end() &&
      (!existing->second.mIsLayerCombination || existing->second.mSourceDataset != sourceName)) {
    throw std::invalid_argument("That name is already used by another dataset.");
  }

  return name;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void synchronizeDiscoveredDatasetMetadata(Plugin::Settings::Body& body) {
  auto synchronize = [](auto& datasets) {
    for (auto& [datasetName, dataset] : datasets) {
      if (dataset.mSourceDataset.empty()) {
        continue;
      }

      auto source = datasets.find(dataset.mSourceDataset);
      if (source == datasets.end() || source->first == datasetName ||
          !source->second.mSourceDataset.empty()) {
        continue;
      }

      dataset.mURL       = source->second.mURL;
      dataset.mCopyright = source->second.mCopyright;
      dataset.mMaxLevel  = source->second.mMaxLevel;
    }
  };

  synchronize(body.mImgDatasets);
  synchronize(body.mDemDatasets);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

std::string makeWMSLayerList(
    std::vector<std::string> const& selected, std::vector<WMSLayer> const& available) {
  if (selected.empty()) {
    throw std::invalid_argument("Select at least one map layer to combine.");
  }

  std::string joined;
  std::unordered_set<std::string> uniqueLayers;
  for (auto const& name : selected) {
    if (name.empty() || name.find(',') != std::string::npos ||
        std::none_of(available.begin(), available.end(),
            [&](WMSLayer const& candidate) { return candidate.mName == name; })) {
      throw std::invalid_argument("A selected layer is not available from this map server.");
    }

    if (!uniqueLayers.insert(name).second) {
      continue;
    }

    if (!joined.empty()) {
      joined += ',';
    }
    joined += name;
  }

  return joined;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace csp::lodbodies