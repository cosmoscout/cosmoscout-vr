<!-- 
SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
SPDX-License-Identifier: CC-BY-4.0
 -->

# Level-of-Detail Bodies for CosmoScout VR

A CosmoScout VR plugin which draws level-of-detail planets and moons.
This plugin supports the visualization of entire planets in a 1:1 scale.
The data is streamed via Web-Map-Services (WMS) over the internet.
A dedicated MapServer is required to use this plugin.

:information_source: _We provide a containerized MapServer which can be used to load some example data as well as for serving your own custom datasets. [A detailed guide is available here](https://github.com/cosmoscout/docker-mapserver/)._

This plugin can be enabled with the following configuration in your `settings.json`:

```javascript
{
  ...
  "plugins": {
    ...
    "csp-lod-bodies": {
      "maxGPUTilesColor": <int>,     // The maximum allowed colored tiles.
      "maxGPUTilesDEM": <int>,       // The maximum allowed elevation tiles.
      "tileResolutionDEM": <int>,    // The vertex grid resolution of the tiles.
      "tileResolutionIMG": <int>,    // The pixel resolution which is used for the image data.
      "mapCache": <string>,          // The path to map cache folder>.
      "bodies": {
        <anchor name>: {
          "activeImgDataset": <string>,   // The name on the currently active image data set.
          "activeDemDataset": <string>,   // The name on the currently active elevation data set.
          "imgDatasets": {
            <dataset name>: {        // The name of the data set as shown in the UI.
              "copyright": <string>, // The copyright holder of the data set (also shown in the UI).
              "url": <string>,       // The URL of the mapserver including the "SERVICE=wms" parameter.
                                     // Use "offline" to only use cached data for this dataset.
              "layers": <string>,    // A comma,seperated list of WMS layers.
              "maxLevel": <int>      // The maximum quadtree depth to load.
            },
            ... <more image datasets> ...
          },
          "demDatasets": {
            <dataset name>: {        // The name of the data set as shown in the UI.
              "copyright": <string>, // The copyright holder of the data set (also shown in the UI).
              "url": <string>,       // The URL of the mapserver including the "SERVICE=wms" parameter.
                                     // Use "offline" to only use cached data for this dataset.
              "layers": <string>,    // A comma,seperated list of WMS layers.
              "maxLevel": <int>      // The maximum quadtree depth to load.
            },
            ... <more elevation datasets> ...
          }
        },
        ... <more bodies> ...
      }
    }
  }
}
```

Image and elevation layers are discovered from online configured WMS sources when the plugin starts
and refreshed every five minutes. Use **Refresh map layers** in the Body Settings tab to check
sooner. A source is treated as image or elevation according to whether it is configured under
`imgDatasets` or `demDatasets`; its URL does not need to contain `rgb` or `dem`. Discovered WMS
layers are additionally filtered by their names: image names must end in `rgb`, and elevation names
must end in `dem` (case-insensitive). For example, `surface.rgb` is an image layer and
`terrain.DEM` is an elevation layer; the layer title does not affect filtering. Layers without the
matching suffix are omitted from the runtime catalog. Discovered layers stay in the runtime catalog
rather than being added to the dataset dropdowns; existing configured datasets and user-created
layer sets remain available there. Previously saved automatically discovered entries are hidden
unless active.

To create or edit an image layer set or elevation model, select a configured dataset for the desired
server, choose one or more layers in its runtime editor, set their top-to-bottom order with the
arrows, and enter a custom name. Layer sets can only combine layers from the same configured server
and channel. The resulting named dataset and active selection are saved with plugin settings.
Discovered and user-created datasets inherit the URL, copyright, and maximum detail level from their
configured source dataset; WMS capabilities do not identify per-layer detail limits. If the same
WMS endpoint is configured for both channels, its capabilities are shown in both editors because WMS
does not reliably classify individual layers as image or elevation data.