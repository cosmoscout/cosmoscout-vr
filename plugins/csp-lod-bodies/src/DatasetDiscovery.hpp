////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-License-Identifier: MIT

#ifndef CSP_LOD_BODIES_DATASETDISCOVERY_HPP
#define CSP_LOD_BODIES_DATASETDISCOVERY_HPP

#include "Plugin.hpp"

#include "WMSCapabilities.hpp"

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace csp::lodbodies {

/// Checks whether a dataset is an online configured source eligible for layer discovery.
bool isDatasetEligibleForDiscovery(Plugin::Settings::Dataset const& dataset);

/// Keeps only WMS layers whose names end in the suffix for the requested channel.
std::vector<WMSLayer> filterWMSLayersForChannel(std::vector<WMSLayer> layers, bool isElevation);

/// Determines whether a dataset should be shown in a channel's dropdown.
bool isDatasetVisibleInDropdown(std::string const& datasetName,
    Plugin::Settings::Dataset const& dataset, std::string const& activeDatasetName);

/// Validates a user-provided name, allowing an existing combination only for its original source.
std::string validateLayerCombinationName(std::string name,
    std::map<std::string, Plugin::Settings::Dataset> const& datasets,
    std::string const& sourceName);

/// Refreshes inherited server metadata for persisted discovered datasets and combinations.
void synchronizeDiscoveredDatasetMetadata(Plugin::Settings::Body& body);

/// Validates and joins selected WMS layer names while preserving their requested order.
std::string makeWMSLayerList(
    std::vector<std::string> const& selected, std::vector<WMSLayer> const& available);

} // namespace csp::lodbodies

#endif // CSP_LOD_BODIES_DATASETDISCOVERY_HPP