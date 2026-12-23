////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-License-Identifier: MIT

#ifndef CSP_LOD_BODIES_WMSCAPABILITIES_HPP
#define CSP_LOD_BODIES_WMSCAPABILITIES_HPP

#include <string>
#include <vector>

namespace csp::lodbodies {

/// A named layer exposed by a Web Map Service.
struct WMSLayer {
  std::string mName;
  std::string mTitle;
};

/// Retrieves and parses layer information from a WMS GetCapabilities response.
class WMSCapabilities {
 public:
  static std::string getCapabilitiesURL(std::string const& serviceURL);
  static std::vector<WMSLayer> parse(std::string const& xml);
  static std::vector<WMSLayer> fetch(std::string const& serviceURL);
};

} // namespace csp::lodbodies

#endif // CSP_LOD_BODIES_WMSCAPABILITIES_HPP