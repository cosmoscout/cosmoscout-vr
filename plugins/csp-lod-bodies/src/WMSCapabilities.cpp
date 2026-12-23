////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-License-Identifier: MIT

#include "WMSCapabilities.hpp"

#include <curlcpp/curl_easy.h>
#include <curlcpp/curl_option.h>

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace csp::lodbodies {

namespace {

////////////////////////////////////////////////////////////////////////////////////////////////////

std::string trim(std::string value) {
  auto const isNotSpace = [](unsigned char c) { return !std::isspace(c); };
  auto       first      = std::find_if(value.begin(), value.end(), isNotSpace);
  auto       last       = std::find_if(value.rbegin(), value.rend(), isNotSpace).base();

  if (first >= last) {
    return {};
  }

  return std::string(first, last);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

std::string decodeEntities(std::string value) {
  std::vector<std::pair<std::string, std::string>> const entities = {
      {"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&apos;", "'"}, {"&amp;", "&"}};

  for (auto const& [entity, character] : entities) {
    size_t position = 0;
    while ((position = value.find(entity, position)) != std::string::npos) {
      value.replace(position, entity.size(), character);
      position += character.size();
    }
  }

  return value;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

std::string localName(std::string const& name) {
  auto const separator = name.rfind(':');
  return separator == std::string::npos ? name : name.substr(separator + 1);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace

////////////////////////////////////////////////////////////////////////////////////////////////////

std::string WMSCapabilities::getCapabilitiesURL(std::string const& serviceURL) {
  if (serviceURL.empty() || serviceURL == "offline") {
    throw std::invalid_argument("Cannot discover layers from an empty or offline WMS URL.");
  }

  auto const hasQuery = serviceURL.find('?') != std::string::npos;
  auto const suffix   = serviceURL.empty() || serviceURL.back() == '?' || serviceURL.back() == '&'
                            ? ""
                            : (hasQuery ? "&" : "?");

  return serviceURL + suffix + "REQUEST=GetCapabilities&VERSION=1.1.0";
}

////////////////////////////////////////////////////////////////////////////////////////////////////

std::vector<WMSLayer> WMSCapabilities::parse(std::string const& xml) {
  struct LayerInfo {
    std::string mName;
    std::string mTitle;
    size_t      mChildCount{};
  };

  enum class Capture { eNone, eName, eTitle };

  std::vector<WMSLayer> result;
  std::vector<LayerInfo> layerStack;
  std::vector<std::string> elementStack;
  std::unordered_set<std::string> layerNames;
  Capture                 capture       = Capture::eNone;
  size_t                  captureLayer  = 0;
  std::string             capturedValue;
  size_t                  cursor        = 0;

  while (cursor < xml.size()) {
    auto const openTag = xml.find('<', cursor);
    if (openTag == std::string::npos) {
      break;
    }

    if (capture != Capture::eNone && captureLayer < layerStack.size()) {
      capturedValue += xml.substr(cursor, openTag - cursor);
    }

    if (xml.compare(openTag, 4, "<!--") == 0) {
      auto const commentEnd = xml.find("-->", openTag + 4);
      if (commentEnd == std::string::npos) {
        break;
      }
      cursor = commentEnd + 3;
      continue;
    }

    if (xml.compare(openTag, 9, "<![CDATA[") == 0) {
      auto const cdataEnd = xml.find("]]>", openTag + 9);
      if (cdataEnd == std::string::npos) {
        break;
      }
      if (capture != Capture::eNone && captureLayer < layerStack.size()) {
        capturedValue += xml.substr(openTag + 9, cdataEnd - openTag - 9);
      }
      cursor = cdataEnd + 3;
      continue;
    }

    auto const closeTag = xml.find('>', openTag + 1);
    if (closeTag == std::string::npos) {
      break;
    }

    auto tag = trim(xml.substr(openTag + 1, closeTag - openTag - 1));
    cursor   = closeTag + 1;

    if (tag.empty() || tag.front() == '?' || tag.front() == '!') {
      continue;
    }

    bool const closing = tag.front() == '/';
    if (closing) {
      tag.erase(tag.begin());
      tag = trim(tag);
    }

    bool const selfClosing = !closing && !tag.empty() && tag.back() == '/';
    if (selfClosing) {
      tag.pop_back();
      tag = trim(tag);
    }

    auto const nameEnd = tag.find_first_of(" \t\r\n/");
    auto const tagName = localName(tag.substr(0, nameEnd));

    if (closing) {
      if (tagName == "Name" || tagName == "Title") {
        bool const matchesCapture = (capture == Capture::eName && tagName == "Name") ||
                                    (capture == Capture::eTitle && tagName == "Title");
        if (matchesCapture && captureLayer < layerStack.size()) {
          auto value = decodeEntities(trim(capturedValue));
          if (capture == Capture::eName) {
            layerStack[captureLayer].mName = std::move(value);
          } else {
            layerStack[captureLayer].mTitle = std::move(value);
          }
        }
        if (matchesCapture) {
          capture       = Capture::eNone;
          capturedValue = {};
        }
      } else if (tagName == "Layer" && !layerStack.empty()) {
        auto layer = std::move(layerStack.back());
        layerStack.pop_back();

        if (layer.mChildCount == 0 && !layer.mName.empty() &&
            layerNames.insert(layer.mName).second) {
          if (layer.mTitle.empty()) {
            layer.mTitle = layer.mName;
          }
          result.push_back({std::move(layer.mName), std::move(layer.mTitle)});
        }
      }
      if (!elementStack.empty()) {
        elementStack.pop_back();
      }
      continue;
    }

    if (tagName == "Layer") {
      if (!layerStack.empty()) {
        ++layerStack.back().mChildCount;
      }
      layerStack.emplace_back();
      if (selfClosing) {
        layerStack.pop_back();
      }
    } else if ((tagName == "Name" || tagName == "Title") && !layerStack.empty() &&
               !elementStack.empty() && elementStack.back() == "Layer") {
      capture       = tagName == "Name" ? Capture::eName : Capture::eTitle;
      captureLayer  = layerStack.size() - 1;
      capturedValue = {};
      if (selfClosing) {
        capture = Capture::eNone;
      }
    }

    if (!selfClosing) {
      elementStack.push_back(tagName);
    }
  }

  return result;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

std::vector<WMSLayer> WMSCapabilities::fetch(std::string const& serviceURL) {
  auto const url = getCapabilitiesURL(serviceURL);

  std::ostringstream                 response;
  curl::curl_ios<std::ostringstream> responseWriter(response);
  curl::curl_easy                    request(responseWriter);
  request.add<CURLOPT_URL>(url.c_str());
  request.add<CURLOPT_NOSIGNAL>(true);
  request.add<CURLOPT_FOLLOWLOCATION>(true);
  request.add<CURLOPT_CONNECTTIMEOUT>(5L);
  request.add<CURLOPT_TIMEOUT>(10L);
  request.add<CURLOPT_FAILONERROR>(true);
  request.perform();

  auto layers = parse(response.str());
  if (layers.empty()) {
    throw std::runtime_error("The WMS capabilities response contains no named layers.");
  }

  return layers;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace csp::lodbodies