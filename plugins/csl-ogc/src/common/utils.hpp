////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-License-Identifier: MIT

#ifndef CSL_OGC_UTILS_HPP
#define CSL_OGC_UTILS_HPP

#include "csl_ogc_export.hpp"

#include "../../../src/cs-utils/convert.hpp"

#include <VistaTools/tinyXML/tinyxml.h>

#include <nlohmann/json.hpp>

#include <optional>
#include <regex>

namespace csl::ogc {

/// Struct for storing a geographical bounding box for a map.
/// Coordinates should be given in degrees.
struct CSL_OGC_EXPORT Bounds2D {
  double mMinLon{-180.};
  double mMaxLon{180.};
  double mMinLat{-90.};
  double mMaxLat{90.};

  Bounds2D() = default;

  Bounds2D(double minLon, double maxLon, double minLat, double maxLat)
      : mMinLon(minLon)
      , mMaxLon(maxLon)
      , mMinLat(minLat)
      , mMaxLat(maxLat) {}

  bool operator!=(const Bounds2D& rhs) const {
    return mMinLon != rhs.mMinLon || mMaxLon != rhs.mMaxLon || mMinLat != rhs.mMinLat ||
           mMaxLat != rhs.mMaxLat;
  }

  bool operator==(const Bounds2D& rhs) const {
    return mMinLon == rhs.mMinLon && mMaxLon == rhs.mMaxLon && mMinLat == rhs.mMinLat &&
           mMaxLat == rhs.mMaxLat;
  }
};

struct CSL_OGC_EXPORT Bounds3D : public Bounds2D {
  double mMinHeight = 0;
  double mMaxHeight = 100'000;

  Bounds3D() = default;

  Bounds3D(double minLon, double maxLon, double minLat, double maxLat, double minHeight,
      double maxHeight)
      : Bounds2D(minLon, maxLon, minLat, maxLat)
      , mMinHeight(minHeight)
      , mMaxHeight(maxHeight) {
  }

  bool operator!=(const Bounds3D& rhs) const {
    return mMinLon != rhs.mMinLon || mMaxLon != rhs.mMaxLon || mMinLat != rhs.mMinLat ||
           mMaxLat != rhs.mMaxLat || mMinHeight != rhs.mMinHeight || mMaxHeight != rhs.mMaxHeight;
  }

  bool operator==(const Bounds3D& rhs) const {
    return mMinLon == rhs.mMinLon && mMaxLon == rhs.mMaxLon && mMinLat == rhs.mMinLat &&
           mMaxLat == rhs.mMaxLat && mMinHeight == rhs.mMinHeight && mMaxHeight == rhs.mMaxHeight;
  }
};

void CSL_OGC_EXPORT from_json(nlohmann::json const& j, Bounds2D& o);
void CSL_OGC_EXPORT to_json(nlohmann::json& j, Bounds2D const& o);

void CSL_OGC_EXPORT from_json(nlohmann::json const& j, Bounds3D& o);
void CSL_OGC_EXPORT to_json(nlohmann::json& j, Bounds3D const& o);

/// Struct for the duration of the WMS time step.
/// Ideally only one of the members should be non-zero.
struct CSL_OGC_EXPORT Duration {
  int                              mYears        = 0;
  int                              mMonths       = 0;
  boost::posix_time::time_duration mTimeDuration = boost::posix_time::seconds(0);

  /// Checks whether the object represents a non-zero duration.
  bool isDuration() const;

  inline bool operator==(const Duration& rhs) const {
    return mYears == rhs.mYears && mMonths == rhs.mMonths && mTimeDuration == rhs.mTimeDuration;
  }
};

/// Struct of timeintervals of the data set.
struct CSL_OGC_EXPORT TimeInterval {
  std::chrono::utc_clock::time_point mStartTime;    ///< The beginning of the interval.
  std::chrono::utc_clock::time_point mEndTime;      ///< The end of the interval.
  std::chrono::utc_clock::duration mSampleDuration; ///< The duration of one sample in WMS interval.
  std::string                      mFormat;         ///< The string format of time values.

  inline bool operator==(const TimeInterval& rhs) const {
    return mStartTime == rhs.mStartTime && mEndTime == rhs.mEndTime && mFormat == rhs.mFormat &&
           mSampleDuration == rhs.mSampleDuration;
  }
  inline bool operator!=(const TimeInterval& rhs) const {
    return !(*this == rhs);
  }
};

/// This namespace contains some utility functions for:
/// A) Handling the format used by WMS for describing temporal data
///     The valid times for a given layer are generally specified as a comma-seperated list of
///     either single points in time or of temporal ranges expressed using the syntax
///     'start/end/period', where start and end are points in time and period is given using the
///     duration format specified by ISO 8601.
///     Points in time are specified using the ISO 8601:2000 "extended" format. Because
///     least-significant digits may be omitted for data of low temporal precision, the functions in
///     cs::utils::convert::time can not be used here. Some servers only accept times of the same
///     precision as the one given in the layer capabilities, so the precision is saved as a format
///     string in TimeInterval objects.
/// B) More convenient parsing of XML documents
///     Adds some function templates for getting generic types from XML elements. Uses
///     std::optionals as return values to signify whether a value was found or not.
namespace utils {

/// Create formatted date, time string from time value.
std::string CSL_OGC_EXPORT timeToString(std::string const& format, std::chrono::utc_clock::time_point time);

/// Match years, months, days, etc. in regex input string and calculate duration.
void CSL_OGC_EXPORT matchDuration(
    std::string const& input, std::regex const& re, Duration& duration);

/// Determine interval duration from string regex.
void CSL_OGC_EXPORT timeDuration(std::string const& isoString, Duration& duration);

/// Convert date from string to time.
void CSL_OGC_EXPORT convertIsoDate(std::string& date, std::chrono::utc_clock::time_point& time);

/// Parse time intervals from string.
void CSL_OGC_EXPORT parseIsoString(
    std::string const& isoString, std::vector<TimeInterval>& timeIntervals);

/// Check whether the given time is inside one of the time intervals.
/// Then calculate the start time of the current sample if it is in the interval.
/// If the time is in an interval, the 'foundInterval' parameter will be set to it.
bool CSL_OGC_EXPORT timeInIntervals(std::chrono::utc_clock::time_point& time,
    std::vector<TimeInterval> const& timeIntervals, TimeInterval& foundInterval);

/// Adds the interval duration to the given time.
/// The duration can be either in years, months or in time_duration.
/// Adds the interval multiple times, if it is specified (e.g. for pre-fetch).
std::chrono::utc_clock::time_point CSL_OGC_EXPORT addDurationToTime(
    std::chrono::utc_clock::time_point time, std::chrono::utc_clock::duration, int multiplier = 1);

/// Tries to get a nested element.
/// Starts at baseElement and then descends into the children given as childPath.
/// The return value is nullptr if the requested element is not present.
VistaXML::TiXmlNode* getElement(
    VistaXML::TiXmlNode* baseElement, std::vector<std::string> const& childPath);

/// Tries to get the value contained in a XML element.
/// Starts at baseElement and then descends into the children given as childPath.
/// The return value is empty if the requested element is not present.
template <typename T>
std::optional<T> getElementValue(
    VistaXML::TiXmlNode* baseElement, std::vector<std::string> const& childPath = {}) {
  VistaXML::TiXmlNode* element = getElement(baseElement, childPath);
  if (element != nullptr && element->FirstChild() != nullptr) {
    if constexpr (std::is_same_v<T, std::string>) {
      return element->FirstChild()->ValueStr();
    } else {
      std::stringstream text;
      text << element->FirstChild()->ValueStr();
      T value;
      if (text >> value) {
        return value;
      }
    }
  }
  return {};
}

/// Tries to get the value of an integer attribute representing a size.
/// The returned value (inner optional) is empty if the attribute specifies an unlimited size.
/// The return value (outer optional) is empty if the requested attribute is not present.
std::optional<std::optional<int>> CSL_OGC_EXPORT getSizeAttribute(
    VistaXML::TiXmlElement* element, std::string const& attributeName);

/// Gets the value of the given attribute on the given element.
/// The return value is empty if the requested element is not present.
template <typename T>
std::optional<T> getAttribute(
    VistaXML::TiXmlElement const* element, std::string const& attributeName) {
  T   value;
  int result = element->QueryValueAttribute<T>(attributeName, &value);
  if (result == VistaXML::TIXML_SUCCESS) {
    return value;
  }
  return {};
}

/// QueryValueAttribute does not work for strings containing spaces, so Attribute is used instead.
template <>
std::optional<std::string> CSL_OGC_EXPORT getAttribute<std::string>(
    VistaXML::TiXmlElement const* element, std::string const& attributeName);

/// Booleans may be given as either integers (0->false, 1->true) or strings.
template <>
std::optional<bool> CSL_OGC_EXPORT getAttribute<bool>(
    VistaXML::TiXmlElement const* element, std::string const& attributeName);

/// Sets the given var to the value of the optional, if it is present.
template <typename T>
void setOrKeep(T& var, std::optional<T> const& optional) {
  var = optional.value_or(var);
}

/// Sets the given var to the value of the optional, if it is present.
template <typename T>
void setOrKeep(std::optional<T>& var, std::optional<T> const& optional) {
  if (optional.has_value()) {
    var = optional.value();
  }
}

/// Splits a string at each delimiter position
template <typename Out>
void split(const std::string& s, char delim, Out result) {
  std::istringstream iss(s);
  std::string        item;
  while (std::getline(iss, item, delim)) {
    *result++ = item;
  }
}

std::vector<std::string> split(const std::string& s, char delim);

/// Converts a double to string without trailing zeros or decimal point if not needed
std::string toStringWithoutTrailing(double value);

} // namespace utils

} // namespace csl::ogc

#endif // CSL_OGC_UTILS_HPP
