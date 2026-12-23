////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-License-Identifier: MIT

#include "../../src/cs-utils/utils.hpp"
#include "../../src/cs-utils/doctest.hpp"

namespace cs::utils {
TEST_CASE("cs::utils::contains(std::string, std::string)") {
  CHECK_UNARY(contains("lorem ipsum", "lor"));
  CHECK_UNARY(contains("lorem ipsum", "psum"));
  CHECK_UNARY(contains("lorem ipsum", "m"));

  CHECK_UNARY_FALSE(contains("lorem ipsum", "emi"));
  CHECK_UNARY_FALSE(contains("lorem ipsum", "sum "));

  CHECK_UNARY(contains("", ""));
  CHECK_UNARY(contains("a", ""));
  CHECK_UNARY(contains("ab", "a"));
  CHECK_UNARY(contains("aa", "a"));

  CHECK_UNARY_FALSE(contains("", "a"));
  CHECK_UNARY_FALSE(contains("b", "a"));
  CHECK_UNARY_FALSE(contains("ab", "ba"));
  CHECK_UNARY_FALSE(contains("a", " "));
};

TEST_CASE("cs::utils::toString") {
  CHECK_EQ(toString(5), "5");
  CHECK_EQ(toString(std::string("\b\f\n\r\t\\\"\x01", 8)),
      "\"\\b\\f\\n\\r\\t\\\\\\\"\\u0001\"");
  CHECK_EQ(toString(std::string("\xC3\xA9", 2)), std::string("\"\xC3\xA9\"", 4));
}

TEST_CASE("cs::utils::startsWith") {
  CHECK_UNARY(startsWith("lorem ipsum", "lor"));
  CHECK_UNARY(startsWith("lorem ipsum", "lorem ipsum"));

  CHECK_UNARY_FALSE(startsWith("lorem ipsum", "orem"));
  CHECK_UNARY_FALSE(startsWith("lorem ipsum", "lorem ipsum foo"));
  CHECK_UNARY_FALSE(startsWith("lorem ipsum", "abracadabra simsalabim"));
}

TEST_CASE("cs::utils::endsWith") {
  CHECK_UNARY(endsWith("lorem ipsum", "sum"));
  CHECK_UNARY(endsWith("lorem ipsum", "m"));
  CHECK_UNARY(endsWith("lorem ipsum", "lorem ipsum"));
  CHECK_UNARY_FALSE(endsWith("lorem ipsum", "ipsu"));
  CHECK_UNARY_FALSE(endsWith("lorem ipsum", "foo lorem ipsum"));
  CHECK_UNARY_FALSE(endsWith("lorem ipsum", "abracadabra simsalabim"));
}

} // namespace cs::utils