#pragma once

#include <string_view>

#include "gtest/gtest.h"

#include "src/bit_stream.h"

inline void ExpectBitStreamIs(const BitStream& stream,
                              std::string_view expected) {
  std::ostringstream out;
  for (bool b : stream) {
    out << (b ? '1' : '0');
  }
  EXPECT_EQ(out.str(), expected);
}
