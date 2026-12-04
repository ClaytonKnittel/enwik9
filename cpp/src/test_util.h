#pragma once

#include <string_view>

#include "absl/status/status_matchers.h"  // IWYU pragma: keep
#include "gtest/gtest.h"

#include "src/bit_stream.h"

#define STATUS_MACROS_IMPL_CONCAT_INNER_(x, y) x##y
#define STATUS_MACROS_IMPL_CONCAT_(x, y)       STATUS_MACROS_IMPL_CONCAT_INNER_(x, y)

#define ASSERT_OK_AND_ASSIGN(lhs, rexpr) \
  ASSERT_OK_AND_ASSIGN_IMPL_(            \
      STATUS_MACROS_IMPL_CONCAT_(_status_or_value, __LINE__), lhs, rexpr)

#define ASSERT_OK_AND_ASSIGN_IMPL_(statusor, lhs, rexpr) \
  auto statusor = (rexpr);                               \
  ASSERT_THAT(statusor, ::absl_testing::IsOk());         \
  lhs = std::move(statusor).value()

inline void ExpectBitStreamIs(const BitStream& stream,
                              std::string_view expected) {
  std::ostringstream out;
  for (bool b : stream) {
    out << (b ? '1' : '0');
  }
  EXPECT_EQ(out.str(), expected);
}
