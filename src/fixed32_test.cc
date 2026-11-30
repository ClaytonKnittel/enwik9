#include "src/fixed32.h"

#include "gtest/gtest.h"

namespace {

constexpr Fixed32 kZero = Fixed32::zero();
constexpr Fixed32 kQuarter = Fixed32::quarter();
constexpr Fixed32 kHalf = Fixed32::half();
constexpr Fixed32 kMax = Fixed32::max();

TEST(Fixed32, TestEquality) {
  EXPECT_EQ(kZero, kZero);
  EXPECT_EQ(kMax, kMax);
  EXPECT_NE(kZero, kMax);
  EXPECT_NE(kMax, kZero);
}

TEST(Fixed32, TestInequality) {
  EXPECT_LT(kZero, kMax);
  EXPECT_LE(kZero, kZero);
  EXPECT_LE(kZero, kMax);
  EXPECT_LE(kMax, kMax);

  EXPECT_GT(kMax, kZero);
  EXPECT_GE(kZero, kZero);
  EXPECT_GE(kMax, kZero);
  EXPECT_GE(kMax, kMax);
}

TEST(Fixed32, Arithmetic) {
  EXPECT_EQ(kQuarter + kQuarter, kHalf);
  EXPECT_EQ(kQuarter + kHalf, 3 * kQuarter);

  EXPECT_EQ(kHalf * kZero, kZero);
  EXPECT_EQ(kHalf * kHalf, kQuarter);
  EXPECT_EQ(2 * (kHalf * kQuarter), kQuarter);
}

}  // namespace
