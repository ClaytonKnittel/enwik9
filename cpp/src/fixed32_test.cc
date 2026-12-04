#include "src/fixed32.h"

#include "gtest/gtest.h"

namespace {

constexpr Fixed32 kZero = Fixed32::zero();
constexpr Fixed32 kQuarter = Fixed32::quarter();
constexpr Fixed32 kHalf = Fixed32::half();
constexpr Fixed32 kOne = Fixed32::one();

TEST(Fixed32, TestEquality) {
  EXPECT_EQ(kZero, kZero);
  EXPECT_EQ(kOne, kOne);
  EXPECT_NE(kZero, kOne);
  EXPECT_NE(kOne, kZero);
}

TEST(Fixed32, TestInequality) {
  EXPECT_LT(kZero, kOne);
  EXPECT_LE(kZero, kZero);
  EXPECT_LE(kZero, kOne);
  EXPECT_LE(kOne, kOne);

  EXPECT_GT(kOne, kZero);
  EXPECT_GE(kZero, kZero);
  EXPECT_GE(kOne, kZero);
  EXPECT_GE(kOne, kOne);
}

TEST(Fixed32, Arithmetic) {
  EXPECT_EQ(kHalf + kHalf, kOne);
  EXPECT_EQ(kQuarter + kQuarter, kHalf);
  EXPECT_EQ(kQuarter + kHalf, 3 * kQuarter);

  EXPECT_EQ(kOne * kOne, kOne);
  EXPECT_EQ(kHalf * kOne, kHalf);
  EXPECT_EQ(kHalf * kZero, kZero);
  EXPECT_EQ(kHalf * kHalf, kQuarter);
  EXPECT_EQ(2 * (kHalf * kQuarter), kQuarter);
}

}  // namespace
