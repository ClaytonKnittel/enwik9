#pragma once

#include <compare>
#include <cstdint>
#include <limits>

#include "absl/log/absl_check.h"

// A fixed-point fractional number ranging from [0, 1)
class Fixed32 {
 public:
  static consteval Fixed32 zero() {
    return Fixed32(0);
  }

  // The largest value that can be represented by `Fixed32`, which is still
  // `< 1`.
  static consteval Fixed32 max() {
    return Fixed32(std::numeric_limits<uint32_t>::max());
  }

  // The value `1 / 2`
  static consteval Fixed32 half() {
    return max() / 2 + epsilon();
  }

  // The value `1 / 4`
  static consteval Fixed32 quarter() {
    return half() / 2;
  }

 private:
  constexpr explicit Fixed32(uint32_t encoding) : encoding_(encoding) {}

  // The smallest non-zero value that can be represented
  static consteval Fixed32 epsilon() {
    return Fixed32(1);
  }

  friend std::strong_ordering operator<=>(const Fixed32&,
                                          const Fixed32&) = default;

  friend constexpr Fixed32 operator+(const Fixed32& lhs, const Fixed32& rhs) {
    uint32_t encoding = lhs.encoding_ + rhs.encoding_;
    ABSL_DCHECK_GE(encoding, lhs.encoding_);
    return Fixed32(encoding);
  }

  friend constexpr Fixed32 operator-(const Fixed32& lhs, const Fixed32& rhs) {
    ABSL_DCHECK_GE(lhs, rhs);
    return Fixed32(lhs.encoding_ - rhs.encoding_);
  }

  friend constexpr Fixed32 operator*(const Fixed32& lhs, const Fixed32& rhs) {
    uint64_t product = static_cast<uint64_t>(lhs.encoding_) * rhs.encoding_;
    return Fixed32(static_cast<uint32_t>(product >> 32));
  }

  friend constexpr Fixed32 operator*(const Fixed32& lhs, uint32_t n) {
    ABSL_DCHECK_LE(static_cast<uint64_t>(lhs.encoding_) * n,
                   std::numeric_limits<uint32_t>::max());
    return Fixed32(lhs.encoding_ * n);
  }
  friend constexpr Fixed32 operator*(uint32_t n, const Fixed32& rhs) {
    return rhs * n;
  }

  friend constexpr Fixed32 operator/(const Fixed32& lhs, uint32_t divisor) {
    // Check that division will not truncate to 0.
    ABSL_DCHECK_GE(lhs.encoding_, divisor);
    return Fixed32(lhs.encoding_ / divisor);
  }

  friend std::ostream& operator<<(std::ostream& out, const Fixed32& n) {
    double d =
        static_cast<double>(n.encoding_) /
        static_cast<double>(
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1);
    return out << d;
  }

  uint32_t encoding_;
};
