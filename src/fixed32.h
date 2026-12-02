#pragma once

#include <compare>
#include <cstdint>

#include "absl/log/absl_check.h"

// A fixed-point fractional number ranging from [0, 1)
class Fixed32 {
 public:
  static constexpr uint32_t kPrecision = 31;

  consteval Fixed32() : Fixed32(0) {}

  // NOLINTNEXTLINE(google-explicit-constructor)
  consteval Fixed32(uint32_t v) : Fixed32(v * one()) {}

  static constexpr Fixed32 frac(uint32_t num, uint32_t denom) {
    ABSL_DCHECK_LE(num, denom);
    ABSL_DCHECK_NE(denom, 0);
    return Fixed32(EncodedTag{},
                   (static_cast<uint64_t>(num) << kPrecision) / denom);
  }

  static consteval Fixed32 zero() {
    return Fixed32(EncodedTag{}, 0);
  }

  static consteval Fixed32 one() {
    return Fixed32(EncodedTag{}, 1u << kPrecision);
  }

  // The value `1 / 2`
  static consteval Fixed32 half() {
    return one() / 2;
  }

  // The value `1 / 4`
  static consteval Fixed32 quarter() {
    return half() / 2;
  }

  // The smallest non-zero value that can be represented by a `Fixed32`.
  static consteval Fixed32 epsilon() {
    return Fixed32(EncodedTag{}, 1);
  }

  Fixed32 LeftShiftOne() const;

 private:
  struct EncodedTag {};
  constexpr explicit Fixed32(EncodedTag, uint32_t encoding)
      : encoding_(encoding) {}

  friend std::strong_ordering operator<=>(const Fixed32&,
                                          const Fixed32&) = default;

  friend constexpr Fixed32 operator+(const Fixed32& lhs, const Fixed32& rhs) {
    uint32_t encoding = lhs.encoding_ + rhs.encoding_;
    ABSL_DCHECK_LE(encoding, one().encoding_);
    return Fixed32(EncodedTag{}, encoding);
  }

  friend constexpr Fixed32& operator+=(Fixed32& lhs, const Fixed32& rhs) {
    lhs = lhs + rhs;
    return lhs;
  }

  friend constexpr Fixed32 operator-(const Fixed32& lhs, const Fixed32& rhs) {
    ABSL_DCHECK_GE(lhs, rhs);
    return Fixed32(EncodedTag{}, lhs.encoding_ - rhs.encoding_);
  }

  friend constexpr Fixed32 operator*(const Fixed32& lhs, const Fixed32& rhs) {
    uint64_t product = static_cast<uint64_t>(lhs.encoding_) * rhs.encoding_;
    return Fixed32(EncodedTag{}, static_cast<uint32_t>(product >> kPrecision));
  }

  friend constexpr Fixed32 operator*(const Fixed32& lhs, uint32_t n) {
    ABSL_DCHECK_LE(static_cast<uint64_t>(lhs.encoding_) * n, one().encoding_);
    return Fixed32(EncodedTag{}, lhs.encoding_ * n);
  }
  friend constexpr Fixed32 operator*(uint32_t n, const Fixed32& rhs) {
    return rhs * n;
  }

  friend constexpr Fixed32& operator*=(Fixed32& lhs, uint32_t n) {
    lhs = lhs * n;
    return lhs;
  }

  friend constexpr Fixed32 operator/(const Fixed32& lhs, uint32_t divisor) {
    // Check that division will not truncate to 0.
    ABSL_DCHECK_GE(lhs.encoding_, divisor);
    return Fixed32(EncodedTag{}, lhs.encoding_ / divisor);
  }

  friend constexpr Fixed32& operator/=(Fixed32& lhs, uint32_t n) {
    lhs = lhs / n;
    return lhs;
  }

  friend constexpr Fixed32 operator|(const Fixed32& lhs, const Fixed32& rhs) {
    return Fixed32(EncodedTag{}, lhs.encoding_ | rhs.encoding_);
  }

  friend std::ostream& operator<<(std::ostream& out, const Fixed32& n) {
    double d =
        static_cast<double>(n.encoding_) / static_cast<double>(one().encoding_);
    return out << d;
  }

  uint32_t encoding_;
};

inline Fixed32 Fixed32::LeftShiftOne() const {
  ABSL_DCHECK_NE(*this, Fixed32::one());
  constexpr uint32_t kPrecisionMask = (1u << kPrecision) - 1;
  return Fixed32(EncodedTag{}, (encoding_ << 1) & kPrecisionMask);
}
