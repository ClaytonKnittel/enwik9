#pragma once

#include <cstdint>

#include "absl/log/absl_check.h"
#include "absl/numeric/bits.h"

#include "src/util.h"

class Align {
 public:
  constexpr explicit Align(uint64_t align) : align_(align) {
    ABSL_DCHECK(absl::has_single_bit(align));
  }

  uint64_t align() const {
    return align_;
  }

  template <typename T>
  T Ceil(T val) {
    return (val + align_ - 1) & ~(align_ - 1);
  }

  template <typename T>
  T CeilDiv(T val) {
    ASSUME(align_ != 0);
    return (val + align_ - 1) >> absl::countr_zero(align_);
  }

 private:
  uint64_t align_;
};
