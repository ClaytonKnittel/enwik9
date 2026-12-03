#include "src/distribution.h"

#define LIBDIVIDE_NEON 1
#include "src/libdivide.h"

Distribution DistributionBuilder::Build() const {
  size_t total = absl::c_accumulate(
      samples_, 0, [](size_t total, const std::pair<Token, size_t>& sample) {
        return total + sample.second;
      });

  const libdivide::divider<uint64_t> divider(total);

  TokenMap<Fixed32> scaled;
  for (Token t : Token::Range()) {
    scaled[t] = Fixed32::frac(samples_[t], [divider](uint64_t numerator) {
      return numerator / divider;
    });
  }

  // This may not sum to 1 exactly. Evenly distribute the remainder among
  // non-zero elements of the input range.
  Fixed32 remainder =
      1 - absl::c_accumulate(
              scaled, Fixed32::zero(),
              [](Fixed32 total, const std::pair<Token, Fixed32>& val) {
                return total + val.second;
              });

  for (Token t : Token::Range()) {
    if (remainder == 0) break;
    if (samples_[t] == 0) continue;

    scaled[t] += Fixed32::epsilon();
    remainder -= Fixed32::epsilon();
  }

  ABSL_DCHECK_EQ(remainder, Fixed32::zero());
  return Distribution(scaled);
}