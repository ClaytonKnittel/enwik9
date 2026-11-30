#include "src/arithmetic_coder.h"

#include <memory>

#include "gtest/gtest.h"

#include "src/bit_stream.h"
#include "src/char.h"
#include "src/fixed32.h"
#include "src/prediction_model.h"
#include "src/test_util.h"

namespace {

class UniformABC : public PredictionModel {
  static constexpr Fixed32 kP = Fixed32::half() / 3 * 2;

  static constexpr Char kChars[3] = {Char::ascii('a'), Char::ascii('b'),
                                     Char::ascii('c')};
  static constexpr Fixed32 kPs[3] = {kP, (1 - kP) / 2, (1 - kP - (1 - kP) / 2)};
  static constexpr Fixed32 kCs[4] = {0, kPs[0], kPs[0] + kPs[1], 1};

 public:
  DistributionSample PredictLikelihood(Char c) override {
    size_t i = std::find(kChars, kChars + 3, c) - kChars;
    return DistributionSample{.c = kCs[i], .p = kPs[i]};
  }

  std::pair<Char, DistributionSample> PredictionOfSample(
      Fixed32 reading) override {
    size_t i = std::lower_bound(kCs, kCs + 4, reading) - &kCs[1];
    return {kChars[i], DistributionSample{.c = kCs[i], .p = kPs[i]}};
  }
};

TEST(ArithmeticCoder, EncodeSimple) {
  ArithmeticCoder coder(std::make_unique<UniformABC>());
  BitStream result = coder.Encode("abc");

  ExpectBitStreamIs(result, "001");
}

}  // namespace
