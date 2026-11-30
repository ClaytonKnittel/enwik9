#include "src/arithmetic_coder.h"

#include <memory>
#include <random>
#include <string_view>

#include "gtest/gtest.h"

#include "src/bit_stream.h"
#include "src/char.h"
#include "src/fixed32.h"
#include "src/prediction_model.h"
#include "src/test_util.h"

namespace {

class UniformABC : public PredictionModel {
 public:
  static constexpr Fixed32 kP = Fixed32::half() / 3 * 2;

  static constexpr Char kChars[3] = {Char::ascii('a'), Char::ascii('b'),
                                     Char::ascii('c')};
  static constexpr Fixed32 kPs[3] = {kP, (1 - kP) / 2, (1 - kP - (1 - kP) / 2)};
  static constexpr Fixed32 kCs[4] = {0, kPs[0], kPs[0] + kPs[1], 1};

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

DistributionSample ApproximateFinalRange(PredictionModel& model,
                                         std::string_view input) {
  Fixed32 lo = 0;
  Fixed32 hi = 1;

  for (auto c : Char::ParseString(input)) {
    auto sample = model.PredictLikelihood(c);
    auto w = hi - lo;
    hi = lo + w * (sample.c + sample.p);
    lo = lo + w * sample.c;
  }

  return {.c = lo, .p = hi - lo};
}

DistributionSample RangeForEncoding(const BitStream& stream) {
  Fixed32 total = 0;
  Fixed32 f = 1;

  for (bool b : stream) {
    f /= 2;
    total += static_cast<uint32_t>(b) * f;
  }

  return {.c = total, .p = f};
}

template <typename Model>
void ExpectRangeCoversEncoding(std::string_view input) {
  Model model;
  auto input_range = ApproximateFinalRange(model, input);

  ArithmeticCoder coder(std::make_unique<Model>());
  BitStream stream = coder.Encode(std::string(input));
  auto encoding_range = RangeForEncoding(stream);

  static constexpr Fixed32 kTolerance = Fixed32(1) / (1u << 24);
  EXPECT_GE(encoding_range.c + kTolerance, input_range.c);
  EXPECT_LE(encoding_range.c + encoding_range.p - kTolerance,
            input_range.c + input_range.p);
}

std::string RandomInput(std::mt19937& rng) {
  std::uniform_int_distribution<> distr(1, 16);
  size_t len = distr(rng);

  std::uniform_int_distribution<> char_distr(0, 2);
  std::string s;
  s.reserve(len);
  for (size_t i = 0; i < len; ++i) {
    s.push_back('a' + char_distr(rng));
  }

  return s;
}

TEST(ArithmeticCoder, EncodeSimple) {
  ExpectRangeCoversEncoding<UniformABC>("abc");

  ArithmeticCoder coder(std::make_unique<UniformABC>());
  BitStream result = coder.Encode("abc");

  ExpectBitStreamIs(result, "00110");
}

TEST(ArithmeticCoder, FuzzInputs) {
  static constexpr size_t kIters = 10000;
  std::mt19937 rng(83295791);

  for (size_t i = 0; i < kIters; ++i) {
    std::string input = RandomInput(rng);
    ExpectRangeCoversEncoding<UniformABC>(input);
  }
}

}  // namespace
