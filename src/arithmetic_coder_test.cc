#include "src/arithmetic_coder.h"

#include <memory>
#include <random>
#include <string_view>

#include "gtest/gtest.h"

#include "src/bit_stream.h"
#include "src/distribution.h"
#include "src/fixed32.h"
#include "src/prediction_model.h"
#include "src/test_util.h"
#include "src/token.h"

namespace {

class UniformAB : public PredictionModel {
 public:
  Distribution PredictNext() const override {
    static constexpr Fixed32 kP = Fixed32::half() / 3 * 2;

    return Distribution({
        {Token::Ascii('a'), kP},
        {Token::Ascii('b'), (1 - kP) / 2},
        {Token::end(), (1 - kP - (1 - kP) / 2)},
    });
  }
};

struct Range {
  Fixed32 min;
  Fixed32 max;
};

Range ApproximateFinalRange(PredictionModel& model, std::string_view input) {
  Fixed32 lo = 0;
  Fixed32 hi = 1;

  for (auto t : Token::Tokenize(input)) {
    auto distr = model.PredictNext();
    auto sample = distr.prediction(t);
    auto w = hi - lo;
    hi = lo + w * (sample.c + sample.p);
    lo = lo + w * sample.c;
  }

  return {.min = lo, .max = hi};
}

Range RangeForEncoding(const BitStream& stream) {
  Fixed32 total = 0;
  Fixed32 f = 1;

  for (bool b : stream) {
    f /= 2;
    total += static_cast<uint32_t>(b) * f;
  }

  return {.min = total, .max = total + f};
}

template <typename Model>
void ExpectRangeCoversEncoding(std::string_view input) {
  Model model;
  auto input_range = ApproximateFinalRange(model, input);

  ArithmeticCoder coder(std::make_unique<Model>());
  BitStream stream = coder.Encode(std::string(input));
  auto encoding_range = RangeForEncoding(stream);

  static constexpr Fixed32 kTolerance = Fixed32(1) / (1u << 24);
  EXPECT_GE(encoding_range.min + kTolerance, input_range.min);
  EXPECT_LE(encoding_range.max - kTolerance, input_range.max);
}

std::string RandomInput(std::mt19937& rng) {
  std::uniform_int_distribution<> distr(1, 16);
  size_t len = distr(rng);

  std::uniform_int_distribution<> char_distr(0, 1);
  std::string s;
  s.reserve(len);
  for (size_t i = 0; i < len; ++i) {
    s.push_back('a' + char_distr(rng));
  }

  return s;
}

template <typename Model>
void ExpectRoundtrips(std::string_view input) {
  BitStream encoded_stream = [input]() {
    ArithmeticCoder coder(std::make_unique<Model>());
    return coder.Encode(std::string(input));
  }();

  ArithmeticCoder decoder(std::make_unique<Model>());
  std::string result = decoder.Decode(encoded_stream);

  EXPECT_EQ(result, input);
}

TEST(ArithmeticCoder, EncodeSimple) {
  ExpectRangeCoversEncoding<UniformAB>("ab");

  ArithmeticCoder coder(std::make_unique<UniformAB>());
  BitStream result = coder.Encode("ab");

  ExpectBitStreamIs(result, "100100");
}

TEST(ArithmeticCoder, DecodeSimple) {
  ArithmeticCoder coder(std::make_unique<UniformAB>());

  EXPECT_EQ(coder.Decode(BitStream::FromBits("100100")), "ab");
}

TEST(ArithmeticCoder, FuzzExpectRangeCoversEncoding) {
  static constexpr size_t kIters = 10000;
  std::mt19937 rng(83295791);

  for (size_t i = 0; i < kIters; ++i) {
    std::string input = RandomInput(rng);
    ExpectRangeCoversEncoding<UniformAB>(input);
  }
}

TEST(ArithmeticCoder, FuzzRoundtrip) {
  static constexpr size_t kIters = 10000;
  std::mt19937 rng(2585497923);

  for (size_t i = 0; i < kIters; ++i) {
    std::string input = RandomInput(rng);
    ExpectRoundtrips<UniformAB>(input);
  }
}

}  // namespace
