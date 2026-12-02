#include "src/arithmetic_coder.h"

#include <memory>
#include <random>
#include <string_view>

#include "absl/status/status_matchers.h"
#include "gtest/gtest.h"

#include "src/bit_stream.h"
#include "src/distribution.h"
#include "src/fixed32.h"
#include "src/prediction_model.h"
#include "src/simple_predictor.h"
#include "src/test_util.h"
#include "src/token.h"

namespace {

using ::absl_testing::IsOkAndHolds;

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
  ASSERT_OK_AND_ASSIGN(BitStream stream, coder.Compress(std::string(input)));
  auto encoding_range = RangeForEncoding(stream);

  static constexpr Fixed32 kTolerance = Fixed32(1) / (1u << 24);
  EXPECT_GE(encoding_range.min + kTolerance, input_range.min);
  EXPECT_LE(encoding_range.max - kTolerance, input_range.max);
}

std::string RandomInput(std::mt19937& rng, size_t max_len) {
  std::uniform_int_distribution<> distr(1, max_len);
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
  ASSERT_OK_AND_ASSIGN(BitStream encoded_stream, [input]() {
    ArithmeticCoder coder(std::make_unique<Model>());
    return coder.Compress(std::string(input));
  }());

  ArithmeticCoder decoder(std::make_unique<Model>());
  ASSERT_OK_AND_ASSIGN(std::string result, decoder.Decompress(encoded_stream));

  EXPECT_EQ(result, input);
}

TEST(ArithmeticCoder, EncodeSimple) {
  ExpectRangeCoversEncoding<UniformAB>("ab");

  ArithmeticCoder coder(std::make_unique<UniformAB>());
  ASSERT_OK_AND_ASSIGN(BitStream result, coder.Compress("ab"));

  ExpectBitStreamIs(result, "100100");
}

TEST(ArithmeticCoder, DecodeSimple) {
  ArithmeticCoder coder(std::make_unique<UniformAB>());

  EXPECT_THAT(coder.Decompress(BitStream::FromBits("100100")),
              IsOkAndHolds("ab"));
}

TEST(ArithmeticCoder, FuzzExpectRangeCoversEncoding) {
  static constexpr size_t kIters = 10000;
  std::mt19937 rng(83295791);

  for (size_t i = 0; i < kIters; ++i) {
    std::string input = RandomInput(rng, /*max_len=*/16);
    ExpectRangeCoversEncoding<UniformAB>(input);
  }
}

TEST(ArithmeticCoder, FuzzRoundtrip) {
  static constexpr size_t kIters = 500;
  std::mt19937 rng(2585497923);

  for (size_t i = 0; i < kIters; ++i) {
    std::string input = RandomInput(rng, /*max_len=*/1024);
    ExpectRoundtrips<UniformAB>(input);
  }
}

TEST(ArithmeticCoder, EncodeHighlyCompressible) {
  static constexpr size_t kNumB = 21;
  // We can have 21 'b' characters and still only output a single bit.
  ASSERT_GE(pow(31. / 32, kNumB), 0.5);

  struct VeryLikelyB : public PredictionModel {
    Distribution PredictNext() const override {
      if (num_b_ == kNumB) {
        return Distribution({{Token::end(), Fixed32::one()}});
      }

      static constexpr Fixed32 kPb = (Fixed32::one() / 32) * 31;
      static constexpr Fixed32 kPa = (1 - kPb) / 2;

      return Distribution({
          {Token::Ascii('a'), kPa},
          {Token::Ascii('b'), kPb},
          {Token::end(), 1 - kPa - kPb},
      });
    }

    void Advance(Token) override {
      num_b_++;
    }

    size_t num_b_ = 0;
  };

  ArithmeticCoder coder(std::make_unique<VeryLikelyB>());
  ASSERT_OK_AND_ASSIGN(BitStream result,
                       coder.Compress(std::string(kNumB, 'b')));

  ExpectBitStreamIs(result, "10");

  ArithmeticCoder decoder(std::make_unique<VeryLikelyB>());
  EXPECT_THAT(decoder.Decompress(BitStream::FromBits("10")),
              IsOkAndHolds(std::string(kNumB, 'b')));
}

TEST(ArithmeticCoder, EncodeHighlyIncompressible) {
  struct VeryLikelyEnd : public PredictionModel {
    Distribution PredictNext() const override {
      static constexpr Fixed32 kPa = Fixed32::one() / 32;

      return Distribution({
          {Token::Ascii('a'), kPa},
          {Token::end(), 1 - kPa},
      });
    }
  };

  ExpectRoundtrips<VeryLikelyEnd>("aaa");
}

TEST(ArithmeticCoder, SimplePredictor) {
  ExpectRoundtrips<SimplePredictor>(
      "The name of the Hakka people who are the predominant original native "
      "speakers of the language literally means &quot;guest families&quot; or "
      "&quot;guest people&quot;:  ''Ha'' &amp;#23458; (Mandarin: "
      "k&amp;egrave;) means &quot;guest&quot;, and ''ka'' &amp;#23478; "
      "(Mandarin: jia) means &quot;family&quot;. Amongst themselves, Hakka "
      "people variously called their language Hak-ka-fa (-va) "
      "&amp;#23458;&amp;#23478;&amp;#35486;, Hak-fa (-va), "
      "&amp;#23458;&amp;#35486;, Tu-gong-dung-fa (-va) "
      "&amp;#22303;&amp;#24291;&amp;#26481;&amp;#35441;, literally, "
      "&quot;Native Guangdong language,&quot; and Ngai-fa (-va) "
      "𠊎&amp;#35441;, &quot;My/our language&quot;.");
}

}  // namespace
