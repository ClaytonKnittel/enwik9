#include "src/arithmetic_coder.h"

#include "src/bit_stream.h"
#include "src/distribution.h"
#include "src/fixed32.h"
#include "src/prediction_model.h"
#include "src/token.h"

namespace {

class Z {
 public:
  explicit Z(const BitStream& stream)
      : it_(stream.begin()), end_(stream.end()), z_(0) {
    Fixed32 to_add = 1;
    for (uint32_t i = 0; i < Fixed32::kPrecision && it_ != end_; ++i, ++it_) {
      to_add /= 2;
      z_ += static_cast<uint32_t>(*it_) * to_add;
    }
  }

  Fixed32 operator*() const {
    return z_;
  }

 private:
  BitStream::const_iterator it_;
  BitStream::const_iterator end_;
  Fixed32 z_;
};

}  // namespace

ArithmeticCoder::ArithmeticCoder(std::unique_ptr<PredictionModel> model)
    : model_(std::move(model)) {}

BitStream ArithmeticCoder::Encode(std::string input) {
  Fixed32 lo = 0;
  Fixed32 hi = 1;

  std::vector<Token> tokens;
  {
    std::string input_copy = std::move(input);
    tokens = Token::Tokenize(input_copy);
  }

  BitOStream stream;

  size_t middle_zoom_depth = 0;
  for (auto t : tokens) {
    Distribution distribution = model_->PredictNext();
    auto prediction = distribution.prediction(t);

    auto w = hi - lo;
    hi = lo + w * (prediction.c + prediction.p);
    lo = lo + w * prediction.c;

    while (hi < Fixed32::half() || lo > Fixed32::half()) {
      const bool high = lo > Fixed32::half();
      lo = 2 * (lo - static_cast<uint32_t>(high) * Fixed32::half());
      hi = 2 * (hi - static_cast<uint32_t>(high) * Fixed32::half());

      stream.Put(high);
      for (size_t i = 0; i < middle_zoom_depth; ++i) {
        stream.Put(!high);
      }
      middle_zoom_depth = 0;
    }

    while (lo > Fixed32::quarter() && hi < 3 * Fixed32::quarter()) {
      lo = 2 * (lo - Fixed32::quarter());
      hi = 2 * (hi - Fixed32::quarter());
      middle_zoom_depth++;
    }
  }

  const bool high = hi >= 3 * Fixed32::quarter();
  stream.Put(high);
  for (size_t i = 0; i < middle_zoom_depth + 1; ++i) {
    stream.Put(!high);
  }

  return std::move(stream).Finalize();
}

std::string ArithmeticCoder::Decode(const BitStream& stream) {
  // Z z(stream);
  // std::ostringstream out;

  // Fixed32 lo = 0;
  // Fixed32 hi = 1;
  // while (true) {
  //   auto [c, distr] = model_->PredictionOfSample(*z);
  //   out << c;

  //   auto w = hi - lo;
  //   hi = lo + w * (distr.c + distr.p);
  //   lo = lo + w * distr.c;
  // }
}
