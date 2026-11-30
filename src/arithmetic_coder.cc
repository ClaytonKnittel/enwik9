#include "src/arithmetic_coder.h"

#include "src/bit_stream.h"
#include "src/char.h"
#include "src/fixed32.h"
#include "src/prediction_model.h"

ArithmeticCoder::ArithmeticCoder(std::unique_ptr<PredictionModel> model)
    : model_(std::move(model)) {}

BitStream ArithmeticCoder::Encode(std::string input) {
  auto lo = Fixed32::zero();
  auto hi = Fixed32::one();

  auto chars = Char::ParseString(std::move(input));

  BitOStream stream;

  size_t middle_zoom_depth = 0;
  for (auto c : chars) {
    DistributionSample prediction = model_->PredictLikelihood(c);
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

std::string ArithmeticCoder::Decode(const BitStream& stream) {}
