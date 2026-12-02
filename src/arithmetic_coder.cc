#include "src/arithmetic_coder.h"

#include <memory>

#include "absl/status/statusor.h"

#include "src/bit_stream.h"
#include "src/distribution.h"
#include "src/fixed32.h"
#include "src/prediction_model.h"
#include "src/token.h"

namespace {

enum class ZoomDir {
  kLeft = 0,
  kRight = 1,
  kCenter = 2,
};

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

  void Zoom(ZoomDir zoom_dir) {
    Fixed32 offset;
    switch (zoom_dir) {
      case ZoomDir::kCenter:
        offset = Fixed32::quarter();
        break;
      case ZoomDir::kLeft:
        offset = 0;
        break;
      case ZoomDir::kRight:
        offset = Fixed32::half();
        break;
    }
    z_ = 2 * (z_ - offset);

    Fixed32 epsilon =
        it_ != end_ ? static_cast<uint32_t>(*it_++) * Fixed32::epsilon() : 0;
    z_ += epsilon;
  }

 private:
  BitStream::const_iterator it_;
  BitStream::const_iterator end_;
  Fixed32 z_;
};

class Zoomer {
 public:
  template <typename ZoomFn>
  void Advance(const Distribution::Sample& sample, ZoomFn zoom_fn) {
    auto w = hi_ - lo_;
    hi_ = lo_ + w * (sample.c + sample.p);
    lo_ = lo_ + w * sample.c;

    while (hi_ < Fixed32::half() || lo_ > Fixed32::half()) {
      const bool high = lo_ > Fixed32::half();
      lo_ = 2 * (lo_ - static_cast<uint32_t>(high) * Fixed32::half());
      hi_ = 2 * (hi_ - static_cast<uint32_t>(high) * Fixed32::half());

      zoom_fn(high ? ZoomDir::kRight : ZoomDir::kLeft);
    }

    while (lo_ > Fixed32::quarter() && hi_ < 3 * Fixed32::quarter()) {
      lo_ = 2 * (lo_ - Fixed32::quarter());
      hi_ = 2 * (hi_ - Fixed32::quarter());
      zoom_fn(ZoomDir::kCenter);
    }
  }

  Fixed32 lo() const {
    return lo_;
  }

  Fixed32 hi() const {
    return hi_;
  }

  Distribution::Sample PredictionForZ(const Distribution& distr,
                                      Fixed32 z) const {
    auto w = hi_ - lo_;
    auto it = absl::c_find_if(distr, [&](Distribution::Sample s) {
      auto sample_hi = lo_ + w * (s.c + s.p);
      return sample_hi > z;
    });
    ABSL_DCHECK(it != distr.end());
    return *it;
  }

 private:
  Fixed32 lo_ = 0;
  Fixed32 hi_ = 1;
};

}  // namespace

ArithmeticCoder::ArithmeticCoder(std::unique_ptr<PredictionModel> model)
    : model_(std::move(model)) {}

absl::StatusOr<BitOStream> ArithmeticCoder::CompressImpl(std::string input) {
  std::vector<Token> tokens;
  {
    std::string input_copy = std::move(input);
    tokens = Token::Tokenize(input_copy);
  }

  BitOStream stream;
  Zoomer zoomer;

  size_t middle_zoom_depth = 0;
  for (auto t : tokens) {
    Distribution distribution = model_->PredictNext();
    model_->Advance(t);

    auto prediction = distribution.prediction(t);

    zoomer.Advance(prediction, [&](ZoomDir zoom_dir) {
      switch (zoom_dir) {
        case ZoomDir::kCenter:
          middle_zoom_depth++;
          break;
        case ZoomDir::kLeft:
        case ZoomDir::kRight: {
          const bool high = static_cast<bool>(zoom_dir);
          stream.Put(high);
          for (size_t i = 0; i < middle_zoom_depth; ++i) {
            stream.Put(!high);
          }
          middle_zoom_depth = 0;
        }
      }
    });
  }

  const bool high = zoomer.hi() >= 3 * Fixed32::quarter();
  stream.Put(high);
  for (size_t i = 0; i < middle_zoom_depth + 1; ++i) {
    stream.Put(!high);
  }

  return stream;
}

absl::StatusOr<std::string> ArithmeticCoder::Decompress(
    const BitStream& stream) {
  Z z(stream);
  std::ostringstream out;

  Zoomer zoomer;
  while (true) {
    Distribution distr = model_->PredictNext();
    auto sample = zoomer.PredictionForZ(distr, *z);

    if (sample.token == Token::end()) {
      break;
    }

    model_->Advance(sample.token);
    out << sample.token;

    zoomer.Advance(sample, [&z](ZoomDir zoom_dir) {
      z.Zoom(zoom_dir);
    });
  }

  return out.str();
}
