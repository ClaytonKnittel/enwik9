#pragma once

#include <memory>

#include "absl/status/statusor.h"

#include "src/bit_stream.h"
#include "src/compressor.h"

class ArithmeticCoder : public Compressor {
 public:
  explicit ArithmeticCoder(std::unique_ptr<class PredictionModel>);

  absl::StatusOr<std::string> Decompress(const BitStream&) override;

 private:
  absl::StatusOr<BitOStream> CompressImpl(std::string input) override;

  std::unique_ptr<PredictionModel> model_;
};
