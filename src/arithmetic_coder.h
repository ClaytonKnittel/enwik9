#pragma once

#include <memory>

#include "src/bit_stream.h"

class ArithmeticCoder {
 public:
  explicit ArithmeticCoder(std::unique_ptr<class PredictionModel>);

  BitStream Encode(std::string input);

  std::string Decode(const BitStream& stream);

 private:
  std::unique_ptr<PredictionModel> model_;
};
