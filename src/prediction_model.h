#pragma once

#include "src/char.h"
#include "src/distribution.h"

class PredictionModel {
 public:
  virtual ~PredictionModel() = default;

  // Produces a distribution over next possible characters.
  virtual Distribution PredictNext() const = 0;

  // Advances the state of the model from seeing the given `Char` next.
  virtual void Advance(Char) {}
};
