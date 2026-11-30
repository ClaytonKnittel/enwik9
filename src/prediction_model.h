#pragma once

#include "src/char.h"
#include "src/fixed32.h"

struct DistributionSample {
  // Probability of reading this sample
  Fixed32 p;
  // Cumulative probability of all samples lexicographically less than this
  // value
  Fixed32 c;
};

class PredictionModel {
 public:
  virtual ~PredictionModel() = default;

  // Produces the likelihood of seeing `c` next.
  //
  // Advances the state of the model.
  virtual DistributionSample PredictLikelihood(Char c) = 0;

  // Produces a character whose sample range contains `reading`, along with the
  // distribution sample that `PredictLikelihood` would have returned for this
  // character. This is analogous to `PredictLikelihood`. Any reading contained
  // by `Likelihood(c)` passed to `PredictionOfSample` must return `c`.
  //
  // Advances the state of the model.
  virtual std::pair<Char, DistributionSample> PredictionOfSample(
      Fixed32 reading) = 0;
};
