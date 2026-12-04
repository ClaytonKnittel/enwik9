#pragma once

#include "src/distribution.h"
#include "src/prediction_model.h"
#include "src/token.h"

// A simple online predictor model that learns the character distribution
// online.
class SimplePredictor : public PredictionModel {
 public:
  SimplePredictor() {
    for (Token t : Token::Range()) {
      distr_[t]++;
    }
  }

  Distribution PredictNext() const override {
    return distr_.Build();
  }

  void Advance(Token t) override {
    distr_[t]++;
  }

 private:
  DistributionBuilder distr_;
};
