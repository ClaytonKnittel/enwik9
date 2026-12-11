use arithmetic_coder::{distribution::Distribution, prediction_model::PredictionModel};

use crate::simple_predictor::{byte_distribution::ByteDistribution, byte_token::ByteToken};

#[derive(Clone)]
pub struct BytePredictionModel {
  distr: ByteDistribution,
}

impl BytePredictionModel {
  pub fn new(distr: ByteDistribution) -> Self {
    Self { distr }
  }
}

impl PredictionModel for BytePredictionModel {
  type Token = ByteToken;

  fn predict_next(&self) -> impl Distribution<Token = ByteToken> {
    &self.distr
  }
}
