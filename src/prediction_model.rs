use crate::{distribution::Distribution, token::Token};

pub trait PredictionModel {
  type Distribution: Distribution;

  fn predict_next(&self) -> Self::Distribution;

  fn advance(&mut self, token: Token);
}
