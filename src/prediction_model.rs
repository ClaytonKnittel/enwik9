use crate::{distribution::Distribution, token::Token};

pub trait PredictionModel {
  type Token: Token;
  type Distribution: Distribution<Token = Self::Token>;

  fn predict_next(&self) -> Self::Distribution;

  fn advance(&mut self, _token: Self::Token) {}
}
