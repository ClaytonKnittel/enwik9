use crate::{distribution::Distribution, token::Token};

pub trait PredictionModel {
  type Token: Token;

  fn predict_next(&self) -> impl Distribution<Token = Self::Token>;

  fn advance(&mut self, _token: Self::Token) {}
}
