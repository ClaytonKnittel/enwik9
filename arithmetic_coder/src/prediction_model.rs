use crate::{distribution::Distribution, token::Token};

pub trait PredictionModel {
  type Token: Token;

  fn predict_next(&self) -> impl Distribution<Token = Self::Token>;

  #[allow(unused_variables)]
  fn advance(&mut self, token: Self::Token) {}
}
