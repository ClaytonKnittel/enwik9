use crate::{
  arithmetic_coder::{decoder::decode, encoder::encode},
  prediction_model::PredictionModel,
  token::Token,
};

mod decoder;
mod encoder;
mod zoomer;

pub trait ArithmeticCoder {
  type Token: Token;

  fn encode(&mut self, input: impl Iterator<Item = Self::Token>) -> impl Iterator<Item = bool>;

  fn decode(&mut self, input: impl Iterator<Item = bool>) -> impl Iterator<Item = Self::Token>;
}

impl<T: PredictionModel> ArithmeticCoder for T {
  type Token = <T as PredictionModel>::Token;

  fn encode(&mut self, input: impl Iterator<Item = Self::Token>) -> impl Iterator<Item = bool> {
    encode(input, self)
  }

  fn decode(&mut self, input: impl Iterator<Item = bool>) -> impl Iterator<Item = Self::Token> {
    decode(input, self)
  }
}
