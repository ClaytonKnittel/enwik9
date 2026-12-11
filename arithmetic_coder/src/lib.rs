use crate::{decoder::decode, encoder::encode, prediction_model::PredictionModel, token::Token};

mod decoder;
pub mod distribution;
mod encoder;
pub mod fixed32;
pub mod prediction_model;
pub mod token;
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
