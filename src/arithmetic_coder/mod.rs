use crate::{
  arithmetic_coder::{decoder::decode, encoder::encode},
  prediction_model::PredictionModel,
  token::Token,
};

mod decoder;
mod encoder;
mod zoomer;

pub trait ArithmeticCoder {
  fn encode(&mut self, input: impl Iterator<Item = Token>) -> impl Iterator<Item = bool>;

  fn decode(&mut self, input: impl Iterator<Item = bool>) -> impl Iterator<Item = Token>;
}

impl<T: PredictionModel> ArithmeticCoder for T {
  fn encode(&mut self, input: impl Iterator<Item = Token>) -> impl Iterator<Item = bool> {
    encode(input, self)
  }

  fn decode(&mut self, input: impl Iterator<Item = bool>) -> impl Iterator<Item = Token> {
    decode(input)
  }
}
