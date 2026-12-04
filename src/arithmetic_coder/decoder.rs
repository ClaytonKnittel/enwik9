use crate::prediction_model::PredictionModel;

pub fn decode<M: PredictionModel>(
  input: impl Iterator<Item = bool>,
  model: &mut M,
) -> impl Iterator<Item = M::Token> {
  std::iter::empty()
}
