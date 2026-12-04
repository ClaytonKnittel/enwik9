use crate::token::Token;

pub fn decode(input: impl Iterator<Item = bool>) -> impl Iterator<Item = Token> {
  std::iter::empty()
}
