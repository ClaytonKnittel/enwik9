mod bpe;
mod chunker;

pub trait Tokenizer {
  type InputToken;
  type OutputToken;

  fn tokenize(
    stream: impl Iterator<Item = Self::InputToken>,
  ) -> impl Iterator<Item = Self::OutputToken>;
}
