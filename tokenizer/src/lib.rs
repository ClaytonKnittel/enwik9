pub mod bpe;
pub mod chunker;

pub trait Tokenizer {
  type InputToken;
  type OutputToken;

  fn tokenize(
    stream: impl IntoIterator<Item = Self::InputToken>,
  ) -> impl Iterator<Item = Self::OutputToken>;
}
