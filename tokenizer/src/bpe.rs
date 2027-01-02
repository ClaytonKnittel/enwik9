use std::{collections::HashMap, iter::FusedIterator};

use crate::{
  Tokenizer,
  chunker::{ChunkToken, Chunker},
};

const VOCAB_SIZE: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BytePairToken {
  encoding: u16,
}

impl BytePairToken {
  const fn nil() -> Self {
    Self { encoding: 0 }
  }

  const fn from_byte(byte: u8) -> Self {
    Self {
      encoding: byte as u16,
    }
  }

  const fn from_encoding(encoding: u16) -> Self {
    debug_assert!(encoding >= 256);
    Self { encoding }
  }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TokenPair {
  encoding: u32,
}

impl TokenPair {
  fn new(t1: BytePairToken, t2: BytePairToken) -> Self {
    Self {
      encoding: t1.encoding as u32 + t2.encoding as u32 * VOCAB_SIZE as u32,
    }
  }
}

pub struct BytePairEncoder {
  token_map: HashMap<TokenPair, BytePairToken>,
}

impl Tokenizer for BytePairEncoder {
  type InputToken = u8;
  type OutputToken = BytePairToken;

  fn tokenize(&self, stream: impl IntoIterator<Item = u8>) -> impl Iterator<Item = BytePairToken> {
    let chunked_stream = Chunker::tokenize(stream);
    BytePairEncoderIterator::new(self, chunked_stream.fuse())
  }
}

const WINDOW_SIZE: usize = 64;

enum WindowState {
  Feeding,
  Finished { size: u32 },
}

struct BytePairEncoderIterator<'a, I> {
  encoder: &'a BytePairEncoder,
  stream: I,
  window: [BytePairToken; WINDOW_SIZE],
  window_offset: u32,
  window_state: WindowState,
}

impl<'a, I> BytePairEncoderIterator<'a, I> {
  fn new(encoder: &'a BytePairEncoder, stream: I) -> Self {
    Self {
      encoder,
      stream,
      window: [BytePairToken::nil(); WINDOW_SIZE],
      window_offset: 0,
      window_state: WindowState::Finished { size: 0 },
    }
  }

  fn window_len(&self) -> usize {
    match self.window_state {
      WindowState::Feeding => WINDOW_SIZE,
      WindowState::Finished { size } => size as usize,
    }
  }

  fn byte_pairs(&self) -> impl Iterator<Item = TokenPair> {
    (0..self.window_len() - 1).map(|i| {
      let offset = self.window_offset as usize + i;
      let l = self.window[offset % WINDOW_SIZE];
      let r = self.window[(offset + 1) % WINDOW_SIZE];
      TokenPair::new(l, r)
    })
  }

  fn get(&self, i: usize) -> BytePairToken {
    debug_assert!(i < self.window_len());
    self.window[(self.window_offset as usize + i) % WINDOW_SIZE]
  }

  fn set(&mut self, i: usize, val: BytePairToken) {
    debug_assert!(i < self.window_len());
    self.window[(self.window_offset as usize + i) % WINDOW_SIZE] = val;
  }
}

impl<'a, I> BytePairEncoderIterator<'a, I>
where
  I: FusedIterator<Item = ChunkToken>,
{
  #[must_use]
  fn hydrate(&mut self) -> bool {
    for i in 0..WINDOW_SIZE {
      match self.stream.next() {
        Some(ChunkToken::Byte(b)) => {
          self.window[i] = BytePairToken::from_byte(b);
        }
        Some(ChunkToken::ChunkBoundary) | None => {
          self.window_state = WindowState::Finished { size: i as u32 };
          if i == 0 {
            return false;
          } else {
            self.coalesce();
            return true;
          }
        }
      }
    }

    self.window_state = WindowState::Feeding;
    self.coalesce();
    true
  }

  fn feed_forward(&mut self) {
    match &mut self.window_state {
      WindowState::Feeding => {
        match self.stream.next() {
          Some(ChunkToken::Byte(byte)) => {
            self.set(WINDOW_SIZE - 1, BytePairToken::from_byte(byte));
          }
          Some(ChunkToken::ChunkBoundary) | None => {
            self.window_state = WindowState::Finished {
              size: WINDOW_SIZE as u32 - 1,
            };
          }
        }
        self.coalesce();
      }
      WindowState::Finished { size } => {
        *size -= 1;
      }
    }
  }

  fn coalesce(&mut self) {
    while let Some((pos, token)) = self
      .byte_pairs()
      .enumerate()
      .flat_map(|(i, pair)| self.encoder.token_map.get(&pair).map(|merged| (i, merged)))
      .min_by_key(|&(_, token)| token)
    {
      self.set(pos, *token);
      for i in pos + 1..self.window_len() - 1 {
        self.set(i, self.get(i + 1));
      }

      self.feed_forward();
    }
  }
}

impl<'a, I> Iterator for BytePairEncoderIterator<'a, I>
where
  I: FusedIterator<Item = ChunkToken>,
{
  type Item = BytePairToken;

  fn next(&mut self) -> Option<Self::Item> {
    match self.window_state {
      WindowState::Finished { size: 0 } => {
        if !self.hydrate() {
          return None;
        }
        self.next()
      }
      WindowState::Feeding | WindowState::Finished { .. } => {
        let res = self.get(0);
        self.window_offset = (self.window_offset + 1) % WINDOW_SIZE as u32;
        self.feed_forward();
        Some(res)
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;
  use itertools::Itertools;

  const T_A: BytePairToken = BytePairToken::from_byte(b'a');
  const T_B: BytePairToken = BytePairToken::from_byte(b'b');
  const T_C: BytePairToken = BytePairToken::from_byte(b'c');

  const T1: BytePairToken = BytePairToken::from_encoding(256);
  const T2: BytePairToken = BytePairToken::from_encoding(257);

  fn build_encoder(
    mappings: impl IntoIterator<Item = ((BytePairToken, BytePairToken), BytePairToken)>,
  ) -> BytePairEncoder {
    BytePairEncoder {
      token_map: mappings
        .into_iter()
        .map(|((t1, t2), mapped)| (TokenPair::new(t1, t2), mapped))
        .collect(),
    }
  }

  #[gtest]
  fn test_encoder() {
    let encoder = build_encoder([((T_A, T_B), T1)]);

    expect_that!(
      encoder.tokenize("ababc".bytes()).collect_vec(),
      elements_are![T1, T1, T_C]
    );
  }

  #[gtest]
  fn test_encoder_nested_left() {
    let encoder = build_encoder([((T_A, T_B), T1), ((T_A, T1), T2)]);

    expect_that!(
      encoder.tokenize("aaabc".bytes()).collect_vec(),
      elements_are![T_A, T2, T_C]
    );
  }

  #[gtest]
  fn test_encoder_nested_right() {
    let encoder = build_encoder([((T_A, T_B), T1), ((T1, T_B), T2)]);

    expect_that!(
      encoder.tokenize("aabbc".bytes()).collect_vec(),
      elements_are![T_A, T2, T_C]
    );
  }

  #[gtest]
  fn test_encoder_priority() {
    let encoder = build_encoder([((T_A, T_B), T2), ((T_B, T_C), T1)]);

    expect_that!(
      encoder.tokenize("abc".bytes()).collect_vec(),
      elements_are![T_A, T1]
    );
  }

  #[gtest]
  fn test_encoder_windowed() {
    let encoder = build_encoder([((T_A, T_B), T1), ((T1, T_C), T2)]);

    let expected = [T2; 65];
    expect_that!(
      encoder.tokenize("abc".repeat(65).bytes()).collect_vec(),
      container_eq(expected)
    );
  }
}
