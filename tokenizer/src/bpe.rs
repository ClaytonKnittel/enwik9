use std::{collections::HashMap, iter::FusedIterator};

use crate::{
  Tokenizer,
  chunker::{ChunkToken, Chunker},
};

const VOCAB_SIZE: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct BytePairToken {
  encoding: u16,
}

impl BytePairToken {
  fn nil() -> Self {
    Self { encoding: 0 }
  }

  fn from_byte(byte: u8) -> Self {
    Self {
      encoding: byte as u16,
    }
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

  fn tokenize(stream: impl IntoIterator<Item = u8>) -> impl Iterator<Item = BytePairToken> {
    let str = Chunker::tokenize(stream);
    todo!();
    std::iter::empty()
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
            return true;
          }
        }
      }
    }

    self.window_state = WindowState::Feeding;
    self.coalesce_until_end_of_chunk();
    true
  }

  fn coalesce_until_end_of_chunk(&mut self) {
    debug_assert!(matches!(self.window_state, WindowState::Feeding));

    let smallest_pair = self
      .byte_pairs()
      .enumerate()
      .flat_map(|(i, pair)| self.encoder.token_map.get(&pair).map(|merged| (i, merged)))
      .min_by_key(|&(_, token)| token);
  }
}

impl<'a, I> Iterator for BytePairEncoderIterator<'a, I>
where
  I: FusedIterator<Item = ChunkToken>,
{
  type Item = BytePairToken;

  fn next(&mut self) -> Option<Self::Item> {
    match self.window_state {
      WindowState::Feeding => {}
      WindowState::Finished { size: 0 } => {
        self.stream.next()?;
      }
      WindowState::Finished { size } => {}
    }
  }
}
