use crate::tokenizer::Tokenizer;

fn is_ascii_whitespace(byte: u8) -> bool {
  matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

pub enum ChunkToken {
  Byte(u8),
  ChunkBoundary,
}

/// The first letter following `'` matched a long contraction ('ll, 've, or
/// 're).
#[derive(Clone, Copy)]
enum ContractionState {
  ExpectL,
  ExpectE,
  End,
}

#[derive(Clone, Copy)]
struct UnicodeState {
  /// Since the length of a unicode symbol is known from the first byte, we
  /// can simply skip over the remaining bytes of the symbol
  remaining_bytes: u32,
}

impl UnicodeState {
  fn from_byte(byte: u8) -> Self {
    debug_assert!(!byte.is_ascii_alphanumeric());
    debug_assert!(!is_ascii_whitespace(byte));
    match byte {
      0b1000_0000..=0b1011_1111 => Self { remaining_bytes: 1 },
      0b1100_0000..=0b1101_1111 => Self { remaining_bytes: 2 },
      0b1110_0000..=0b1110_1111 => Self { remaining_bytes: 3 },
      _ => Self { remaining_bytes: 0 },
    }
  }
}

#[derive(Clone, Copy)]
enum State {
  Start,
  /// We've just seen an apostrophe, waiting to see whether this is a
  /// contraction, a non-space/letter/number followed by line breaks, or
  /// punctuation.
  Apostrophe,
  /// Case 1: (?i:[sdmt]|ll|ve|re)
  Contraction(ContractionState),

  /// Case 2: [a-zA-Z]+
  Letters,

  /// Case 3: \d{1,3}
  Digit {
    /// The count of other digits that can be merged into this one
    remaining: u32,
  },

  /// Case 4: [^\s\w]++
  Symbols(UnicodeState),
  /// Case 4: [\r\n]*
  LineBreaks,

  /// The first symbol is a non-word/digit/whitespace character.
  LeadingSymbol(UnicodeState),
  /// Can be proceeded by letters (case 2), a symbol (case 4), or more
  /// whitespace (cases 5/6/7).
  LeadingSpace,
  /// Can be proceeded by letters (case 2), or more whitespace (cases 5/6/7).
  LeadingTab,

  /// '\n' or '\r', can be cases 5/6/7.
  Newlines,
}

/// regex:
///   '(?i:[sdmt]|ll|ve|re) # case 1: English contractions
///  |[^\r\n\w]?+[a-zA-Z]+  # case 2: single space/tab/punctuation + letters
///  |\d{1,3}               # case 3: 1-3 digits, no leading space
///  | ?[^\s\w]++[\r\n]*    # case 4: optional space, 1+ symbols (non space/letter/number), line breaks
///  |\s*[\r\n]             # case 5: any whitespace ending in \r or \n
///  |\s+(?!\S)             # case 6: any whitespace preceding a non-space
///  |\s+                   # case 7: any whitespace
pub struct Chunker {}
impl Tokenizer for Chunker {
  type InputToken = u8;
  type OutputToken = ChunkToken;

  fn tokenize(stream: impl IntoIterator<Item = u8>) -> impl Iterator<Item = ChunkToken> {
    ChunkIter::new(stream.into_iter())
  }
}

struct ChunkIter<I> {
  stream: I,
  state: State,
  lookahead: Option<u8>,
}

impl<I> ChunkIter<I> {
  const MAX_DIGIT_CHUNK: u32 = 3;

  fn new(stream: I) -> Self {
    Self {
      stream,
      state: State::Start,
      lookahead: None,
    }
  }
}

impl<I> ChunkIter<I>
where
  I: Iterator<Item = u8>,
{
  fn read_next(&mut self) -> Option<u8> {
    self.lookahead.take().or_else(|| self.stream.next())
  }

  fn cache_next(&mut self, next: u8) -> Option<ChunkToken> {
    self.lookahead = Some(next);
    self.state = State::Start;
    Some(ChunkToken::ChunkBoundary)
  }
}

impl<I> Iterator for ChunkIter<I>
where
  I: Iterator<Item = u8>,
{
  type Item = ChunkToken;

  fn next(&mut self) -> Option<ChunkToken> {
    match self.state {
      State::Start => {
        let next = self.read_next()?;
        self.state = match next {
          b'a'..=b'z' | b'A'..=b'Z' => State::Letters,
          b'0'..=b'9' => State::Digit {
            remaining: Self::MAX_DIGIT_CHUNK - 1,
          },
          b' ' => State::LeadingSpace,
          b'\t' => State::LeadingTab,
          b'\n' | b'\r' => State::Newlines,
          b'\'' => State::Apostrophe,
          _ => State::LeadingSymbol(UnicodeState::from_byte(next)),
        };
        Some(ChunkToken::Byte(next))
      }
      State::Apostrophe => {
        let next = self.read_next()?;
        // (?i:[sdmt]|ll|ve|re)
        self.state = match next {
          b'd' | b'm' | b's' | b't' => State::Contraction(ContractionState::End),
          b'l' => State::Contraction(ContractionState::ExpectL),
          b'r' | b'v' => State::Contraction(ContractionState::ExpectE),
          b'a'..=b'z' | b'A'..=b'Z' => State::Letters,
          b'0'..=b'9' => {
            // case 4, cache the digit
            return self.cache_next(next);
          }
          _ => State::Symbols(UnicodeState::from_byte(next)),
        };
        Some(ChunkToken::Byte(next))
      }
      State::Contraction(contraction_state) => {
        let next = self.read_next()?;
        let expected = match contraction_state {
          ContractionState::End => return self.cache_next(next),
          ContractionState::ExpectE => b'e',
          ContractionState::ExpectL => b'l',
        };
        if next == expected {
          self.state = State::Contraction(ContractionState::End);
        } else {
          self.state = State::Letters;
        }
        Some(ChunkToken::Byte(next))
      }
      State::Letters => {
        let next = self.read_next()?;
        if next.is_ascii_alphabetic() {
          Some(ChunkToken::Byte(next))
        } else {
          self.cache_next(next)
        }
      }
      State::Digit { remaining } => {
        let next = self.read_next()?;
        if remaining == 0 || !next.is_ascii_digit() {
          self.cache_next(next)
        } else {
          self.state = State::Digit {
            remaining: remaining - 1,
          };
          Some(ChunkToken::Byte(next))
        }
      }
      State::Symbols(unicode_state) => {
        let next = self.read_next()?;
        let rem_bytes = unicode_state.remaining_bytes;
        if rem_bytes != 0 {
          self.state = State::Symbols(UnicodeState {
            remaining_bytes: rem_bytes - 1,
          });
          Some(ChunkToken::Byte(next))
        } else if is_ascii_whitespace(next) || next.is_ascii_alphanumeric() {
          self.cache_next(next)
        } else {
          self.state = State::Symbols(UnicodeState::from_byte(next));
          Some(ChunkToken::Byte(next))
        }
      }
      State::LineBreaks => {
        let next = self.read_next()?;
        if matches!(next, b'\n' | b'\r') {
          Some(ChunkToken::Byte(next))
        } else {
          self.cache_next(next)
        }
      }
      State::LeadingSymbol(UnicodeState { remaining_bytes: 0 }) => {
        let next = self.read_next()?;
        if next.is_ascii_alphabetic() {
          self.state = State::Letters;
          Some(ChunkToken::Byte(next))
        } else if is_ascii_whitespace(next) || next.is_ascii_digit() {
          self.cache_next(next)
        } else {
          self.state = State::Symbols(UnicodeState::from_byte(next));
          Some(ChunkToken::Byte(next))
        }
      }
      State::LeadingSymbol(UnicodeState { remaining_bytes }) => {
        self.state = State::LeadingSymbol(UnicodeState {
          remaining_bytes: remaining_bytes - 1,
        });
        Some(ChunkToken::Byte(self.read_next().unwrap()))
      }
      State::LeadingSpace => {
        let next = self.read_next()?;
        if next.is_ascii_alphabetic() {
          self.state = State::Letters;
          Some(ChunkToken::Byte(next))
        } else if is_ascii_whitespace(next) || next.is_ascii_digit() {
          self.cache_next(next)
        } else {
          self.state = State::Symbols(UnicodeState::from_byte(next));
          Some(ChunkToken::Byte(next))
        }
      }
      State::LeadingTab => {
        let next = self.read_next()?;
        if is_ascii_whitespace(next) || next.is_ascii_alphanumeric() {
          self.cache_next(next)
        } else {
          self.state = State::Symbols(UnicodeState::from_byte(next));
          Some(ChunkToken::Byte(next))
        }
      }
      State::Newlines => {
        let next = self.read_next()?;
        if matches!(next, b'\n' | b'\r') {
          Some(ChunkToken::Byte(next))
        } else {
          self.cache_next(next)
        }
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;

  fn chunk(input: &str) -> Vec<String> {
    let mut out = vec![];
    let mut last = vec![];
    for token in Chunker::tokenize(input.bytes()) {
      match token {
        ChunkToken::Byte(b) => last.push(b),
        ChunkToken::ChunkBoundary => {
          out.push(String::from_utf8(last.clone()).unwrap());
          last.clear();
        }
      }
    }

    assert!(!last.is_empty());
    out.push(String::from_utf8(last).unwrap());
    out
  }

  #[gtest]
  fn test_chunk_simple() {
    expect_that!(chunk("test string"), elements_are!["test", " string"]);
  }
}
