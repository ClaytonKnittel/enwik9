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
      0b1100_0000..=0b1101_1111 => Self { remaining_bytes: 1 },
      0b1110_0000..=0b1110_1111 => Self { remaining_bytes: 2 },
      0b1111_0000..=0b1111_0111 => Self { remaining_bytes: 3 },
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

  /// The first symbol is a non-word/digit/whitespace character.
  LeadingSymbol(UnicodeState),
  /// Can be proceeded by letters (case 2), a symbol (case 4), or more
  /// whitespace (cases 6/7/8).
  LeadingSpace,
  /// Can be proceeded by letters (case 2), or more whitespace (cases 6/7/8).
  LeadingTab,

  /// '\n' or '\r', can be cases 4/6/7/8.
  Newlines,

  /// Case 5, greedily consumes all spaces.
  LineStartSpaces,
}

/// regex:
///   '(?i:[sdmt]|ll|ve|re) # case 1: English contractions
///  |[^\r\n\w]?+[a-zA-Z]+  # case 2: single space/tab/punctuation + letters
///  |\d{1,3}               # case 3: 1-3 digits, no leading space
///  | ?[^\s\w]++[\r\n]*    # case 4: optional space, 1+ symbols (non space/letter/number), line breaks
///  |^[ ]?+                # case 5: one or more leading spaces at the beginning of a line
///  |\s*[\r\n]             # case 6: any whitespace ending in \r or \n
///  |\s+(?!\S)             # case 7: any whitespace preceding a non-space
///  |\s+                   # case 8: any whitespace
pub struct Chunker {}
impl Chunker {
  pub fn tokenize(stream: impl IntoIterator<Item = u8>) -> impl Iterator<Item = ChunkToken> {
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

  fn cache_next_with_state(&mut self, next: u8, state: State) -> Option<ChunkToken> {
    self.lookahead = Some(next);
    self.state = state;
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
          b'd' | b'm' | b's' | b't' | b'D' | b'M' | b'S' | b'T' => {
            State::Contraction(ContractionState::End)
          }
          b'l' | b'L' => State::Contraction(ContractionState::ExpectL),
          b'r' | b'v' | b'R' | b'V' => State::Contraction(ContractionState::ExpectE),
          b'a'..=b'z' | b'A'..=b'Z' => State::Letters,
          b'0'..=b'9' | b' ' | b'\t' => return self.cache_next(next),
          b'\n' | b'\r' => State::Newlines,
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
        } else if next.is_ascii_alphabetic() {
          self.state = State::Letters;
        } else {
          return self.cache_next(next);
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
        } else if matches!(next, b'\n' | b'\r') {
          self.state = State::Newlines;
          Some(ChunkToken::Byte(next))
        } else if is_ascii_whitespace(next) || next.is_ascii_alphanumeric() {
          self.cache_next(next)
        } else {
          self.state = State::Symbols(UnicodeState::from_byte(next));
          Some(ChunkToken::Byte(next))
        }
      }
      State::LeadingSymbol(UnicodeState { remaining_bytes: 0 }) => {
        let next = self.read_next()?;
        if next.is_ascii_alphabetic() {
          self.state = State::Letters;
          Some(ChunkToken::Byte(next))
        } else if matches!(next, b'\n' | b'\r') {
          self.state = State::Newlines;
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
        } else if next == b' ' {
          self.cache_next_with_state(next, State::LineStartSpaces)
        } else {
          self.cache_next(next)
        }
      }
      State::LineStartSpaces => {
        let next = self.read_next()?;
        if next == b' ' {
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
    if input.is_empty() {
      return vec![];
    }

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
  fn test_chunk_word_bounadry() {
    expect_that!(chunk("test string"), elements_are!["test", " string"]);
  }

  #[gtest]
  fn test_chunk_many_spaces() {
    expect_that!(
      chunk("test   string"),
      elements_are!["test", " ", " ", " string"]
    );
  }

  #[gtest]
  fn test_chunk_newlines() {
    expect_that!(
      chunk("test\n\nstring"),
      elements_are!["test", "\n\n", "string"]
    );
  }

  #[gtest]
  fn test_indentation() {
    expect_that!(
      chunk("diagram\n  string"),
      elements_are!["diagram", "\n", "  ", "string"]
    );
  }

  #[gtest]
  fn test_empty_and_single_chars() {
    expect_that!(chunk(""), is_empty());
    expect_that!(chunk("a"), elements_are!["a"]);
    expect_that!(chunk("1"), elements_are!["1"]);
    expect_that!(chunk(" "), elements_are![" "]);
    expect_that!(chunk("\t"), elements_are!["\t"]);
    expect_that!(chunk("\n"), elements_are!["\n"]);
    expect_that!(chunk("'"), elements_are!["'"]);
    expect_that!(chunk("!"), elements_are!["!"]);
  }

  #[gtest]
  fn test_contractions_short() {
    expect_that!(chunk("it's"), elements_are!["it", "'s"]);
    expect_that!(chunk("I'm"), elements_are!["I", "'m"]);
    expect_that!(chunk("he'd"), elements_are!["he", "'d"]);
    expect_that!(chunk("don't"), elements_are!["don", "'t"]);
    // Stops after 1 letter even if followed by more letters
    expect_that!(chunk("it'sabc"), elements_are!["it", "'s", "abc"]);
    // Uppercase contractions (currently treated as Letters because match is lowercase-only)
    expect_that!(chunk("IT'S"), elements_are!["IT", "'S"]);
  }

  #[gtest]
  fn test_contractions_long() {
    expect_that!(chunk("you'll"), elements_are!["you", "'ll"]);
    expect_that!(chunk("we've"), elements_are!["we", "'ve"]);
    expect_that!(chunk("they're"), elements_are!["they", "'re"]);
    // Stops after exact match even if followed by more letters
    expect_that!(chunk("you'llx"), elements_are!["you", "'ll", "x"]);
  }

  #[gtest]
  fn test_contractions_partial_and_fallback() {
    // 'l, 'v, 'r not followed by expected second char fall back to Letters
    expect_that!(chunk("'la"), elements_are!["'la"]);
    expect_that!(chunk("'va"), elements_are!["'va"]);
    expect_that!(chunk("'ra"), elements_are!["'ra"]);
    // Non-contraction letter after apostrophe -> Letters
    expect_that!(chunk("'a"), elements_are!["'a"]);
    expect_that!(chunk("'abc"), elements_are!["'abc"]);
    // Apostrophe followed by digit -> splits before digit
    expect_that!(chunk("'123"), elements_are!["'", "123"]);
    // Apostrophe followed by symbol -> Symbols
    expect_that!(chunk("'!"), elements_are!["'!"]);
    expect_that!(chunk("''"), elements_are!["''"]);
    expect_that!(chunk("'!\n"), elements_are!["'!\n"]);
  }

  #[gtest]
  fn test_apostrophe_followed_by_whitespace() {
    // Note: Apostrophe's `_` arm transitions to Symbols, so whitespace gets folded in
    expect_that!(chunk("' a"), elements_are!["'", " a"]);
    expect_that!(chunk("'\n"), elements_are!["'\n"]);
    expect_that!(chunk("'\t"), elements_are!["'", "\t"]);
  }

  #[gtest]
  fn test_digits() {
    expect_that!(chunk("1"), elements_are!["1"]);
    expect_that!(chunk("12"), elements_are!["12"]);
    expect_that!(chunk("123"), elements_are!["123"]);
    expect_that!(chunk("1234"), elements_are!["123", "4"]);
    expect_that!(chunk("1234567"), elements_are!["123", "456", "7"]);
    // Leading space does not attach to digits
    expect_that!(chunk(" 123"), elements_are![" ", "123"]);
    // Digits followed by letters or symbols split
    expect_that!(chunk("12abc"), elements_are!["12", "abc"]);
    expect_that!(chunk("12!"), elements_are!["12", "!"]);
  }

  #[gtest]
  fn test_leading_symbol() {
    // LeadingSymbol + letters -> merges into Letters
    expect_that!(chunk("!foo"), elements_are!["!foo"]);
    expect_that!(chunk("_bar"), elements_are!["_bar"]);
    // LeadingSymbol + digits -> splits
    expect_that!(chunk("!123"), elements_are!["!", "123"]);
    // LeadingSymbol + whitespace -> splits
    expect_that!(chunk("! "), elements_are!["!", " "]);
    expect_that!(chunk("!\n"), elements_are!["!\n"]);
    // LeadingSymbol + symbol -> Symbols
    expect_that!(chunk("!!"), elements_are!["!!"]);
    expect_that!(chunk("!!foo"), elements_are!["!!", "foo"]);
  }

  #[gtest]
  fn test_leading_space() {
    // Space + letters -> merges
    expect_that!(chunk(" foo"), elements_are![" foo"]);
    // Space + symbol -> Symbols
    expect_that!(chunk(" !!"), elements_are![" !!"]);
    expect_that!(chunk(" !foo"), elements_are![" !", "foo"]);
    expect_that!(chunk(" !\nfoo"), elements_are![" !\n", "foo"]);
    // Space + digit / space / tab / newline -> splits
    expect_that!(chunk(" 123"), elements_are![" ", "123"]);
    expect_that!(chunk("  foo"), elements_are![" ", " foo"]);
    expect_that!(chunk(" \t"), elements_are![" ", "\t"]);
    expect_that!(chunk(" \n"), elements_are![" ", "\n"]);
  }

  #[gtest]
  fn test_leading_tab() {
    // Tab + symbol -> Symbols
    expect_that!(chunk("\t!"), elements_are!["\t!"]);
    expect_that!(chunk("\t!!foo"), elements_are!["\t!!", "foo"]);
    // Tab + letter / digit / whitespace -> splits
    expect_that!(chunk("\tfoo"), elements_are!["\t", "foo"]);
    expect_that!(chunk("\t123"), elements_are!["\t", "123"]);
    expect_that!(chunk("\t "), elements_are!["\t", " "]);
    expect_that!(chunk("\t\n"), elements_are!["\t", "\n"]);
  }

  #[gtest]
  fn test_symbols_and_newlines() {
    expect_that!(chunk("..."), elements_are!["..."]);
    expect_that!(chunk("...\n"), elements_are!["...\n"]);
    expect_that!(chunk("...\r\n"), elements_are!["...\r\n"]);
    expect_that!(chunk("...\n  foo"), elements_are!["...\n", "  ", "foo"]);
    expect_that!(chunk("... foo"), elements_are!["...", " foo"]);
    expect_that!(chunk("...123"), elements_are!["...", "123"]);
  }

  #[gtest]
  fn test_newlines_and_indentation() {
    expect_that!(chunk("\r\n"), elements_are!["\r\n"]);
    expect_that!(chunk("\r\n\r\n"), elements_are!["\r\n\r\n"]);
    // LeadingSpaces greedily consumes spaces after a newline, then resets
    expect_that!(chunk("a\n   b"), elements_are!["a", "\n", "   ", "b"]);
    expect_that!(chunk("a\n   \n"), elements_are!["a", "\n", "   ", "\n"]);
    expect_that!(chunk("a\n   \t"), elements_are!["a", "\n", "   ", "\t"]);
    // Non-space after newline does not enter LeadingSpaces
    expect_that!(chunk("a\n\tb"), elements_are!["a", "\n", "\t", "b"]);
    expect_that!(chunk("a\n123"), elements_are!["a", "\n", "123"]);
  }

  #[gtest]
  fn test_unicode_multibyte() {
    // 2-byte UTF-8: 'é' (0xC3 0xA9)
    expect_that!(chunk("é"), elements_are!["é"]);
    expect_that!(chunk("éa"), elements_are!["éa"]);
    // 3-byte UTF-8: '中' (0xE4 0xB8 0xAD)
    expect_that!(chunk("中"), elements_are!["中"]);
    expect_that!(chunk("中a"), elements_are!["中a"]);
    // 4-byte UTF-8: '😀' (0xF0 0x9F 0x98 0x80)
    expect_that!(chunk("😀"), elements_are!["😀"]);
    // Symbol followed by multi-byte UTF-8
    expect_that!(chunk("!é"), elements_are!["!é"]);
    expect_that!(chunk(" é"), elements_are![" é"]);
  }

  #[gtest]
  fn test_eof_mid_contraction() {
    // Stream ends before ContractionState finishes
    expect_that!(chunk("'l"), elements_are!["'l"]);
    expect_that!(chunk("'v"), elements_are!["'v"]);
    expect_that!(chunk("'r"), elements_are!["'r"]);
    expect_that!(chunk("'s"), elements_are!["'s"]);
    // Mixed-case contractions (now that case-insensitivity is fixed)
    expect_that!(chunk("IT'S"), elements_are!["IT", "'S"]);
    expect_that!(chunk("We'LL"), elements_are!["We", "'LL"]);
    expect_that!(chunk("I'Ve"), elements_are!["I", "'Ve"]);
    expect_that!(chunk("they'Re"), elements_are!["they", "'Re"]);
  }

  #[gtest]
  fn test_contraction_followed_by_non_letters() {
    // Ensures `cache_next` in ContractionState::End doesn't drop or misroute the next byte
    expect_that!(chunk("it's!"), elements_are!["it", "'s", "!"]);
    expect_that!(chunk("it's12"), elements_are!["it", "'s", "12"]);
    expect_that!(
      chunk("it's\n  a"),
      elements_are!["it", "'s", "\n", "  ", "a"]
    );
    expect_that!(chunk("it's's"), elements_are!["it", "'s", "'s"]);
    expect_that!(
      chunk("[[Nasta'līq]]"),
      elements_are!["[[", "Nasta", "'l", "īq", "]]"]
    )
  }

  #[gtest]
  fn test_symbols_followed_by_leading_spaces() {
    // Symbols -> Newlines -> LeadingSpaces (exercises cache_next_with_state)
    expect_that!(chunk("!\n   x"), elements_are!["!\n", "   ", "x"]);
    expect_that!(chunk("!\r\n  12"), elements_are!["!\r\n", "  ", "12"]);
    // Single space after newline enters LeadingSpaces, then immediately splits on non-space
    expect_that!(chunk("a\n b"), elements_are!["a", "\n", " ", "b"]);
    expect_that!(chunk("a\n !"), elements_are!["a", "\n", " ", "!"]);
  }

  #[gtest]
  fn test_leading_symbol_transitions() {
    // LeadingSymbol followed by apostrophe goes to Symbols (not Contraction)
    expect_that!(chunk("!'s"), elements_are!["!'", "s"]);
    // LeadingSymbol followed by another multi-byte UTF-8 char
    expect_that!(chunk("é中"), elements_are!["é中"]);
    expect_that!(chunk("é😀"), elements_are!["é😀"]);
    // LeadingSymbol followed by CR/LF
    expect_that!(chunk("!\r\n"), elements_are!["!\r\n"]);
    expect_that!(chunk("!\r"), elements_are!["!\r"]);
  }

  #[gtest]
  fn test_digit_boundaries() {
    // Exactly 3 digits at EOF and followed by every start category
    expect_that!(chunk("123's"), elements_are!["123", "'s"]);
    expect_that!(chunk("123 "), elements_are!["123", " "]);
    expect_that!(chunk("123\t"), elements_are!["123", "\t"]);
    expect_that!(chunk("123\n  45"), elements_are!["123", "\n", "  ", "45"]);
    // 4+ digits with a space after the 3rd
    expect_that!(chunk("123 456"), elements_are!["123", " ", "456"]);
    expect_that!(
      chunk("1234 5678"),
      elements_are!["123", "4", " ", "567", "8"]
    );
  }

  #[gtest]
  fn test_mixed_whitespace_runs() {
    expect_that!(chunk("  \t  "), elements_are![" ", " ", "\t", " ", " "]);
    expect_that!(chunk("\t\t"), elements_are!["\t", "\t"]);
    expect_that!(chunk("\r\r\n\n"), elements_are!["\r\r\n\n"]);
    // Space before tab splits; tab before space splits
    expect_that!(chunk(" \t "), elements_are![" ", "\t", " "]);
    // Leading space at very start of stream (note: starts in LeadingSpace, not LeadingSpaces)
    expect_that!(chunk("  abc"), elements_are![" ", " abc"]);
    expect_that!(chunk("   "), elements_are![" ", " ", " "]);
  }

  #[gtest]
  fn test_realistic_mixed_text() {
    expect_that!(
      chunk("Hello, world!\n  let's count: 12345."),
      elements_are![
        "Hello", ",", " world", "!\n", "  ", "let", "'s", " count", ":", " ", "123", "45", "."
      ]
    );
  }
}
