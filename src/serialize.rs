use std::io::{BufRead, BufWriter, Read, Write};

use peekread::{BufPeekReader, PeekRead};

pub fn expect_str<R: Read>(reader: &mut BufPeekReader<R>, expected: &str) {
  let mut buf = vec![0; expected.len()];
  reader.read_exact(buf.as_mut_slice()).unwrap();
}

#[must_use]
pub fn has_str_then<R: Read>(reader: &mut BufPeekReader<R>, expected: &str) -> bool {
  let mut buf = vec![0; expected.len()];
  reader.peek().read_exact(buf.as_mut_slice()).unwrap();
  if buf.as_slice() == expected.as_bytes() {
    reader.read_exact(&mut buf).unwrap();
    true
  } else {
    false
  }
}

pub fn read_until<R: Read>(reader: &mut BufPeekReader<R>, until: u8) -> String {
  let bytes = {
    let mut peek = reader.peek();
    let mut bytes = peek.skip_until(until).unwrap();
    if !peek.fill_buf().unwrap().is_empty() {
      bytes -= 1;
    }
    bytes
  };

  let mut text = vec![0; bytes];
  reader.read_exact(&mut text).unwrap();
  String::from_utf8(text).unwrap()
}

pub fn read_until_maybe_end<R: Read>(
  reader: &mut BufPeekReader<R>,
  until: u8,
) -> ParseResult<String> {
  let mut at_end = false;
  let bytes = {
    let mut peek = reader.peek();
    let mut bytes = peek.skip_until(until).unwrap();
    if !peek.fill_buf().unwrap().is_empty() {
      bytes -= 1;
    } else {
      at_end = true;
    }
    bytes
  };

  let mut text = vec![0; bytes];
  reader.read_exact(&mut text).unwrap();
  let s = String::from_utf8(text).unwrap();
  if at_end {
    ParseResult::Last(s)
  } else {
    ParseResult::Some(s)
  }
}

pub enum ParseResult<T> {
  Some(T),
  Last(T),
}

impl<T> ParseResult<T> {
  pub fn unwrap(self) -> T {
    match self {
      Self::Some(t) => t,
      Self::Last(_) => unreachable!(),
    }
  }
}

pub trait Parse: Sized {
  /// An infallible parser, which returns `None` if the input source has been
  /// exhausted.
  #[must_use]
  fn parse<R: Read>(reader: &mut BufPeekReader<R>) -> ParseResult<Self>;
}

pub trait Serialize {
  /// An infallible serializer which writes to an output source `writer`.
  fn serialize<W: Write>(&self, writer: &mut BufWriter<W>);
}
