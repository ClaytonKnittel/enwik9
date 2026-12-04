use cknittel_util::debug_assert_le;

const ENTRY_WIDTH: usize = u32::BITS as usize;
const SLOP_ENTRIES: usize = 2;

pub struct BitStreamWriter {
  buffer: Vec<u32>,
  pos: usize,
}

impl BitStreamWriter {
  pub fn new() -> Self {
    Self {
      buffer: vec![0; SLOP_ENTRIES],
      pos: 0,
    }
  }

  pub fn put_bit(&mut self, bit: bool) {
    let i = self.pos / ENTRY_WIDTH;
    let s = self.pos % ENTRY_WIDTH;
    self.buffer[i] |= (bit as u32) << s;

    self.pos += 1;

    if s == 0 {
      self.buffer.push(0);
    }
  }

  pub fn put_byte(&mut self, byte: u8) {
    for i in 0..u8::BITS {
      self.put_bit(((byte >> i) & 0x1) != 0);
    }
  }

  pub fn put_u32(&mut self, val: u32) {
    for i in 0..u32::BITS {
      self.put_bit(((val >> i) & 0x1) != 0);
    }
  }

  pub fn build(self) -> BitStream {
    BitStream {
      buffer: self.buffer,
      len: self.pos,
    }
  }
}

struct BitStream {
  buffer: Vec<u32>,
  len: usize,
}

impl BitStream {
  fn new(buffer: Vec<u32>, len: usize) -> BitStream {
    debug_assert_eq!(buffer.len(), len.div_ceil(32) + SLOP_ENTRIES);
    Self { buffer, len }
  }

  #[cfg(test)]
  pub fn from_bits(bits: &str) -> Self {
    let mut stream = BitStreamWriter::new();
    for c in bits.chars() {
      match c {
        '0' => stream.put_bit(false),
        '1' => stream.put_bit(true),
        _ => panic!("Expected a string of only 0s and 1s!"),
      }
    }
    stream.build()
  }

  pub fn iter(&self) -> BitStreamIterator<'_> {
    BitStreamIterator::new(self)
  }
}

struct BitStreamIterator<'a> {
  stream: &'a BitStream,
  pos: usize,
  cached_bits: u64,
}

impl<'a> BitStreamIterator<'a> {
  fn new(stream: &'a BitStream) -> Self {
    Self {
      stream,
      pos: 0,
      cached_bits: Self::cached_bits_at_pos(&stream.buffer, 0),
    }
  }

  fn cached_bits_at_pos(buffer: &[u32], pos: usize) -> u64 {
    let i = pos / ENTRY_WIDTH;
    let s = pos % ENTRY_WIDTH;

    let lo = buffer[i] as u64;
    let hi = buffer[i + 1] as u64;

    (lo + (hi << ENTRY_WIDTH)) >> s
  }

  fn consistency_check(&self) {
    debug_assert_eq!(
      self.cached_bits,
      Self::cached_bits_at_pos(&self.stream.buffer, self.pos)
    );
  }

  pub fn next_bit(&mut self) -> Option<bool> {
    if self.pos == self.stream.len {
      return None;
    }

    let result = (self.cached_bits & 0x1) != 0;
    self.cached_bits >>= 1;
    self.pos += 1;

    if self.pos.is_multiple_of(ENTRY_WIDTH) {
      let next_half = self.stream.buffer[self.pos / ENTRY_WIDTH + 1];
      self.cached_bits |= (next_half as u64) << ENTRY_WIDTH;
    }

    self.consistency_check();

    Some(result)
  }

  fn advance(&mut self, bits: usize) {
    debug_assert_le!(bits, ENTRY_WIDTH);

    self.cached_bits >>= bits;
    let next_pos = self.pos + bits;
    if (self.pos ^ next_pos) >= bits {
      let next_half = self.stream.buffer[next_pos / ENTRY_WIDTH + 1];
      self.cached_bits |= (next_half as u64) << (ENTRY_WIDTH - next_pos % ENTRY_WIDTH);
    }

    self.pos = next_pos;
    self.consistency_check();
  }

  pub fn next_byte(&mut self) -> u8 {
    let result = self.cached_bits as u8;
    self.advance(u8::BITS as usize);
    result
  }

  pub fn next_u32(&mut self) -> u32 {
    let result = self.cached_bits as u32;
    self.advance(u32::BITS as usize);
    result
  }
}

impl<'a> Iterator for BitStreamIterator<'a> {
  type Item = bool;

  fn next(&mut self) -> Option<Self::Item> {
    self.next_bit()
  }
}

#[cfg(test)]
mod tests {
  use googletest::prelude::*;
  use rstest::rstest;

  use crate::bit_stream::{BitStream, BitStreamWriter};

  #[derive(Clone, Copy)]
  enum Mode {
    Bit,
    Byte,
    U32,
  }

  const PI: u64 = std::f64::consts::PI.to_bits();

  fn bit_at(i: usize) -> bool {
    ((PI >> (i % 64)) & 0x1) != 0
  }

  fn byte_at(i: usize) -> u8 {
    (PI.rotate_right((i % 64) as u32)) as u8
  }

  fn u32_at(i: usize) -> u32 {
    (PI.rotate_right((i % 64) as u32)) as u32
  }

  fn mode_width(mode: Mode) -> usize {
    match mode {
      Mode::Bit => 1,
      Mode::Byte => 8,
      Mode::U32 => 32,
    }
  }

  enum VisitValue {
    Bit(bool),
    Byte(u8),
    U32(u32),
  }

  fn visit_all(n_bits: usize, offset: usize, mode: Mode) -> impl Iterator<Item = VisitValue> {
    let offset = offset.min(n_bits);
    let width = mode_width(mode);
    let n_writes = (n_bits - offset) / mode_width(mode);
    let end_start = offset + n_writes * mode_width(mode);

    (0..offset)
      .map(|i| VisitValue::Bit(bit_at(i)))
      .chain((offset + width - 1..n_bits).step_by(width).map(move |i| {
        let i = i - (width - 1);
        match mode {
          Mode::Bit => VisitValue::Bit(bit_at(i)),
          Mode::Byte => VisitValue::Byte(byte_at(i)),
          Mode::U32 => VisitValue::U32(u32_at(i)),
        }
      }))
      .chain((end_start..n_bits).map(|i| VisitValue::Bit(bit_at(i))))
  }

  fn fill(n_bits: usize, write_offset: usize, mode: Mode) -> BitStream {
    let mut stream = BitStreamWriter::new();

    let write_offset = write_offset.min(n_bits);
    for value in visit_all(n_bits, write_offset, mode) {
      match value {
        VisitValue::Bit(bit) => stream.put_bit(bit),
        VisitValue::Byte(byte) => stream.put_byte(byte),
        VisitValue::U32(val) => stream.put_u32(val),
      }
    }

    stream.build()
  }

  fn expect_reads_pi(stream: &BitStream, n_bits: usize, read_offset: usize, mode: Mode) {
    let mut it = stream.iter();

    for value in visit_all(n_bits, read_offset, mode) {
      match value {
        VisitValue::Bit(bit) => expect_that!(it.next_bit(), some(eq(bit))),
        VisitValue::Byte(byte) => expect_that!(it.next_byte(), eq(byte)),
        VisitValue::U32(value) => expect_that!(it.next_u32(), eq(value)),
      }
    }

    expect_that!(it.next(), none());
  }

  #[gtest]
  #[rstest]
  fn test_stream(
    #[values(0, 1, 7, 8, 31, 32, 33, 64, 128, 19, 256, 512)] n_bits: usize,
    #[values(0, 1, 7, 8, 31, 32, 33, 63)] write_offset: usize,
    #[values(0, 1, 7, 8, 31, 32, 33, 63)] read_offset: usize,
    #[values(Mode::Bit, Mode::Byte, Mode::U32)] mode: Mode,
  ) {
    let stream = fill(n_bits, write_offset, mode);
    expect_reads_pi(&stream, n_bits, read_offset, mode);
  }
}
