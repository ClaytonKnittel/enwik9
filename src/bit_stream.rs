use std::io::Write;

pub struct BitStreamWriter<W: Write> {
  out: W,
  cached_bits: u64,
  pos: usize,
}

impl<W: Write> BitStreamWriter<W> {
  const CACHED_BITS_WIDTH: usize = u64::BITS as usize;

  pub fn new(out: W) -> Self {
    Self {
      out,
      cached_bits: 0,
      pos: 0,
    }
  }

  pub fn put_bit(&mut self, bit: bool) {
    let s = self.pos % Self::CACHED_BITS_WIDTH;
    self.cached_bits |= (bit as u64) << s;

    self.pos += 1;

    if self.pos.is_multiple_of(Self::CACHED_BITS_WIDTH) {
      self.flush();
    }
  }

  fn flush(&mut self) {
    self.out.write_all(&self.cached_bits.to_le_bytes()).unwrap();
    self.cached_bits = 0;
  }
}

impl<W: Write> Drop for BitStreamWriter<W> {
  fn drop(&mut self) {
    self.flush();
  }
}
