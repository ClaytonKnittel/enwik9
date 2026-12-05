pub trait IterBits {
  fn iter_bits(self) -> impl Iterator<Item = bool>;
}

impl IterBits for u8 {
  fn iter_bits(self) -> impl Iterator<Item = bool> {
    (0..8).map(move |i| ((self >> i) & 0x1) != 0)
  }
}
