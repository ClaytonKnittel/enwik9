use arithmetic_coder::token::Token;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteToken {
  byte: u8,
}

impl ByteToken {
  pub const N_VALUES: usize = u8::MAX as usize + 1;

  pub fn from_byte(byte: u8) -> Self {
    Self { byte }
  }

  pub fn to_byte(self) -> u8 {
    self.byte
  }
}

impl Token for ByteToken {
  fn end() -> Self {
    Self { byte: b'\0' }
  }
}
