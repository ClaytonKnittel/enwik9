use std::fmt::Debug;

pub trait Token: Clone + Eq + Debug {
  fn end() -> Self;
}

// impl Token {
//   const END: u8 = 0;

//   pub fn ascii(c: char) -> Token {
//     debug_assert_le!(c as u32, i8::MAX as u32);
//     Token { value: c as u8 }
//   }

//   pub fn from_byte(b: u8) -> Token {
//     debug_assert_ne!(b, Self::END);
//     Self { value: b }
//   }

//   pub const fn end() -> Token {
//     Token { value: Self::END }
//   }

//   pub fn tokenize(s: &str) -> impl Iterator<Item = Token> {
//     s.bytes()
//       .map(Token::from_byte)
//       .chain(std::iter::once(Token::end()))
//   }
// }
