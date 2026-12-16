use std::ops::Add;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalCoord {
  pub r: usize,
  pub c: usize,
}

#[derive(Clone, Copy)]
pub struct MemoryIndex(pub usize);

impl Add<usize> for MemoryIndex {
  type Output = Self;

  fn add(self, rhs: usize) -> Self {
    Self(self.0 + rhs)
  }
}
