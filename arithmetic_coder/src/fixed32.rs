use std::{
  fmt::Debug,
  ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign},
};

use cknittel_util::debug_assert_le;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fixed32 {
  encoding: u32,
}

impl Fixed32 {
  pub const PRECISION: u32 = 31;

  const ONE: u32 = 1u32 << Self::PRECISION;

  pub const fn zero() -> Self {
    Self { encoding: 0 }
  }

  pub const fn one() -> Self {
    Self {
      encoding: Self::ONE,
    }
  }

  pub const fn half() -> Self {
    Self {
      encoding: Self::ONE / 2,
    }
  }

  pub const fn quarter() -> Self {
    Self {
      encoding: Self::ONE / 4,
    }
  }

  pub const fn frac(num: u64, denom: u64) -> Self {
    debug_assert!(num <= denom);
    let n = num * Self::ONE as u64;
    Self {
      encoding: (n / denom) as u32,
    }
  }

  pub const fn epsilon() -> Self {
    Self { encoding: 1 }
  }

  pub fn from_encoding(encoding: u32) -> Self {
    debug_assert_le!(encoding, Self::ONE);
    Self { encoding }
  }

  pub const fn add(self, rhs: Self) -> Self {
    let encoding = self.encoding + rhs.encoding;
    debug_assert!(encoding <= Self::ONE);
    Self { encoding }
  }

  pub const fn sub(self, rhs: Self) -> Self {
    Self {
      encoding: self.encoding - rhs.encoding,
    }
  }

  pub const fn mul(self, rhs: Self) -> Self {
    let encoding = (self.encoding as u64 * rhs.encoding as u64) >> Self::PRECISION;
    debug_assert!(encoding <= Self::ONE as u64);
    Self {
      encoding: encoding as u32,
    }
  }

  pub const fn mul_u32(self, rhs: u32) -> Self {
    let encoding = self.encoding * rhs;
    debug_assert!(encoding <= Self::ONE);
    Self { encoding }
  }

  pub const fn div(self, rhs: Self) -> Self {
    debug_assert!(rhs.encoding != 0);
    debug_assert!(self.encoding <= rhs.encoding);
    Self {
      encoding: self.encoding / rhs.encoding,
    }
  }

  pub const fn div_u32(self, rhs: u32) -> Self {
    debug_assert!(rhs != 0);
    Self {
      encoding: self.encoding / rhs,
    }
  }
}

impl Add for Fixed32 {
  type Output = Self;

  fn add(self, rhs: Self) -> Self::Output {
    self.add(rhs)
  }
}

impl AddAssign for Fixed32 {
  fn add_assign(&mut self, rhs: Self) {
    *self = *self + rhs;
  }
}

impl Sub for Fixed32 {
  type Output = Self;

  fn sub(self, rhs: Self) -> Self::Output {
    self.sub(rhs)
  }
}

impl SubAssign for Fixed32 {
  fn sub_assign(&mut self, rhs: Self) {
    *self = *self - rhs;
  }
}

impl Mul for Fixed32 {
  type Output = Self;

  fn mul(self, rhs: Self) -> Self::Output {
    self.mul(rhs)
  }
}

impl MulAssign for Fixed32 {
  fn mul_assign(&mut self, rhs: Self) {
    *self = *self * rhs;
  }
}

impl Mul<u32> for Fixed32 {
  type Output = Self;

  fn mul(self, rhs: u32) -> Self::Output {
    self.mul_u32(rhs)
  }
}

impl MulAssign<u32> for Fixed32 {
  fn mul_assign(&mut self, rhs: u32) {
    *self = *self * rhs;
  }
}

impl Mul<Fixed32> for u32 {
  type Output = Fixed32;

  fn mul(self, rhs: Fixed32) -> Self::Output {
    rhs * self
  }
}

impl Div for Fixed32 {
  type Output = Self;

  fn div(self, rhs: Self) -> Self::Output {
    self.div(rhs)
  }
}

impl DivAssign for Fixed32 {
  fn div_assign(&mut self, rhs: Self) {
    *self = *self / rhs;
  }
}

impl Div<u32> for Fixed32 {
  type Output = Self;

  fn div(self, rhs: u32) -> Self::Output {
    self.div_u32(rhs)
  }
}

impl DivAssign<u32> for Fixed32 {
  fn div_assign(&mut self, rhs: u32) {
    *self = *self / rhs;
  }
}

impl Debug for Fixed32 {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(
      f,
      "{} (0x{:08x})",
      self.encoding as f64 / Self::ONE as f64,
      self.encoding
    )
  }
}

#[cfg(test)]
mod tests {
  use googletest::prelude::*;

  use super::*;

  #[gtest]
  fn test_equality() {
    expect_eq!(Fixed32::one(), Fixed32::one());
    expect_eq!(Fixed32::zero(), Fixed32::zero());
    expect_ne!(Fixed32::zero(), Fixed32::one());

    expect_le!(Fixed32::one(), Fixed32::one());
    expect_le!(Fixed32::zero(), Fixed32::one());
  }

  #[gtest]
  fn test_arithmetic() {
    expect_eq!(Fixed32::quarter() * 2, Fixed32::half());
    expect_eq!(Fixed32::one() / 2, Fixed32::half());
    expect_eq!(Fixed32::half() + Fixed32::quarter(), 3 * Fixed32::quarter());
    expect_eq!(Fixed32::half() - Fixed32::quarter(), Fixed32::quarter());
  }
}
