#[cfg(target_feature = "fma")]
use crate::{avx_util::F32_PER_YMM, index::coord::MemoryIndex, silu::silu_fast_ps_avx2};
#[cfg(target_feature = "fma")]
use std::arch::x86_64::*;

use std::{
  fmt::Debug,
  ops::{Add, AddAssign, Index, IndexMut, Mul, Sub, SubAssign},
};

use crate::{
  array::Array2D,
  index::{Indexer, coord::LogicalCoord},
  mul::{LhsMatrix, RhsMatrix, TransposedRhsMatrix, mul_l_r_l, mul_l_r_rt},
};

// Alignment required for _mm256_load_ps
#[cfg(target_feature = "fma")]
const MATRIX_ALIGN: usize = 32;
#[cfg(has_sme)]
const MATRIX_ALIGN: usize = 64;
#[cfg(all(not(target_feature = "fma"), not(has_sme)))]
const MATRIX_ALIGN: usize = 4;

pub struct Matrix<const H: usize, const W: usize, I> {
  elements: Array2D<f32, H, W, MATRIX_ALIGN, I>,
}

impl<const H: usize, const W: usize, I> Matrix<H, W, I> {
  fn coords() -> impl Iterator<Item = LogicalCoord> {
    (0..H).flat_map(|r| (0..W).map(move |c| LogicalCoord { r, c }))
  }

  pub fn array(&self) -> &Array2D<f32, H, W, MATRIX_ALIGN, I> {
    &self.elements
  }

  pub fn array_mut(&mut self) -> &mut Array2D<f32, H, W, MATRIX_ALIGN, I> {
    &mut self.elements
  }
}

impl<const W: usize, I> Matrix<W, W, I>
where
  I: Indexer,
{
  pub fn identity() -> Self {
    Self::from_fn(|LogicalCoord { r, c }| (r == c) as u32 as f32)
  }
}

impl<const H: usize, const W: usize, I> Matrix<H, W, I>
where
  I: Indexer,
{
  pub fn zero() -> Self {
    Self::from_fn(|_| 0.)
  }

  pub fn new(elements: [[f32; W]; H]) -> Self {
    Self::from_fn(|LogicalCoord { r, c }| elements[r][c])
  }

  pub fn from_fn<F: FnMut(LogicalCoord) -> f32>(f: F) -> Self {
    Self {
      elements: Array2D::from_fn(f),
    }
  }

  pub fn iter(&self) -> impl Iterator<Item = (LogicalCoord, f32)> {
    self.elements.iter().map(|(coord, &v)| (coord, v))
  }

  pub fn iter_mut(&mut self) -> impl Iterator<Item = (LogicalCoord, &mut f32)> {
    self.elements.iter_mut()
  }

  pub fn apply<F: FnMut(f32) -> f32>(&mut self, mut f: F) {
    for (_, v) in self.array_mut().iter_mut() {
      *v = f(*v);
    }
  }

  pub fn apply_pair<F: FnMut(f32, f32) -> f32>(&mut self, rhs: &Self, mut f: F) {
    for ((_, l), (_, r)) in self.array_mut().iter_mut().zip(rhs.array().iter()) {
      *l = f(*l, *r);
    }
  }

  #[cfg(target_feature = "fma")]
  #[target_feature(enable = "avx2,fma")]
  pub(crate) fn apply_avx<F: FnMut(__m256) -> __m256>(&mut self, mut f: F) {
    debug_assert!((H * W).is_multiple_of(F32_PER_YMM));
    for i in (0..H * W).step_by(F32_PER_YMM) {
      let p = self.array_mut().at_mut(MemoryIndex(i)) as *mut f32;
      let v = unsafe { _mm256_load_ps(p) };
      let v = f(v);
      unsafe {
        _mm256_store_ps(p, v);
      }
    }
  }

  #[cfg(target_feature = "fma")]
  #[target_feature(enable = "avx2,fma")]
  pub(crate) fn apply_avx_pair<F: FnMut(__m256, __m256) -> __m256>(
    &mut self,
    rhs: &Self,
    mut f: F,
  ) {
    debug_assert!((H * W).is_multiple_of(F32_PER_YMM));
    for i in (0..H * W).step_by(F32_PER_YMM) {
      let lhs_p = self.array_mut().at_mut(MemoryIndex(i)) as *mut f32;
      let lhs_v = unsafe { _mm256_load_ps(lhs_p) };
      let rhs_p = rhs.array().at(MemoryIndex(i)) as *const f32;
      let rhs_v = unsafe { _mm256_load_ps(rhs_p) };
      let v = f(lhs_v, rhs_v);
      unsafe {
        _mm256_store_ps(lhs_p, v);
      }
    }
  }

  pub fn apply_silu(&mut self) {
    #[cfg(target_feature = "fma")]
    unsafe {
      self.apply_avx(|v| silu_fast_ps_avx2(v))
    };
    #[cfg(not(target_feature = "fma"))]
    self.apply(|v| v / (1. + (-v).exp()));
  }

  pub fn element_wise_mul(&mut self, rhs: &Self) {
    #[cfg(target_feature = "fma")]
    unsafe {
      self.apply_avx_pair(rhs, |lhs, rhs| _mm256_mul_ps(lhs, rhs));
    }
    #[cfg(not(target_feature = "fma"))]
    self.apply_pair(rhs, |lhs, rhs| lhs * rhs);
  }

  pub fn transpose(self) -> Matrix<W, H, I::Transposed> {
    Matrix {
      elements: self.elements.transpose(),
    }
  }
}

impl<const H: usize, const W: usize> LhsMatrix<H, W> {
  pub fn mul_l<const OTHER_W: usize>(&self, rhs: &RhsMatrix<W, OTHER_W>) -> LhsMatrix<H, OTHER_W> {
    let mut out = Matrix::from_fn(|_| 0.);
    mul_l_r_l(self, rhs, &mut out);
    out
  }

  pub fn mul_rt<const OTHER_W: usize>(
    &self,
    rhs: &RhsMatrix<W, OTHER_W>,
  ) -> TransposedRhsMatrix<H, OTHER_W> {
    let mut out = Matrix::from_fn(|_| 0.);
    mul_l_r_rt(self, rhs, &mut out);
    out
  }
}

impl<const H: usize, const W: usize, I> Clone for Matrix<H, W, I> {
  fn clone(&self) -> Self {
    Self {
      elements: self.elements.clone(),
    }
  }
}

impl<const H: usize, const W: usize, I: Indexer> Index<LogicalCoord> for Matrix<H, W, I> {
  type Output = f32;

  fn index(&self, coord: LogicalCoord) -> &Self::Output {
    &self.elements[coord]
  }
}

impl<const H: usize, const W: usize, I: Indexer> IndexMut<LogicalCoord> for Matrix<H, W, I> {
  fn index_mut(&mut self, coord: LogicalCoord) -> &mut Self::Output {
    &mut self.elements[coord]
  }
}

impl<const H: usize, const W: usize, I: Indexer> Add for Matrix<H, W, I> {
  type Output = Self;

  fn add(self, rhs: Self) -> Self {
    Self::from_fn(|coord| self[coord] + rhs[coord])
  }
}

impl<const H: usize, const W: usize, I: Indexer> Add for &Matrix<H, W, I> {
  type Output = Matrix<H, W, I>;

  fn add(self, rhs: Self) -> Self::Output {
    Matrix::from_fn(|coord| self[coord] + rhs[coord])
  }
}

impl<const H: usize, const W: usize, I: Indexer> AddAssign for Matrix<H, W, I> {
  fn add_assign(&mut self, rhs: Self) {
    for (coord, v) in self.elements.iter_mut() {
      *v += rhs[coord];
    }
  }
}

impl<const H: usize, const W: usize, I: Indexer> AddAssign<&Self> for Matrix<H, W, I> {
  fn add_assign(&mut self, rhs: &Self) {
    for (coord, v) in self.elements.iter_mut() {
      *v += rhs[coord];
    }
  }
}

impl<const H: usize, const W: usize, I: Indexer> Sub for Matrix<H, W, I> {
  type Output = Self;

  fn sub(self, rhs: Self) -> Self {
    Self::from_fn(|coord| self[coord] - rhs[coord])
  }
}

impl<const H: usize, const W: usize, I: Indexer> SubAssign for Matrix<H, W, I> {
  fn sub_assign(&mut self, rhs: Self) {
    for (coord, v) in self.elements.iter_mut() {
      *v -= rhs[coord];
    }
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<&RhsMatrix<K, W>> for &LhsMatrix<H, K> {
  type Output = LhsMatrix<H, W>;

  fn mul(self, rhs: &RhsMatrix<K, W>) -> Self::Output {
    self.mul_l(rhs)
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<&mut RhsMatrix<K, W>>
  for &mut LhsMatrix<H, K>
{
  type Output = LhsMatrix<H, W>;

  fn mul(self, rhs: &mut RhsMatrix<K, W>) -> Self::Output {
    self.mul_l(rhs)
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<RhsMatrix<K, W>> for LhsMatrix<H, K> {
  type Output = LhsMatrix<H, W>;

  fn mul(self, rhs: RhsMatrix<K, W>) -> Self::Output {
    self.mul_l(&rhs)
  }
}

impl<const H: usize, const W: usize, I: Indexer> Debug for Matrix<H, W, I> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    let width = Self::coords()
      .map(|coord| format!("{}", self[coord]).len())
      .max()
      .unwrap();

    for r in 0..H {
      write!(f, "[")?;
      for c in 0..W {
        if c != 0 {
          write!(f, ", ")?;
        }
        write!(f, "{:width$}", self[LogicalCoord { r, c }])?;
      }
      writeln!(f, "]")?;
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests {
  use std::borrow::Borrow;

  use googletest::prelude::*;

  use super::*;

  fn expect_matrix_eq<const H: usize, const W: usize, I: Indexer>(
    m1: impl Borrow<Matrix<H, W, I>>,
    m2: impl Borrow<Matrix<H, W, I>>,
  ) {
    let m1 = m1.borrow();
    let m2 = m2.borrow();
    for coord in Matrix::<H, W, I>::coords() {
      assert_that!(
        m1[coord],
        approx_eq(m2[coord]),
        "Value mismatch at {coord:?}:\n{m1:?}\n!=\n\n{m2:?}"
      );
    }
  }

  #[gtest]
  fn test_itentity_eq_self() {
    type M = LhsMatrix<64, 64>;
    expect_matrix_eq(M::identity(), M::identity());
  }

  #[gtest]
  fn test_add_identity() {
    type M = LhsMatrix<64, 64>;
    let sum = M::identity() + M::identity();
    let expected = M::from_fn(|LogicalCoord { r, c }| if r == c { 2. } else { 0. });
    expect_matrix_eq(sum, expected);
  }

  #[gtest]
  fn test_sub_identity() {
    type M = LhsMatrix<64, 64>;
    expect_matrix_eq(M::identity() - M::identity(), M::zero());
  }

  #[gtest]
  fn test_mul_identity() {
    type M = LhsMatrix<64, 64>;
    expect_matrix_eq(M::identity() * RhsMatrix::identity(), Matrix::identity());
  }

  #[gtest]
  #[ignore]
  fn test_mul_inverse() {
    let a = Matrix::new([[4., 3.], [1., 1.]]);
    let a_inv = Matrix::new([[1., -3.], [-1., 4.]]);
    expect_matrix_eq(a * a_inv, Matrix::identity());
  }

  #[gtest]
  #[ignore]
  fn test_mul_assymetric() {
    let a = Matrix::new([[1., 2., -3.], [4., -5., 6.]]);
    let a_inv = Matrix::new([[1.], [-1.], [0.5]]);
    let expected = Matrix::new([[-2.5], [12.]]);
    expect_matrix_eq(a * a_inv, expected);
  }
}
