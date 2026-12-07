use std::{
  fmt::Debug,
  marker::PhantomData,
  ops::{Add, AddAssign, Index, Mul, Sub, SubAssign},
};

use crate::index::{ColMajorIndex, Indexer, LogicalCoord, MemoryCoord, RowMajorIndex};

type LhsIndexer = RowMajorIndex;
type RhsIndexer = ColMajorIndex;

pub type RowMatrix<const H: usize, const W: usize> = Matrix<H, W, RowMajorIndex>;
pub type ColMatrix<const H: usize, const W: usize> = Matrix<H, W, ColMajorIndex>;

#[derive(Clone)]
pub struct Matrix<const H: usize, const W: usize, I> {
  elements: [[f32; W]; H],
  _phony: PhantomData<I>,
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
  fn coords() -> impl Iterator<Item = LogicalCoord> {
    (0..H).flat_map(|r| (0..W).map(move |c| LogicalCoord { r, c }))
  }

  pub fn zero() -> Self {
    Self::from_fn(|_| 0.)
  }

  pub fn new(elements: [[f32; W]; H]) -> Self {
    let mut r = 0;
    Self {
      elements: [(); H].map(|_| {
        let mut c = 0;
        let row = [(); W].map(|_| {
          let i = I::from_memory_coord(MemoryCoord { r, c }).to_coord();
          c += 1;
          elements[i.r][i.c]
        });
        r += 1;
        row
      }),
      _phony: PhantomData,
    }
  }

  pub fn from_fn<F: FnMut(LogicalCoord) -> f32>(mut f: F) -> Self {
    let mut r = 0;
    Self {
      elements: [(); H].map(|_| {
        let mut c = 0;
        let row = [(); W].map(|_| {
          let i = I::from_memory_coord(MemoryCoord { r, c });
          let val = f(i.into());
          c += 1;
          val
        });

        r += 1;

        row
      }),
      _phony: PhantomData,
    }
  }

  pub fn iter(&self) -> impl Iterator<Item = (LogicalCoord, f32)> {
    self.elements.iter().enumerate().flat_map(|(r, row)| {
      row
        .iter()
        .enumerate()
        .map(move |(c, &v)| (I::from_memory_coord(MemoryCoord { r, c }).into(), v))
    })
  }

  pub fn iter_mut(&mut self) -> impl Iterator<Item = (LogicalCoord, &mut f32)> {
    self.elements.iter_mut().enumerate().flat_map(|(r, row)| {
      row
        .iter_mut()
        .enumerate()
        .map(move |(c, v)| (I::from_memory_coord(MemoryCoord { r, c }).into(), v))
    })
  }
}

impl<const H: usize, const W: usize, I: Indexer> Index<LogicalCoord> for Matrix<H, W, I> {
  type Output = f32;

  fn index(&self, coord: LogicalCoord) -> &Self::Output {
    let i = I::from_coord(coord).to_memory_coord();
    &self.elements[i.r][i.c]
  }
}

impl<const H: usize, const W: usize, I: Indexer> Add for Matrix<H, W, I> {
  type Output = Self;

  fn add(self, rhs: Self) -> Self {
    Self::from_fn(|coord| self[coord] + rhs[coord])
  }
}

impl<const H: usize, const W: usize, I: Indexer> AddAssign for Matrix<H, W, I> {
  fn add_assign(&mut self, rhs: Self) {
    for (coord, v) in self.iter_mut() {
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
    for (coord, v) in self.iter_mut() {
      *v -= rhs[coord];
    }
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<&Matrix<K, W, RhsIndexer>>
  for &Matrix<H, K, LhsIndexer>
{
  type Output = Matrix<H, W, LhsIndexer>;

  fn mul(self, rhs: &Matrix<K, W, RhsIndexer>) -> Self::Output {
    Matrix::from_fn(|LogicalCoord { r, c }| {
      (0..K)
        .map(|k| self[LogicalCoord { r, c: k }] * rhs[LogicalCoord { r: k, c }])
        .sum()
    })
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<&mut Matrix<K, W, RhsIndexer>>
  for &mut Matrix<H, K, LhsIndexer>
{
  type Output = Matrix<H, W, LhsIndexer>;

  fn mul(self, rhs: &mut Matrix<K, W, RhsIndexer>) -> Self::Output {
    &*self * &*rhs
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<Matrix<K, W, RhsIndexer>>
  for Matrix<H, K, LhsIndexer>
{
  type Output = Matrix<H, W, LhsIndexer>;

  fn mul(self, rhs: Matrix<K, W, RhsIndexer>) -> Self::Output {
    &self * &rhs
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

  fn expect_matrix_eq<const H: usize, const W: usize>(
    m1: impl Borrow<RowMatrix<H, W>>,
    m2: impl Borrow<RowMatrix<H, W>>,
  ) {
    let m1 = m1.borrow();
    let m2 = m2.borrow();
    for coord in RowMatrix::<H, W>::coords() {
      assert_that!(
        m1[coord],
        approx_eq(m2[coord]),
        "Value mismatch at {coord:?}:\n{m1:?}\n!=\n\n{m2:?}"
      );
    }
  }

  #[gtest]
  fn test_itentity_eq_self() {
    type M = RowMatrix<16, 16>;
    expect_matrix_eq(M::identity(), M::identity());
  }

  #[gtest]
  fn test_add_identity() {
    type M = RowMatrix<16, 16>;
    let sum = M::identity() + M::identity();
    let expected = M::from_fn(|LogicalCoord { r, c }| if r == c { 2. } else { 0. });
    expect_matrix_eq(sum, expected);
  }

  #[gtest]
  fn test_sub_identity() {
    type M = RowMatrix<16, 16>;
    expect_matrix_eq(M::identity() - M::identity(), M::zero());
  }

  #[gtest]
  fn test_mul_identity() {
    type M = RowMatrix<16, 16>;
    expect_matrix_eq(M::identity() * ColMatrix::identity(), M::identity());
  }

  #[gtest]
  fn test_mul_inverse() {
    let a = Matrix::new([[4., 3.], [1., 1.]]);
    let a_inv = Matrix::new([[1., -3.], [-1., 4.]]);
    expect_matrix_eq(a * a_inv, Matrix::identity());
  }

  #[gtest]
  fn test_mul_assymetric() {
    let a = Matrix::new([[1., 2., -3.], [4., -5., 6.]]);
    let a_inv = ColMatrix::new([[1.], [-1.], [0.5]]);
    let expected = Matrix::new([[-2.5], [12.]]);
    expect_matrix_eq(a * a_inv, expected);
  }
}
