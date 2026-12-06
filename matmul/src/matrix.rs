use std::{
  fmt::Debug,
  ops::{Add, AddAssign, Index, Mul, Sub, SubAssign},
};

#[derive(Clone, Copy, Debug)]
pub struct Coord {
  r: usize,
  c: usize,
}

#[derive(Clone)]
pub struct Matrix<const H: usize, const W: usize> {
  elements: [[f32; W]; H],
}

impl<const W: usize> Matrix<W, W> {
  pub fn identity() -> Self {
    Self::from_fn(|Coord { r, c }| (r == c) as u32 as f32)
  }
}

impl<const H: usize, const W: usize> Matrix<H, W> {
  fn coords() -> impl Iterator<Item = Coord> {
    (0..H).flat_map(|r| (0..W).map(move |c| Coord { r, c }))
  }

  pub fn zero() -> Self {
    Self::from_fn(|_| 0.)
  }

  pub fn new(elements: [[f32; W]; H]) -> Self {
    Self { elements }
  }

  pub fn from_fn<F: FnMut(Coord) -> f32>(mut f: F) -> Self {
    let mut r = 0;
    Self {
      elements: [(); H].map(|_| {
        let mut c = 0;
        let row = [(); W].map(|_| {
          let val = f(Coord { r, c });
          c += 1;
          val
        });

        r += 1;

        row
      }),
    }
  }

  pub fn iter(&self) -> impl Iterator<Item = (Coord, f32)> {
    self.elements.iter().enumerate().flat_map(|(r, row)| {
      row
        .iter()
        .enumerate()
        .map(move |(c, &v)| (Coord { r, c }, v))
    })
  }

  pub fn iter_mut(&mut self) -> impl Iterator<Item = (Coord, &mut f32)> {
    self.elements.iter_mut().enumerate().flat_map(|(r, row)| {
      row
        .iter_mut()
        .enumerate()
        .map(move |(c, v)| (Coord { r, c }, v))
    })
  }
}

impl<const H: usize, const W: usize> Index<Coord> for Matrix<H, W> {
  type Output = f32;

  fn index(&self, Coord { r, c }: Coord) -> &Self::Output {
    &self.elements[r][c]
  }
}

impl<const H: usize, const W: usize> Add for Matrix<H, W> {
  type Output = Self;

  fn add(self, rhs: Self) -> Self {
    Self::from_fn(|coord| self[coord] + rhs[coord])
  }
}

impl<const H: usize, const W: usize> AddAssign for Matrix<H, W> {
  fn add_assign(&mut self, rhs: Self) {
    for (coord, v) in self.iter_mut() {
      *v += rhs[coord];
    }
  }
}

impl<const H: usize, const W: usize> Sub for Matrix<H, W> {
  type Output = Self;

  fn sub(self, rhs: Self) -> Self {
    Self::from_fn(|coord| self[coord] - rhs[coord])
  }
}

impl<const H: usize, const W: usize> SubAssign for Matrix<H, W> {
  fn sub_assign(&mut self, rhs: Self) {
    for (coord, v) in self.iter_mut() {
      *v -= rhs[coord];
    }
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<&Matrix<K, W>> for &Matrix<H, K> {
  type Output = Matrix<H, W>;

  fn mul(self, rhs: &Matrix<K, W>) -> Self::Output {
    Matrix::<H, W>::from_fn(|Coord { r, c }| {
      (0..K)
        .map(|k| self[Coord { r, c: k }] * rhs[Coord { r: k, c }])
        .sum()
    })
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<&mut Matrix<K, W>> for &mut Matrix<H, K> {
  type Output = Matrix<H, W>;

  fn mul(self, rhs: &mut Matrix<K, W>) -> Self::Output {
    &*self * &*rhs
  }
}

impl<const H: usize, const K: usize, const W: usize> Mul<Matrix<K, W>> for Matrix<H, K> {
  type Output = Matrix<H, W>;

  fn mul(self, rhs: Matrix<K, W>) -> Self::Output {
    &self * &rhs
  }
}

impl<const H: usize, const W: usize> Debug for Matrix<H, W> {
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
        write!(f, "{:width$}", self[Coord { r, c }])?;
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
    m1: impl Borrow<Matrix<H, W>>,
    m2: impl Borrow<Matrix<H, W>>,
  ) {
    let m1 = m1.borrow();
    let m2 = m2.borrow();
    for coord in Matrix::<H, W>::coords() {
      assert_that!(
        m1[coord],
        approx_eq(m2[coord]),
        "Value mismatch at {coord:?}:\n{m1:?}\n!=\n\n{m2:?}"
      );
    }
  }

  #[gtest]
  fn test_itentity_eq_self() {
    type M = Matrix<16, 16>;
    expect_matrix_eq(M::identity(), M::identity());
  }

  #[gtest]
  fn test_add_identity() {
    type M = Matrix<16, 16>;
    let sum = M::identity() + M::identity();
    let expected = M::from_fn(|Coord { r, c }| if r == c { 2. } else { 0. });
    expect_matrix_eq(sum, expected);
  }

  #[gtest]
  fn test_sub_identity() {
    type M = Matrix<16, 16>;
    expect_matrix_eq(M::identity() - M::identity(), M::zero());
  }

  #[gtest]
  fn test_mul_identity() {
    type M = Matrix<16, 16>;
    expect_matrix_eq(M::identity() * M::identity(), M::identity());
  }

  #[gtest]
  fn test_mul_inverse() {
    type M = Matrix<2, 2>;

    let a = M::new([[4., 3.], [1., 1.]]);
    let a_inv = M::new([[1., -3.], [-1., 4.]]);
    expect_matrix_eq(a * a_inv, M::identity());
  }

  #[gtest]
  fn test_mul_assymetric() {
    let a = Matrix::new([[1., 2., -3.], [4., -5., 6.]]);
    let a_inv = Matrix::new([[1.], [-1.], [0.5]]);
    let expected = Matrix::new([[-2.5], [12.]]);
    expect_matrix_eq(a * a_inv, expected);
  }
}
