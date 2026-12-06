use std::ops::{Add, AddAssign, Index, Sub, SubAssign};

#[derive(Clone, Copy, Debug)]
struct Coord {
  r: usize,
  c: usize,
}

struct Matrix<const H: usize, const W: usize> {
  elements: [[f32; W]; H],
}

impl<const W: usize> Matrix<W, W> {
  pub fn identity() -> Self {
    Self::construct_from_fn(|Coord { r, c }| (r == c) as u32 as f32)
  }
}

impl<const H: usize, const W: usize> Matrix<H, W> {
  fn coords() -> impl Iterator<Item = Coord> {
    (0..H).flat_map(|r| (0..W).map(move |c| Coord { r, c }))
  }

  pub fn zero() -> Self {
    Self::construct_from_fn(|_| 0.)
  }

  pub fn construct_from_fn<F: FnMut(Coord) -> f32>(mut f: F) -> Self {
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

  fn visit_all_mut(&mut self) -> impl Iterator<Item = (&mut f32, Coord)> {
    self.elements.iter_mut().enumerate().flat_map(|(r, row)| {
      row
        .iter_mut()
        .enumerate()
        .map(move |(c, v)| (v, Coord { r, c }))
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
    Self::construct_from_fn(|coord| self[coord] + rhs[coord])
  }
}

impl<const H: usize, const W: usize> AddAssign for Matrix<H, W> {
  fn add_assign(&mut self, rhs: Self) {
    for (v, coord) in self.visit_all_mut() {
      *v += rhs[coord];
    }
  }
}

impl<const H: usize, const W: usize> Sub for Matrix<H, W> {
  type Output = Self;

  fn sub(self, rhs: Self) -> Self {
    Self::construct_from_fn(|coord| self[coord] - rhs[coord])
  }
}

impl<const H: usize, const W: usize> SubAssign for Matrix<H, W> {
  fn sub_assign(&mut self, rhs: Self) {
    for (v, coord) in self.visit_all_mut() {
      *v -= rhs[coord];
    }
  }
}

#[cfg(test)]
mod tests {
  use googletest::prelude::*;

  use super::*;

  fn expect_matrix_eq<const H: usize, const W: usize>(m1: &Matrix<H, W>, m2: &Matrix<H, W>) {
    for coord in Matrix::<H, W>::coords() {
      expect_float_eq!(m1[coord], m2[coord], "Value mismatch at {coord:?}");
    }
  }

  #[gtest]
  fn test_itentity() {
    let i1 = Matrix::<16, 16>::identity();
    let i2 = Matrix::<16, 16>::identity();
    expect_matrix_eq(&i1, &i2);
  }

  #[gtest]
  fn test_add() {
    let sum = Matrix::<16, 16>::identity() + Matrix::<16, 16>::identity();
    let expected =
      Matrix::<16, 16>::construct_from_fn(|Coord { r, c }| if r == c { 2. } else { 0. });
    expect_matrix_eq(&sum, &expected);
  }

  #[gtest]
  fn test_sub() {
    let sum = Matrix::<16, 16>::identity() - Matrix::<16, 16>::identity();
    let expected = Matrix::<16, 16>::zero();
    expect_matrix_eq(&sum, &expected);
  }
}
