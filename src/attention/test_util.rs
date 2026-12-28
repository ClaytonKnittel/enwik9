use std::borrow::Borrow;

use googletest::prelude::*;
use matmul::{
  index::{Indexer, coord::LogicalCoord},
  matrix::Matrix,
};
use rand::{Rng, RngExt};

pub fn random_matrix<const H: usize, const W: usize, I: Indexer, R: Rng>(
  rng: &mut R,
) -> Matrix<H, W, I> {
  let inputs = [[(); W]; H].map(|row| row.map(|_| rng.random::<f32>()));
  Matrix::new(inputs)
}

pub fn expect_matrix_eq<const H: usize, const W: usize, I1: Indexer, I2: Indexer>(
  m1: impl Borrow<Matrix<H, W, I1>>,
  m2: impl Borrow<Matrix<H, W, I2>>,
) {
  let m1 = m1.borrow();
  let m2 = m2.borrow();
  for r in 0..H {
    for c in 0..W {
      let coord = LogicalCoord { r, c };
      assert_that!(
        m1[coord],
        approx_eq(m2[coord]),
        "Value mismatch at {coord:?}:\n{m1:?}\n!=\n\n{m2:?}"
      );
    }
  }
}
