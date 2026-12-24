use rand::{Rng, RngExt};

use crate::{
  index::{Indexer, RowMajorIndex},
  matrix::Matrix,
};

#[allow(dead_code)]
pub fn random_matrix<const H: usize, const W: usize, I: Indexer, R: Rng>(
  rng: &mut R,
) -> Matrix<H, W, I> {
  let inputs = [[(); W]; H].map(|row| row.map(|_| rng.random::<f32>()));
  Matrix::new(inputs)
}

pub fn random_matrix_pair<const H: usize, const W: usize, I: Indexer, R: Rng>(
  rng: &mut R,
) -> (Matrix<H, W, I>, Matrix<H, W, RowMajorIndex>) {
  let inputs = [[(); W]; H].map(|row| row.map(|_| rng.random::<f32>()));
  (Matrix::new(inputs), Matrix::new(inputs))
}
