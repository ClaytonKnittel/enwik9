use matmul::{index::coord::LogicalCoord, mul::LhsMatrix};

pub fn softmax<const H: usize, const W: usize>(mut m: LhsMatrix<H, W>) -> LhsMatrix<H, W> {
  for r in 0..H {
    let max = (0..W)
      .map(|c| m[LogicalCoord { r, c }])
      .max_by(|f1, f2| f1.total_cmp(f2))
      .unwrap();
    let sum_inv = 1.
      / (0..W)
        .map(|c| (m[LogicalCoord { r, c }] - max).exp())
        .sum::<f32>();
    for c in 0..W {
      let v = m[LogicalCoord { r, c }];
      m[LogicalCoord { r, c }] = (v - max).exp() * sum_inv;
    }
  }

  m
}

#[cfg(test)]
mod tests {
  use crate::attention::test_util::{expect_matrix_eq, random_matrix};

  use super::*;
  use googletest::prelude::*;
  use matmul::{index::Indexer, matrix::Matrix, mul::LhsMatrix};
  use rand::{SeedableRng, rngs::StdRng};

  pub fn softmax_naive<const H: usize, const W: usize, I: Indexer>(
    mut m: Matrix<H, W, I>,
  ) -> Matrix<H, W, I> {
    for r in 0..H {
      let max = (0..W)
        .map(|c| m[LogicalCoord { r, c }])
        .max_by(|f1, f2| f1.total_cmp(f2))
        .unwrap();
      let sum_inv = 1.
        / (0..W)
          .map(|c| (m[LogicalCoord { r, c }] - max).exp())
          .sum::<f32>();
      for c in 0..W {
        let v = m[LogicalCoord { r, c }];
        m[LogicalCoord { r, c }] = (v - max).exp() * sum_inv;
      }
    }

    m
  }

  #[gtest]
  fn test_softmax_32_x_256() {
    let mut rng = StdRng::seed_from_u64(0x123904939108593);
    for _ in 0..10 {
      let m: LhsMatrix<32, 256> = random_matrix(&mut rng);
      expect_matrix_eq(softmax(m.clone()), softmax_naive(m));
    }
  }
}
