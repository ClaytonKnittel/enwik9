use crate::attention::config::*;
use cknittel_util::array_enumerate_map::ArrayEnumerateMap;
use matmul::{
  index::{Indexer, coord::LogicalCoord},
  matrix::Matrix,
  mul::{LhsMatrix, TransposedRhsMatrix},
};

const BASE: f32 = 10_000.;

const TRIG_TABLE_SIZE: usize = SEQ_LEN * HEAD_DIM / 2;
const TRIG_TABLE: [(f32, f32); TRIG_TABLE_SIZE] = build_trig_table();

const fn build_trig_table() -> [(f32, f32); TRIG_TABLE_SIZE] {
  let mut trig_table = [(0., 0.); TRIG_TABLE_SIZE];

  let mut r = 0;
  while r != SEQ_LEN {
    let mut pair_index = 0;
    while pair_index != HEAD_DIM / 2 {
      // BASE.powf(-2. * pair_index as f32 / HEAD_DIM as f32)
      trig_const::pow(BASE as f64, -2. * (pair_index as f64) / HEAD_DIM as f64) as f32;
      pair_index += 1;
    }

    r += 1;
  }

  trig_table
}

#[cfg(target_feature = "fma")]
mod x86_64 {
  use super::*;
  use crate::attention::avx_math::exp256_ps;
  use matmul::mul::MAT_MICRO_KERNEL_H;
  use std::arch::x86_64::*;

  #[allow(unsafe_op_in_unsafe_fn)]
  #[target_feature(enable = "fma")]
  pub unsafe fn rope_lhs<const H: usize, const W: usize>(m: &LhsMatrix<H, W>) -> LhsMatrix<H, W> {
    todo!();
  }

  #[allow(unsafe_op_in_unsafe_fn)]
  #[target_feature(enable = "fma")]
  pub unsafe fn rope_rhs_t<const H: usize, const W: usize>(
    m: &TransposedRhsMatrix<H, W>,
  ) -> TransposedRhsMatrix<H, W> {
    todo!();
  }
}

fn rope_naive<I: Indexer>(m: &Matrix<SEQ_LEN, HEAD_DIM, I>) -> Matrix<SEQ_LEN, HEAD_DIM, I> {
  Matrix::from_fn(|coord| {
    let output_x = coord.c < (HEAD_DIM / 2);
    let pair_index = coord.c % (HEAD_DIM / 2);

    let x = m[LogicalCoord {
      r: coord.r,
      c: pair_index,
    }];
    let y = m[LogicalCoord {
      r: coord.r,
      c: pair_index + HEAD_DIM / 2,
    }];

    let theta = coord.r as f32 * BASE.powf(-2. * pair_index as f32 / HEAD_DIM as f32);
    let sin = theta.sin();
    let cos = theta.cos();

    if output_x {
      x * cos - y * sin
    } else {
      x * sin + y * cos
    }
  })
}

pub fn rope_lhs(m: &LhsMatrix<SEQ_LEN, HEAD_DIM>) -> LhsMatrix<SEQ_LEN, HEAD_DIM> {
  #[cfg(target_feature = "fma")]
  return unsafe { x86_64::rope_lhs(m) };

  #[allow(unreachable_code)]
  rope_naive(m)
}

pub fn rope_rhs_t(
  m: &TransposedRhsMatrix<SEQ_LEN, HEAD_DIM>,
) -> TransposedRhsMatrix<SEQ_LEN, HEAD_DIM> {
  #[cfg(target_feature = "fma")]
  return unsafe { x86_64::rope_rhs_t(m) };

  #[allow(unreachable_code)]
  rope_naive(m)
}

#[cfg(test)]
mod tests {
  use crate::attention::test_util::{expect_matrix_eq, random_matrix};

  use super::*;
  use googletest::prelude::*;
  use rand::{SeedableRng, rngs::StdRng};

  #[gtest]
  fn test_rope_lhs() {
    let mut rng = StdRng::seed_from_u64(0x123904939108593);
    for _ in 0..10 {
      let m: LhsMatrix<SEQ_LEN, HEAD_DIM> = random_matrix(&mut rng);
      expect_matrix_eq(rope_lhs(&m), rope_naive(&m));
    }
  }

  #[gtest]
  fn test_rope_rhs_t() {
    let mut rng = StdRng::seed_from_u64(0x193403105931);
    for _ in 0..10 {
      let m: TransposedRhsMatrix<SEQ_LEN, HEAD_DIM> = random_matrix(&mut rng);
      expect_matrix_eq(rope_rhs_t(&m), rope_naive(&m));
    }
  }
}
