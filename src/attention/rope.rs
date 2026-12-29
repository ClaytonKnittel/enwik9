use crate::attention::config::*;
use matmul::{
  index::{Indexer, coord::LogicalCoord},
  matrix::Matrix,
  mul::{LhsMatrix, TransposedRhsMatrix},
};

const BASE: f32 = 10_000.;

#[cfg(target_feature = "fma")]
mod x86_64 {
  use super::*;
  use matmul::mul::MAT_MICRO_KERNEL_H;
  use std::arch::x86_64::*;

  #[repr(align(32))]
  struct TrigTable([f32; TRIG_TABLE_SIZE]);

  const TRIG_TABLE_SIZE: usize = SEQ_LEN * HEAD_DIM;
  const TRIG_TABLE: TrigTable = TrigTable(build_trig_table());

  const STRIP_SIZE: usize = MAT_MICRO_KERNEL_H * HEAD_DIM;

  const fn build_trig_table() -> [f32; TRIG_TABLE_SIZE] {
    let mut trig_table = [0.; TRIG_TABLE_SIZE];

    let mut r = 0;
    while r != SEQ_LEN {
      let mut pair_index = 0;

      let strip_idx = r / MAT_MICRO_KERNEL_H;
      let strip_r = r % MAT_MICRO_KERNEL_H;

      while pair_index != HEAD_DIM / 2 {
        let angle =
          r as f64 * trig_const::pow(BASE as f64, -2. * (pair_index as f64) / HEAD_DIM as f64);
        let sin = trig_const::sin(angle) as f32;
        let cos = trig_const::cos(angle) as f32;

        let idx = strip_idx * STRIP_SIZE + pair_index * 2 * MAT_MICRO_KERNEL_H + strip_r;
        trig_table[idx] = sin;
        trig_table[idx + MAT_MICRO_KERNEL_H] = cos;
        pair_index += 1;
      }

      r += 1;
    }

    trig_table
  }

  #[allow(unsafe_op_in_unsafe_fn)]
  #[target_feature(enable = "fma")]
  pub unsafe fn rope_lhs(m: &LhsMatrix<SEQ_LEN, HEAD_DIM>) -> LhsMatrix<SEQ_LEN, HEAD_DIM> {
    let mut ptr = m.array().slice().as_ptr();

    let mut res = Matrix::zero();
    let mut res_ptr = res.array_mut().slice_mut().as_mut_ptr();

    let mut trig_ptr = TRIG_TABLE.0.as_ptr();

    for _ in 0..SEQ_LEN / MAT_MICRO_KERNEL_H {
      let half_ptr = ptr.add(STRIP_SIZE / 2);
      let mut rhs_ptr = half_ptr;

      let res_half_ptr = res_ptr.add(STRIP_SIZE / 2);
      let mut res_rhs_ptr = res_half_ptr;

      while ptr != half_ptr {
        let x1 = _mm256_load_ps(ptr);
        let x2 = _mm256_load_ps(ptr.add(8));
        let y1 = _mm256_load_ps(rhs_ptr);
        let y2 = _mm256_load_ps(rhs_ptr.add(8));
        let sin1 = _mm256_load_ps(trig_ptr);
        let sin2 = _mm256_load_ps(trig_ptr.add(8));
        let cos1 = _mm256_load_ps(trig_ptr.add(16));
        let cos2 = _mm256_load_ps(trig_ptr.add(24));

        let rx1 = _mm256_fmsub_ps(x1, cos1, _mm256_mul_ps(y1, sin1));
        let rx2 = _mm256_fmsub_ps(x2, cos2, _mm256_mul_ps(y2, sin2));
        let ry1 = _mm256_fmadd_ps(x1, sin1, _mm256_mul_ps(y1, cos1));
        let ry2 = _mm256_fmadd_ps(x2, sin2, _mm256_mul_ps(y2, cos2));

        _mm256_store_ps(res_ptr, rx1);
        _mm256_store_ps(res_ptr.add(8), rx2);
        _mm256_store_ps(res_rhs_ptr, ry1);
        _mm256_store_ps(res_rhs_ptr.add(8), ry2);

        ptr = ptr.add(MAT_MICRO_KERNEL_H);
        rhs_ptr = rhs_ptr.add(MAT_MICRO_KERNEL_H);
        res_ptr = res_ptr.add(MAT_MICRO_KERNEL_H);
        res_rhs_ptr = res_rhs_ptr.add(MAT_MICRO_KERNEL_H);
        trig_ptr = trig_ptr.add(2 * MAT_MICRO_KERNEL_H);
      }

      ptr = rhs_ptr;
      res_ptr = res_rhs_ptr;
    }

    res
  }

  #[allow(unsafe_op_in_unsafe_fn)]
  #[target_feature(enable = "fma")]
  pub unsafe fn rope_rhs_t(
    m: &TransposedRhsMatrix<SEQ_LEN, HEAD_DIM>,
  ) -> TransposedRhsMatrix<SEQ_LEN, HEAD_DIM> {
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
  // #[cfg(target_feature = "fma")]
  // return unsafe { x86_64::rope_rhs_t(m) };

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
