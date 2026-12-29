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
  use matmul::{
    array::ArrayDim,
    mul::{LhsIndexer, StripedIndexer, TransposedRhsIndexer},
  };
  use std::arch::x86_64::*;

  const MATRIX_DIM: ArrayDim = ArrayDim {
    h: SEQ_LEN,
    w: HEAD_DIM,
  };

  #[repr(align(32))]
  struct TrigTable([f32; TRIG_TABLE_SIZE]);

  enum TrigTableMode {
    Lhs,
    RhsTranspose,
  }

  const TRIG_TABLE_SIZE: usize = SEQ_LEN * HEAD_DIM;
  const LHS_TRIG_TABLE: TrigTable = TrigTable(build_trig_table(TrigTableMode::Lhs));
  const RHS_TRIG_TABLE: TrigTable = TrigTable(build_trig_table(TrigTableMode::RhsTranspose));

  const fn build_trig_table(mode: TrigTableMode) -> [f32; TRIG_TABLE_SIZE] {
    let mut trig_table = [0.; TRIG_TABLE_SIZE];

    let mut r = 0;
    while r != SEQ_LEN {
      let mut pair_index = 0;

      while pair_index != HEAD_DIM / 2 {
        let angle =
          r as f64 * trig_const::pow(BASE as f64, -2. * (pair_index as f64) / HEAD_DIM as f64);
        let sin = trig_const::sin(angle) as f32;
        let cos = trig_const::cos(angle) as f32;

        let sin_coord = LogicalCoord { r, c: pair_index };
        let cos_coord = LogicalCoord {
          r,
          c: pair_index + HEAD_DIM / 2,
        };
        let (sin_coord, cos_coord) = match mode {
          TrigTableMode::Lhs => (
            LhsIndexer::to_raw(sin_coord, MATRIX_DIM),
            LhsIndexer::to_raw(cos_coord, MATRIX_DIM),
          ),
          TrigTableMode::RhsTranspose => (
            TransposedRhsIndexer::to_raw(sin_coord, MATRIX_DIM),
            TransposedRhsIndexer::to_raw(cos_coord, MATRIX_DIM),
          ),
        };

        trig_table[sin_coord.0] = sin;
        trig_table[cos_coord.0] = cos;

        pair_index += 1;
      }

      r += 1;
    }

    trig_table
  }

  #[allow(unsafe_op_in_unsafe_fn)]
  #[target_feature(enable = "fma")]
  unsafe fn rope_generic<const STRIP_H: usize>(
    m: &Matrix<SEQ_LEN, HEAD_DIM, StripedIndexer<STRIP_H>>,
    trig_table: &TrigTable,
  ) -> Matrix<SEQ_LEN, HEAD_DIM, StripedIndexer<STRIP_H>> {
    const YMM_SIZE: usize = 8;
    let strip_size = STRIP_H * HEAD_DIM;

    let mut ptr = m.array().slice().as_ptr();

    let mut res = Matrix::zero();
    let mut res_ptr = res.array_mut().slice_mut().as_mut_ptr();

    let mut sin_trig_ptr = trig_table.0.as_ptr();
    let mut cos_trig_ptr = sin_trig_ptr.add(strip_size / 2);

    for _ in 0..SEQ_LEN / STRIP_H {
      let half_ptr = ptr.add(strip_size / 2);
      let mut rhs_ptr = half_ptr;

      let res_half_ptr = res_ptr.add(strip_size / 2);
      let mut res_rhs_ptr = res_half_ptr;

      while ptr != half_ptr {
        let x1 = _mm256_load_ps(ptr);
        let x2 = _mm256_load_ps(ptr.add(YMM_SIZE));
        let y1 = _mm256_load_ps(rhs_ptr);
        let y2 = _mm256_load_ps(rhs_ptr.add(YMM_SIZE));
        let sin1 = _mm256_load_ps(sin_trig_ptr);
        let sin2 = _mm256_load_ps(sin_trig_ptr.add(YMM_SIZE));
        let cos1 = _mm256_load_ps(cos_trig_ptr);
        let cos2 = _mm256_load_ps(cos_trig_ptr.add(YMM_SIZE));

        let rx1 = _mm256_fmsub_ps(x1, cos1, _mm256_mul_ps(y1, sin1));
        let rx2 = _mm256_fmsub_ps(x2, cos2, _mm256_mul_ps(y2, sin2));
        let ry1 = _mm256_fmadd_ps(x1, sin1, _mm256_mul_ps(y1, cos1));
        let ry2 = _mm256_fmadd_ps(x2, sin2, _mm256_mul_ps(y2, cos2));

        _mm256_store_ps(res_ptr, rx1);
        _mm256_store_ps(res_ptr.add(YMM_SIZE), rx2);
        _mm256_store_ps(res_rhs_ptr, ry1);
        _mm256_store_ps(res_rhs_ptr.add(YMM_SIZE), ry2);

        ptr = ptr.add(2 * YMM_SIZE);
        rhs_ptr = rhs_ptr.add(2 * YMM_SIZE);
        res_ptr = res_ptr.add(2 * YMM_SIZE);
        res_rhs_ptr = res_rhs_ptr.add(2 * YMM_SIZE);
        sin_trig_ptr = sin_trig_ptr.add(2 * YMM_SIZE);
        cos_trig_ptr = cos_trig_ptr.add(2 * YMM_SIZE);
      }

      ptr = rhs_ptr;
      res_ptr = res_rhs_ptr;
      sin_trig_ptr = cos_trig_ptr;
      cos_trig_ptr = sin_trig_ptr.add(strip_size / 2);
    }

    res
  }

  #[allow(unsafe_op_in_unsafe_fn)]
  #[target_feature(enable = "fma")]
  pub unsafe fn rope_lhs(m: &LhsMatrix<SEQ_LEN, HEAD_DIM>) -> LhsMatrix<SEQ_LEN, HEAD_DIM> {
    rope_generic(m, &LHS_TRIG_TABLE)
  }

  #[allow(unsafe_op_in_unsafe_fn)]
  #[target_feature(enable = "fma")]
  pub unsafe fn rope_rhs_t(
    m: &TransposedRhsMatrix<SEQ_LEN, HEAD_DIM>,
  ) -> TransposedRhsMatrix<SEQ_LEN, HEAD_DIM> {
    rope_generic(m, &RHS_TRIG_TABLE)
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
