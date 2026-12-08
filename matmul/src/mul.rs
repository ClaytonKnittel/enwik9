use cknittel_util::debug_assert_lt;

use crate::{
  array::ArrayDim,
  index::{Indexer, LogicalCoord, MemoryIndex, TransposeOf},
  matrix::Matrix,
};

const BASIC_BLOCK_W: usize = 16;
const BASIC_BLOCK_H: usize = 4;
const BASIC_BLOCK_SZ: usize = BASIC_BLOCK_H * BASIC_BLOCK_W;
const BASIC_BLOCK_SZ_FOR_OUT: usize = BASIC_BLOCK_SZ - (BASIC_BLOCK_W - BASIC_BLOCK_H);

pub struct LhsIndexer;
impl Indexer for LhsIndexer {
  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex {
    debug_assert_lt!(coord.r, dim.h);
    debug_assert_lt!(coord.c, dim.w);

    const W: usize = BASIC_BLOCK_W;
    debug_assert!(dim.w.is_multiple_of(W));
    debug_assert!(dim.h.is_multiple_of(W));

    let r = (coord.r / W) * (dim.w * W) + (coord.r % W) * W;
    let c = (coord.c / W) * (W * W) + (coord.c % W);
    MemoryIndex(r + c)
  }

  fn to_logical(i: MemoryIndex, dim: ArrayDim) -> LogicalCoord {
    debug_assert_lt!(i.0, dim.w * dim.h);

    const W: usize = BASIC_BLOCK_W;
    debug_assert!(dim.w.is_multiple_of(W));
    debug_assert!(dim.h.is_multiple_of(W));

    let i = i.0;
    let a = i % W;
    let b = i / W % W;
    let c = i / W % dim.w / W;
    let d = i / W / dim.w;

    LogicalCoord {
      r: b + W * d,
      c: a + W * c,
    }
  }
}

pub type RhsIndexer = TransposeOf<LhsIndexer>;

pub type LhsMatrix<const H: usize, const W: usize> = Matrix<H, W, LhsIndexer>;
pub type RhsMatrix<const H: usize, const W: usize> = Matrix<H, W, RhsIndexer>;

fn mul_basic_block(
  lhs: &[f32; BASIC_BLOCK_SZ],
  rhs: &[f32; BASIC_BLOCK_SZ],
  out: &mut [f32; BASIC_BLOCK_SZ_FOR_OUT],
) {
  for r in 0..BASIC_BLOCK_H {
    for c in 0..BASIC_BLOCK_H {
      out[r * BASIC_BLOCK_W + c] += (0..BASIC_BLOCK_W)
        .map(|k| lhs[r * BASIC_BLOCK_W + k] * rhs[c * BASIC_BLOCK_W + k])
        .sum::<f32>();
    }
  }
}

pub fn mul<const H: usize, const K: usize, const W: usize>(
  lhs: &LhsMatrix<H, K>,
  rhs: &RhsMatrix<K, W>,
  out: &mut LhsMatrix<H, W>,
) {
  debug_assert!(H.is_multiple_of(16));
  debug_assert!(K.is_multiple_of(16));
  debug_assert!(W.is_multiple_of(16));

  debug_assert!(out.array().iter().all(|(_, &v)| v == 0.));

  let lhs_dim = ArrayDim { h: H, w: K };
  let rhs_dim = ArrayDim { h: K, w: W };
  let out_dim = ArrayDim { h: H, w: W };

  for outer_r in (0..H).step_by(BASIC_BLOCK_W) {
    for outer_c in (0..W).step_by(BASIC_BLOCK_W) {
      for outer_k in (0..K).step_by(BASIC_BLOCK_W) {
        let lhs_i = LhsIndexer::to_raw(
          LogicalCoord {
            r: outer_r,
            c: outer_k,
          },
          lhs_dim,
        );
        let rhs_i = RhsIndexer::to_raw(
          LogicalCoord {
            r: outer_k,
            c: outer_c,
          },
          rhs_dim,
        );
        let out_i = LhsIndexer::to_raw(
          LogicalCoord {
            r: outer_r,
            c: outer_c,
          },
          out_dim,
        );

        for bb_r in 0..BASIC_BLOCK_W / BASIC_BLOCK_H {
          for bb_c in 0..BASIC_BLOCK_W / BASIC_BLOCK_H {
            let bb_lhs = lhs
              .array()
              .slice_of::<BASIC_BLOCK_SZ>(lhs_i + bb_r * BASIC_BLOCK_SZ);
            let bb_rhs = rhs
              .array()
              .slice_of::<BASIC_BLOCK_SZ>(rhs_i + bb_c * BASIC_BLOCK_SZ);
            let bb_out = out.array_mut().slice_of_mut::<BASIC_BLOCK_SZ_FOR_OUT>(
              out_i + bb_r * BASIC_BLOCK_SZ + bb_c * BASIC_BLOCK_H,
            );

            mul_basic_block(bb_lhs, bb_rhs, bb_out);
          }
        }
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use googletest::prelude::*;
  use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
  use std::borrow::Borrow;

  use crate::index::{Indexer, LogicalCoord, RowMajorIndex};

  use super::*;

  fn mul_naive<const H: usize, const K: usize, const W: usize, I1, I2, I3>(
    lhs: &Matrix<H, K, I1>,
    rhs: &Matrix<K, W, I2>,
  ) -> Matrix<H, W, I3>
  where
    I1: Indexer,
    I2: Indexer,
    I3: Indexer,
  {
    Matrix::from_fn(|LogicalCoord { r, c }| {
      (0..K)
        .map(|k| lhs[LogicalCoord { r, c: k }] * rhs[LogicalCoord { r: k, c }])
        .sum()
    })
  }

  fn expect_matrix_eq<const H: usize, const W: usize, I1: Indexer, I2: Indexer>(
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

  fn random_matrix<const H: usize, const W: usize, I: Indexer, R: Rng>(
    rng: &mut R,
  ) -> (Matrix<H, W, I>, Matrix<H, W, RowMajorIndex>) {
    let inputs = [[(); W]; H].map(|row| row.map(|_| rng.random::<f32>()));
    (Matrix::new(inputs), Matrix::new(inputs))
  }

  #[gtest]
  fn test_lhs_indexer() {
    let dim = ArrayDim { h: 32, w: 64 };

    let to_raw = |r: usize, c: usize| LhsIndexer::to_raw(LogicalCoord { r, c }, dim).0;
    let to_logical = |i: usize| LhsIndexer::to_logical(MemoryIndex(i), dim);

    let expect_equivalent = |(r, c): (usize, usize), i: usize| {
      expect_eq!(to_raw(r, c), i);
      expect_eq!(to_logical(i), LogicalCoord { r, c });
    };

    expect_equivalent((0, 0), 0);
    expect_equivalent((0, 1), 1);
    expect_equivalent((0, 15), 15);
    expect_equivalent((1, 0), 16);
    expect_equivalent((1, 15), 31);
    expect_equivalent((15, 0), 240);
    expect_equivalent((15, 15), 255);
    expect_equivalent((0, 16), 256);
    expect_equivalent((0, 32), 512);
    expect_equivalent((15, 63), 1023);
    expect_equivalent((16, 0), 1024);
    expect_equivalent((16, 16), 1280);
    expect_equivalent((31, 63), 2047);
  }

  fn do_matmul<const H: usize, const K: usize, const W: usize>(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);

    let (lhs, lhs_expected) = random_matrix::<H, K, _, _>(&mut rng);
    let (rhs, rhs_expected) = random_matrix::<K, W, _, _>(&mut rng);

    let expected: Matrix<_, _, RowMajorIndex> = mul_naive(&lhs_expected, &rhs_expected);
    let p = lhs * rhs;

    expect_matrix_eq(p, expected);
  }

  #[gtest]
  fn test_mul_16_x_16() {
    do_matmul::<16, 16, 16>(0x10293847_abcdef01);
  }

  #[gtest]
  fn test_mul_32_x_32() {
    do_matmul::<32, 32, 32>(0x1234abcd_9876fedc);
  }

  #[gtest]
  fn test_mul_64_x_64() {
    do_matmul::<64, 64, 64>(0x12439409_85938939);
  }

  #[gtest]
  fn test_mul_32_x_128_x_96() {
    do_matmul::<32, 128, 96>(0xad0be00b_b87d8238);
  }

  #[gtest]
  fn test_mul_256_x_192_x_128() {
    do_matmul::<256, 192, 128>(0x19040290_93184019);
  }
}
