use cknittel_util::{array_slice_of::ArraySliceOf, debug_assert_lt};

use crate::{
  array::ArrayDim,
  index::{Indexer, LogicalCoord, MemoryIndex, TransposeOf},
  matrix::Matrix,
};

const MICRO_KERNEL_W: usize = 16;
const MICRO_KERNEL_H: usize = 4;
const MICRO_KERNEL_SZ: usize = MICRO_KERNEL_H * MICRO_KERNEL_W;
const MICRO_KERNEL_SZ_FOR_OUT: usize = MICRO_KERNEL_SZ - (MICRO_KERNEL_W - MICRO_KERNEL_H);

const BASIC_BLOCK_W: usize = MICRO_KERNEL_W;
const BASIC_BLOCK_SZ: usize = BASIC_BLOCK_W * BASIC_BLOCK_W;
const BASIC_BLOCK_SZ_X2: usize = 2 * BASIC_BLOCK_SZ;

const MACRO_BLOCK_W: usize = 64;
const MACRO_BLOCK_SZ: usize = MACRO_BLOCK_W * MACRO_BLOCK_W;

pub struct LhsIndexer;
impl Indexer for LhsIndexer {
  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex {
    debug_assert_lt!(coord.r, dim.h);
    debug_assert_lt!(coord.c, dim.w);

    const MB_W: usize = MACRO_BLOCK_W;
    const MB_SZ: usize = MB_W * MB_W;

    const BB_W: usize = BASIC_BLOCK_W;
    const BB_SZ: usize = BB_W * BB_W;

    debug_assert!(dim.w.is_multiple_of(MB_W));
    debug_assert!(dim.h.is_multiple_of(MB_W));

    let mb_r = coord.r / MB_W;
    let mb_c = coord.c / MB_W;

    let inner_r = coord.r % BB_W;
    let inner_c = coord.c % BB_W;

    let bb_r = coord.r % MB_W / BB_W;
    let bb_c = coord.c % MB_W / BB_W;
    debug_assert!((0..4).contains(&bb_r));
    debug_assert!((0..4).contains(&bb_c));

    #[allow(clippy::erasing_op, clippy::identity_op)]
    const BB_IDX_MAP: [usize; 16] = [
      0 * BB_SZ,
      1 * BB_SZ,
      4 * BB_SZ,
      5 * BB_SZ,
      2 * BB_SZ,
      3 * BB_SZ,
      6 * BB_SZ,
      7 * BB_SZ,
      8 * BB_SZ,
      9 * BB_SZ,
      12 * BB_SZ,
      13 * BB_SZ,
      10 * BB_SZ,
      11 * BB_SZ,
      14 * BB_SZ,
      15 * BB_SZ,
    ];

    let inner_i = inner_c + inner_r * BB_W;
    let bb_i = BB_IDX_MAP[4 * bb_r + bb_c];
    let mb_i = mb_c * MB_SZ + mb_r * dim.w * MB_W;

    MemoryIndex(inner_i + bb_i + mb_i)
  }

  fn to_logical(i: MemoryIndex, dim: ArrayDim) -> LogicalCoord {
    debug_assert_lt!(i.0, dim.w * dim.h);

    const MB_W: usize = MACRO_BLOCK_W;
    const MB_SZ: usize = MB_W * MB_W;

    const BB_W: usize = BASIC_BLOCK_W;
    const BB_SZ: usize = BB_W * BB_W;

    let mb_per_row = dim.w / MB_W;

    debug_assert!(dim.w.is_multiple_of(MB_W));
    debug_assert!(dim.h.is_multiple_of(MB_W));

    #[allow(clippy::erasing_op, clippy::identity_op)]
    const BB_IDX_MAP: [(usize, usize); 16] = [
      (0 * BB_W, 0 * BB_W),
      (0 * BB_W, 1 * BB_W),
      (1 * BB_W, 0 * BB_W),
      (1 * BB_W, 1 * BB_W),
      (0 * BB_W, 2 * BB_W),
      (0 * BB_W, 3 * BB_W),
      (1 * BB_W, 2 * BB_W),
      (1 * BB_W, 3 * BB_W),
      (2 * BB_W, 0 * BB_W),
      (2 * BB_W, 1 * BB_W),
      (3 * BB_W, 0 * BB_W),
      (3 * BB_W, 1 * BB_W),
      (2 * BB_W, 2 * BB_W),
      (2 * BB_W, 3 * BB_W),
      (3 * BB_W, 2 * BB_W),
      (3 * BB_W, 3 * BB_W),
    ];

    let inner_i = i.0 % BB_SZ;
    let bb_i = i.0 % MB_SZ / BB_SZ;
    let mb_i = i.0 / MB_SZ;

    let r = inner_i / BB_W + BB_IDX_MAP[bb_i].0 + (mb_i / mb_per_row) * MB_W;
    let c = inner_i % BB_W + BB_IDX_MAP[bb_i].1 + (mb_i % mb_per_row) * MB_W;

    LogicalCoord { r, c }
  }
}

pub type RhsIndexer = TransposeOf<LhsIndexer>;

pub type LhsMatrix<const H: usize, const W: usize> = Matrix<H, W, LhsIndexer>;
pub type RhsMatrix<const H: usize, const W: usize> = Matrix<H, W, RhsIndexer>;

fn mul_micro_kernel(
  lhs: &[f32; MICRO_KERNEL_SZ],
  rhs: &[f32; MICRO_KERNEL_SZ],
  out: &mut [f32; MICRO_KERNEL_SZ_FOR_OUT],
) {
  for outer_k in 0..1 {
    for r in 0..MICRO_KERNEL_H {
      for c in 0..MICRO_KERNEL_H {
        out[r * MICRO_KERNEL_W + c] += (0..MICRO_KERNEL_W)
          .map(|k| {
            let l = lhs[outer_k * MICRO_KERNEL_SZ + r * MICRO_KERNEL_W + k];
            let r = rhs[outer_k * MICRO_KERNEL_SZ + c * MICRO_KERNEL_W + k];
            l * r
          })
          .sum::<f32>();
      }
    }
  }
}

/// This function actually multiplies 2 adjacent 16x16 basic blocks from `lhs`
/// and `rhs` accumulated into one 16 x 16 basic block of `out`.
fn mul_basic_block(
  lhs: &[f32; BASIC_BLOCK_SZ_X2],
  rhs: &[f32; BASIC_BLOCK_SZ_X2],
  out: &mut [f32; BASIC_BLOCK_SZ],
) {
  const MK_PER_BB: usize = BASIC_BLOCK_W / MICRO_KERNEL_H;
  for mk_k in 0..2 {
    for mk_r in 0..MK_PER_BB {
      for mk_c in 0..MK_PER_BB {
        let lhs = lhs.slice_of::<MICRO_KERNEL_SZ>(mk_k * BASIC_BLOCK_SZ + MICRO_KERNEL_SZ * mk_r);
        let rhs = rhs.slice_of::<MICRO_KERNEL_SZ>(mk_k * BASIC_BLOCK_SZ + MICRO_KERNEL_SZ * mk_c);
        let out = out
          .slice_of_mut::<MICRO_KERNEL_SZ_FOR_OUT>(mk_r * MICRO_KERNEL_SZ + mk_c * MICRO_KERNEL_H);
        mul_micro_kernel(lhs, rhs, out);
      }
    }
  }
}

fn mul_macro_block(
  lhs: &[f32; MACRO_BLOCK_SZ],
  rhs: &[f32; MACRO_BLOCK_SZ],
  out: &mut [f32; MACRO_BLOCK_SZ],
) {
  // Layout of the macro blocks, where each entry describes a 16x16 basic
  // block:
  //
  // Lhs layout:   Rhs layout:   Out layout: (same as Lhs)
  // [ 0 1 4 5 ]   [ 0 2 8 a ]   [ 0 1 4 5 ]
  // [ 2 3 6 7 ]   [ 1 3 9 b ]   [ 2 3 6 7 ]
  // [ 8 9 c d ]   [ 4 6 c e ]   [ 8 9 c d ]
  // [ a b e f ]   [ 5 7 d f ]   [ a b e f ]
  //
  // Order of operations: each column is a 16x16 mul
  //
  // lhs: 0101_2323 4545_6767 "                   8989_abab cdcd_efef "
  // rhs: 0123_0123 4567_4567 89ab_89ab cdef_cdef "
  // out: 0011_2233 "         4455_6677 "         8899_aabb "         ccdd_eeff "
  //
  // Since each mul is two memory-adjacent 16x16 blocks from Lhs/Rhs
  // accumulated into one 16x16 block of out, we can rewrite as follows, where
  // each column is now two 16x16 multiplies:
  //
  // lhs: 00_22 44_66 "           88_aa cc_ee "
  // rhs: 02_02 46_46 8a_8a ce_ce "
  // out: 01_23 "     45_67 "     89_ab "     cd_ef "

  const N: usize = (4 * 4 * 4) / 2;

  for i in 0..N {
    let lhs_i = (i & 0b00110) + ((i & 0b10000) >> 1);
    let lhs_start = BASIC_BLOCK_SZ * lhs_i;

    let rhs_i = ((i & 0b00001) << 1) + (i & 0b01100);
    let rhs_start = BASIC_BLOCK_SZ * rhs_i;

    let out_i = (i & 0b00011) + ((i & 0b11000) >> 1);
    let out_start = BASIC_BLOCK_SZ * out_i;

    let lhs = lhs.slice_of::<BASIC_BLOCK_SZ_X2>(lhs_start);
    let rhs = rhs.slice_of::<BASIC_BLOCK_SZ_X2>(rhs_start);
    let out = out.slice_of_mut::<BASIC_BLOCK_SZ>(out_start);
    mul_basic_block(lhs, rhs, out);
  }
}

pub fn mul<const H: usize, const K: usize, const W: usize>(
  lhs: &LhsMatrix<H, K>,
  rhs: &RhsMatrix<K, W>,
  out: &mut LhsMatrix<H, W>,
) {
  debug_assert!(H.is_multiple_of(MACRO_BLOCK_W));
  debug_assert!(K.is_multiple_of(MACRO_BLOCK_W));
  debug_assert!(W.is_multiple_of(MACRO_BLOCK_W));

  debug_assert!(out.array().iter().all(|(_, &v)| v == 0.));

  let lhs_dim = ArrayDim { h: H, w: K };
  let rhs_dim = ArrayDim { h: K, w: W };
  let out_dim = ArrayDim { h: H, w: W };

  for outer_r in (0..H).step_by(MACRO_BLOCK_W) {
    for outer_c in (0..W).step_by(MACRO_BLOCK_W) {
      for outer_k in (0..K).step_by(MACRO_BLOCK_W) {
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

        mul_macro_block(
          lhs.array().slice_of::<MACRO_BLOCK_SZ>(lhs_i),
          rhs.array().slice_of::<MACRO_BLOCK_SZ>(rhs_i),
          out.array_mut().slice_of_mut::<MACRO_BLOCK_SZ>(out_i),
        );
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
    let dim = ArrayDim { h: 128, w: 256 };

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
    expect_equivalent((1, 15), 2 * 16 - 1);
    expect_equivalent((15, 0), 16 * 15);
    expect_equivalent((15, 15), 16 * 16 - 1);
    expect_equivalent((0, 16), 16 * 16);
    expect_equivalent((0, 32), 32 * 32);
    expect_equivalent((0, 48), 32 * 32 + 16 * 16);
    expect_equivalent((16, 32), 32 * 32 + 2 * 16 * 16);
    expect_equivalent((16, 48), 32 * 32 + 3 * 16 * 16);
    expect_equivalent((32, 0), 2 * 32 * 32);
    expect_equivalent((32, 32), 3 * 32 * 32);
    expect_equivalent((0, 64), 64 * 64);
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
  #[ignore]
  fn test_mul_16_x_16() {
    do_matmul::<16, 16, 16>(0x10293847_abcdef01);
  }

  #[gtest]
  #[ignore]
  fn test_mul_32_x_32() {
    do_matmul::<32, 32, 32>(0x1234abcd_9876fedc);
  }

  #[gtest]
  fn test_mul_64_x_64() {
    do_matmul::<64, 64, 64>(0x12439409_85938939);
  }

  #[gtest]
  fn test_mul_64_x_128_x_128() {
    do_matmul::<64, 128, 128>(0xad0be00b_b87d8238);
  }

  #[gtest]
  fn test_mul_256_x_192_x_128() {
    do_matmul::<256, 192, 128>(0x19040290_93184019);
  }
}
