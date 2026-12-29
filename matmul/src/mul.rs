#[cfg(target_feature = "fma")]
use crate::micro_kernel_avx::{
  LhsOutput, MICRO_KERNEL_H, MICRO_KERNEL_W, RhsTransposeOutput, WriteBatch, mul_micro_kernel,
};
#[cfg(not(any(target_feature = "fma", has_sme)))]
use crate::micro_kernel_generic::{
  LhsOutput, MICRO_KERNEL_H, MICRO_KERNEL_W, RhsTransposeOutput, WriteBatch, mul_micro_kernel,
};
#[cfg(has_sme)]
use crate::micro_kernel_sme::{
  LhsOutput, MICRO_KERNEL_H, MICRO_KERNEL_W, RhsTransposeOutput, ScopedSme, WriteBatch,
  mul_micro_kernel,
};
use crate::{
  array::ArrayDim,
  index::{
    Indexer,
    coord::{LogicalCoord, MemoryIndex},
    transpose::Transposed,
  },
  matrix::Matrix,
};

pub struct StripedIndexer<const STRIP_H: usize>;

impl<const STRIP_H: usize> StripedIndexer<STRIP_H> {
  pub const fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex {
    debug_assert!(coord.r <= dim.h);
    debug_assert!(coord.c < dim.w);
    debug_assert!(dim.h.is_multiple_of(STRIP_H));

    // Strips span the whole width of the matrix.
    let strip_sz = STRIP_H * dim.w;

    let strip_i = coord.r / STRIP_H;
    let strip_r = coord.r % STRIP_H;
    let strip_c = coord.c;

    MemoryIndex(strip_i * strip_sz + strip_c * STRIP_H + strip_r)
  }

  pub const fn to_logical(i: MemoryIndex, dim: ArrayDim) -> LogicalCoord {
    debug_assert!(i.0 < dim.w * dim.h);
    debug_assert!(dim.h.is_multiple_of(STRIP_H));

    let strip_sz = STRIP_H * dim.w;

    let strip_i = i.0 / strip_sz;
    let strip_r = i.0 % STRIP_H;
    let strip_c = (i.0 % strip_sz) / STRIP_H;

    let r = strip_i * STRIP_H + strip_r;
    let c = strip_c;

    LogicalCoord { r, c }
  }
}

impl<const STRIP_H: usize> Indexer for StripedIndexer<STRIP_H> {
  type Transposed = Transposed<Self>;

  fn to_raw(coord: LogicalCoord, dim: ArrayDim) -> MemoryIndex {
    Self::to_raw(coord, dim)
  }

  fn to_logical(i: MemoryIndex, dim: ArrayDim) -> LogicalCoord {
    Self::to_logical(i, dim)
  }
}

pub const MAT_MICRO_KERNEL_H: usize = MICRO_KERNEL_H;
pub const MAT_MICRO_KERNEL_W: usize = MICRO_KERNEL_W;

pub type LhsIndexer = StripedIndexer<MICRO_KERNEL_H>;
pub type TransposedRhsIndexer = StripedIndexer<MICRO_KERNEL_W>;
pub type RhsIndexer = Transposed<TransposedRhsIndexer>;

pub type LhsMatrix<const H: usize, const W: usize> = Matrix<H, W, LhsIndexer>;
pub type RhsMatrix<const H: usize, const W: usize> = Matrix<H, W, RhsIndexer>;
pub type TransposedLhsMatrix<const H: usize, const W: usize> = Matrix<H, W, Transposed<LhsIndexer>>;
pub type TransposedRhsMatrix<const H: usize, const W: usize> =
  Matrix<H, W, StripedIndexer<MICRO_KERNEL_W>>;

fn mul_l_r_impl<const H: usize, const K: usize, const W: usize, I: Indexer, Output: WriteBatch>(
  lhs: &LhsMatrix<H, K>,
  rhs: &RhsMatrix<K, W>,
  out: &mut Matrix<H, W, I>,
  batch_writer: Output,
) {
  debug_assert!(H.is_multiple_of(MICRO_KERNEL_H));
  debug_assert!(W.is_multiple_of(MICRO_KERNEL_W));

  debug_assert!(out.array().iter().all(|(_, &v)| v == 0.));

  let lhs_dim = ArrayDim { h: H, w: K };
  let rhs_dim = ArrayDim { h: K, w: W };
  let out_dim = ArrayDim { h: H, w: W };

  let out = out.array_mut().slice_mut().as_mut_ptr();

  #[cfg(has_sme)]
  let _scoped_sme = ScopedSme::new();

  for outer_r in (0..H).step_by(MICRO_KERNEL_H) {
    for outer_c in (0..W).step_by(MICRO_KERNEL_W) {
      let lhs_i = LhsIndexer::to_raw(LogicalCoord { r: outer_r, c: 0 }, lhs_dim);
      let rhs_i = RhsIndexer::to_raw(LogicalCoord { r: 0, c: outer_c }, rhs_dim);
      let out_i = I::to_raw(
        LogicalCoord {
          r: outer_r,
          c: outer_c,
        },
        out_dim,
      );

      mul_micro_kernel(
        &lhs.array().slice()[lhs_i.0..lhs_i.0 + K * MICRO_KERNEL_H],
        &rhs.array().slice()[rhs_i.0..rhs_i.0 + K * MICRO_KERNEL_W],
        unsafe { out.add(out_i.0) },
        K,
        batch_writer.clone(),
      );
    }
  }
}

pub fn mul_l_r_l<const H: usize, const K: usize, const W: usize>(
  lhs: &LhsMatrix<H, K>,
  rhs: &RhsMatrix<K, W>,
  out: &mut LhsMatrix<H, W>,
) {
  mul_l_r_impl(lhs, rhs, out, LhsOutput)
}

pub fn mul_l_r_rt<const H: usize, const K: usize, const W: usize>(
  lhs: &LhsMatrix<H, K>,
  rhs: &RhsMatrix<K, W>,
  out: &mut TransposedRhsMatrix<H, W>,
) {
  mul_l_r_impl(lhs, rhs, out, RhsTransposeOutput { row_width: W });
}

#[cfg(test)]
mod tests {
  use googletest::prelude::*;
  use rand::{SeedableRng, rngs::StdRng};
  use std::borrow::Borrow;

  use crate::{index::RowMajorIndex, test_util::random_matrix_pair};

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

  fn do_matmul_impl<
    const H: usize,
    const K: usize,
    const W: usize,
    I1: Indexer,
    I2: Indexer,
    I3: Indexer,
    MulFn: FnOnce(&Matrix<H, K, I1>, &Matrix<K, W, I2>) -> Matrix<H, W, I3>,
  >(
    seed: u64,
    mul_fn: MulFn,
  ) {
    let mut rng = StdRng::seed_from_u64(seed);

    let (lhs, lhs_expected) = random_matrix_pair::<H, K, _, _>(&mut rng);
    let (rhs, rhs_expected) = random_matrix_pair::<K, W, _, _>(&mut rng);

    let expected: Matrix<_, _, RowMajorIndex> = mul_naive(&lhs_expected, &rhs_expected);
    let p = mul_fn(&lhs, &rhs);

    expect_matrix_eq(p, expected);
  }

  fn do_matmul_l<const H: usize, const K: usize, const W: usize>(seed: u64) {
    do_matmul_impl(seed, Matrix::<H, K, _>::mul_l::<K>)
  }

  fn do_matmul_rt<const H: usize, const K: usize, const W: usize>(seed: u64) {
    do_matmul_impl(seed, Matrix::<H, K, _>::mul_rt::<K>)
  }

  #[cfg(not(has_sme))]
  #[gtest]
  fn test_mul_16_x_16() {
    do_matmul_l::<16, 16, 16>(0x10293847_abcdef01);
  }

  #[gtest]
  fn test_mul_32_x_32() {
    do_matmul_l::<32, 32, 32>(0x1234abcd_9876fedc);
  }

  #[gtest]
  fn test_mul_64_x_64() {
    do_matmul_l::<64, 64, 64>(0x12439409_85938939);
  }

  #[gtest]
  fn test_mul_64_x_128_x_128() {
    do_matmul_l::<64, 128, 128>(0xad0be00b_b87d8238);
  }

  #[gtest]
  fn test_mul_256_x_192_x_128() {
    do_matmul_l::<256, 192, 128>(0x19040290_93184019);
  }

  #[cfg(not(has_sme))]
  #[gtest]
  fn test_mul_rt_16_x_16() {
    do_matmul_rt::<16, 16, 16>(0x10293847_abcdef01);
  }

  #[gtest]
  fn test_mul_rt_32_x_32() {
    do_matmul_rt::<32, 32, 32>(0x1234abcd_9876fedc);
  }

  #[gtest]
  fn test_mul_rt_64_x_64() {
    do_matmul_rt::<64, 64, 64>(0x12439409_85938939);
  }

  #[gtest]
  fn test_mul_rt_64_x_128_x_128() {
    do_matmul_rt::<64, 128, 128>(0xad0be00b_b87d8238);
  }

  #[gtest]
  fn test_mul_rt_256_x_192_x_128() {
    do_matmul_rt::<256, 192, 128>(0x19040290_93184019);
  }
}
