use std::{arch::x86_64::*, hint::assert_unchecked};

use crate::avx_util::{F32_PER_YMM, split256_ps};

pub const MICRO_KERNEL_W: usize = 4;
pub const MICRO_KERNEL_H: usize = 16;

pub trait WriteBatch: Clone {
  unsafe fn write(&self, acc: Accumulator, out_ptr: *mut f32);
}

#[derive(Clone)]
pub struct LhsOutput;
impl WriteBatch for LhsOutput {
  #[target_feature(enable = "fma")]
  #[allow(unsafe_op_in_unsafe_fn)]
  unsafe fn write(&self, acc: Accumulator, out_ptr: *mut f32) {
    for (i, output) in acc.outputs.into_iter().enumerate() {
      _mm256_store_ps(out_ptr.add(i * F32_PER_YMM), output);
    }
  }
}

#[derive(Clone)]
pub struct RhsTransposeOutput {
  pub row_width: usize,
}
impl WriteBatch for RhsTransposeOutput {
  #[target_feature(enable = "fma")]
  #[allow(unsafe_op_in_unsafe_fn)]
  unsafe fn write(&self, acc: Accumulator, mut out_ptr: *mut f32) {
    let offset = self.row_width * MICRO_KERNEL_W;
    for i in (0..Accumulator::N_OUTPUTS).step_by(2) {
      let (l, h) = split256_ps(acc.outputs[i]);
      _mm_store_ps(out_ptr, l);
      _mm_store_ps(out_ptr.add(offset), h);

      let (l, h) = split256_ps(acc.outputs[i + 1]);
      _mm_store_ps(out_ptr.add(2 * offset), l);
      _mm_store_ps(out_ptr.add(3 * offset), h);

      out_ptr = out_ptr.add(MICRO_KERNEL_W);
    }
  }
}

pub struct Accumulator {
  outputs: [__m256; Self::N_OUTPUTS],
}

impl Accumulator {
  const N_OUTPUTS: usize = 8;

  #[target_feature(enable = "fma")]
  fn new() -> Self {
    Self {
      outputs: [_mm256_setzero_ps(); Self::N_OUTPUTS],
    }
  }

  #[target_feature(enable = "fma")]
  fn copy_128_256(v: __m128) -> __m256 {
    let v256 = _mm256_castps128_ps256(v);
    _mm256_insertf128_ps::<1>(v256, v)
  }

  #[target_feature(enable = "fma")]
  fn add_product_to_fma<const I: usize>(&mut self, lhs: __m256, rhs: __m256) {
    let out = self.outputs[I];
    self.outputs[I] = _mm256_fmadd_ps(lhs, rhs, out);
  }

  #[target_feature(enable = "fma")]
  fn add_product_to<const I: usize>(&mut self, lhs: __m256, rhs: __m256) {
    self.add_product_to_fma::<I>(lhs, rhs);
  }

  #[target_feature(enable = "fma")]
  fn add(&mut self, lhs_v1: __m256, lhs_v2: __m256, rhs_v: __m128) {
    let rhs_v = Self::copy_128_256(rhs_v);
    let r1 = _mm256_permute_ps::<0b00_00_00_00>(rhs_v);
    let r2 = _mm256_permute_ps::<0b01_01_01_01>(rhs_v);
    let r3 = _mm256_permute_ps::<0b10_10_10_10>(rhs_v);
    let r4 = _mm256_permute_ps::<0b11_11_11_11>(rhs_v);

    self.add_product_to::<0>(lhs_v1, r1);
    self.add_product_to::<1>(lhs_v2, r1);
    self.add_product_to::<2>(lhs_v1, r2);
    self.add_product_to::<3>(lhs_v2, r2);
    self.add_product_to::<4>(lhs_v1, r3);
    self.add_product_to::<5>(lhs_v2, r3);
    self.add_product_to::<6>(lhs_v1, r4);
    self.add_product_to::<7>(lhs_v2, r4);
  }
}

#[target_feature(enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn mul_micro_kernel_row(acc: &mut Accumulator, lhs: *const f32, rhs: *const f32) {
  let lhs_v1 = _mm256_load_ps(lhs);
  let lhs_v2 = _mm256_load_ps(lhs.add(F32_PER_YMM));
  let rhs_v = _mm_load_ps(rhs);
  acc.add(lhs_v1, lhs_v2, rhs_v);
}

#[target_feature(enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn mul_micro_kernel_avx<Output: WriteBatch>(
  lhs: *const f32,
  rhs: *const f32,
  out: *mut f32,
  k_c: usize,
  batch_writer: Output,
) {
  assert_unchecked(k_c != 0);
  const UNROLL_N: usize = 8;
  debug_assert!(k_c.is_multiple_of(UNROLL_N));

  let mut acc = Accumulator::new();
  let mut k = 0;
  while k != k_c {
    macro_rules! mul_row {
      ($offset:expr) => {
        mul_micro_kernel_row(
          &mut acc,
          lhs.add((k + $offset) * MICRO_KERNEL_H),
          rhs.add((k + $offset) * MICRO_KERNEL_W),
        );
      };
    }

    mul_row!(0);
    mul_row!(1);
    mul_row!(2);
    mul_row!(3);
    mul_row!(4);
    mul_row!(5);
    mul_row!(6);
    mul_row!(7);

    k += UNROLL_N;
  }

  batch_writer.write(acc, out);
}

#[target_feature(enable = "fma")]
pub fn mul_micro_kernel<Output: WriteBatch>(
  lhs: &[f32],
  rhs: &[f32],
  out: *mut f32,
  k: usize,
  batch_writer: Output,
) {
  unsafe { mul_micro_kernel_avx(lhs.as_ptr(), rhs.as_ptr(), out, k, batch_writer) };
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;
  use rand::{RngExt, SeedableRng, rngs::StdRng};

  fn mul_micro_kernel_naive(lhs: &[f32], rhs: &[f32], out: &mut [f32], k_c: usize) {
    for r in 0..MICRO_KERNEL_H {
      for c in 0..MICRO_KERNEL_W {
        out[r + c * MICRO_KERNEL_H] += (0..k_c)
          .map(|k| {
            let l = lhs[r + k * MICRO_KERNEL_H];
            let r = rhs[c + k * MICRO_KERNEL_W];
            l * r
          })
          .sum::<f32>();
      }
    }
  }

  #[repr(align(32))]
  struct FloatArray<const N: usize>(pub [f32; N]);

  #[gtest]
  fn test_micro_kernel() {
    let mut rng = StdRng::seed_from_u64(0x10923874_abcdef45);
    const K: usize = 64;
    let lhs = FloatArray([(); MICRO_KERNEL_H * K].map(|_| rng.random::<f32>()));
    let rhs = FloatArray([(); MICRO_KERNEL_W * K].map(|_| rng.random::<f32>()));

    let mut out = FloatArray([0.; MICRO_KERNEL_H * MICRO_KERNEL_W]);
    unsafe { mul_micro_kernel(&lhs.0, &rhs.0, out.0.as_mut_ptr(), K, LhsOutput) };

    let mut expected = FloatArray([0.; MICRO_KERNEL_H * MICRO_KERNEL_W]);
    mul_micro_kernel_naive(&lhs.0, &rhs.0, &mut expected.0, K);

    expect_that!(out.0, pointwise!(approx_eq, expected.0));
  }

  fn mul_micro_kernel_naive_rhs_out(lhs: &[f32], rhs: &[f32], out: &mut [f32], k_c: usize) {
    for r in 0..MICRO_KERNEL_H {
      for c in 0..MICRO_KERNEL_W {
        let i = (r % MICRO_KERNEL_W)
          + c * MICRO_KERNEL_W
          + (r / MICRO_KERNEL_W) * MICRO_KERNEL_W * MICRO_KERNEL_W;
        out[i] += (0..k_c)
          .map(|k| {
            let l = lhs[r + k * MICRO_KERNEL_H];
            let r = rhs[c + k * MICRO_KERNEL_W];
            l * r
          })
          .sum::<f32>();
      }
    }
  }

  #[gtest]
  fn test_micro_kernel_rhs_out() {
    let mut rng = StdRng::seed_from_u64(0x10923874_abcdef45);
    const K: usize = 64;
    let lhs = FloatArray([(); MICRO_KERNEL_H * K].map(|_| rng.random::<f32>()));
    let rhs = FloatArray([(); MICRO_KERNEL_W * K].map(|_| rng.random::<f32>()));

    let mut out = FloatArray([0.; MICRO_KERNEL_H * MICRO_KERNEL_W]);
    unsafe {
      mul_micro_kernel(
        &lhs.0,
        &rhs.0,
        out.0.as_mut_ptr(),
        K,
        RhsTransposeOutput {
          row_width: MICRO_KERNEL_W,
        },
      )
    };

    let mut expected = FloatArray([0.; MICRO_KERNEL_H * MICRO_KERNEL_W]);
    mul_micro_kernel_naive_rhs_out(&lhs.0, &rhs.0, &mut expected.0, K);

    expect_that!(out.0, pointwise!(approx_eq, expected.0));
  }
}
