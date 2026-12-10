use std::{arch::x86_64::*, hint::assert_unchecked};

pub const MICRO_KERNEL_W: usize = 16;
pub const MICRO_KERNEL_H: usize = 4;
pub const MICRO_KERNEL_OUT_SZ: usize = MICRO_KERNEL_H * MICRO_KERNEL_W;

const F32_PER_YMM: usize = 8;

struct Accumulator {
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
  fn add(&mut self, lhs_v: __m128, rhs_v1: __m256, rhs_v2: __m256) {
    let lhs_v = Self::copy_128_256(lhs_v);
    let l1 = _mm256_permute_ps::<0b00_00_00_00>(lhs_v);
    let l2 = _mm256_permute_ps::<0b01_01_01_01>(lhs_v);
    let l3 = _mm256_permute_ps::<0b10_10_10_10>(lhs_v);
    let l4 = _mm256_permute_ps::<0b11_11_11_11>(lhs_v);

    self.add_product_to::<0>(l1, rhs_v1);
    self.add_product_to::<1>(l1, rhs_v2);
    self.add_product_to::<2>(l2, rhs_v1);
    self.add_product_to::<3>(l2, rhs_v2);
    self.add_product_to::<4>(l3, rhs_v1);
    self.add_product_to::<5>(l3, rhs_v2);
    self.add_product_to::<6>(l4, rhs_v1);
    self.add_product_to::<7>(l4, rhs_v2);
  }

  #[target_feature(enable = "fma")]
  #[allow(unsafe_op_in_unsafe_fn)]
  unsafe fn write(self, out_ptr: *mut f32) {
    for (i, output) in self.outputs.into_iter().enumerate() {
      _mm256_store_ps(out_ptr.add(i * F32_PER_YMM), output);
    }
  }
}

#[target_feature(enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn mul_micro_kernel_row(acc: &mut Accumulator, lhs: *const f32, rhs: *const f32) {
  let lhs_v = _mm_load_ps(lhs);
  let rhs_v1 = _mm256_load_ps(rhs);
  let rhs_v2 = _mm256_load_ps(rhs.add(F32_PER_YMM));
  acc.add(lhs_v, rhs_v1, rhs_v2);
}

#[target_feature(enable = "fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn mul_micro_kernel_avx(
  lhs: *const f32,
  rhs: *const f32,
  out: &mut [f32; MICRO_KERNEL_OUT_SZ],
  k_c: usize,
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

  acc.write(out as *mut f32);
}

#[target_feature(enable = "fma")]
pub fn mul_micro_kernel(lhs: &[f32], rhs: &[f32], out: &mut [f32; MICRO_KERNEL_OUT_SZ], k: usize) {
  unsafe { mul_micro_kernel_avx(lhs.as_ptr(), rhs.as_ptr(), out, k) };
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;
  use rand::{RngExt, SeedableRng, rngs::StdRng};

  fn mul_micro_kernel_naive(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32; MICRO_KERNEL_OUT_SZ],
    k_c: usize,
  ) {
    for r in 0..MICRO_KERNEL_H {
      for c in 0..MICRO_KERNEL_W {
        out[r * MICRO_KERNEL_W + c] += (0..k_c)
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

    let mut out = FloatArray([0.; MICRO_KERNEL_OUT_SZ]);
    unsafe { mul_micro_kernel(&lhs.0, &rhs.0, &mut out.0, K) };

    let mut expected = FloatArray([0.; MICRO_KERNEL_OUT_SZ]);
    mul_micro_kernel_naive(&lhs.0, &rhs.0, &mut expected.0, K);

    expect_that!(out.0, pointwise!(approx_eq, expected.0));
  }
}
