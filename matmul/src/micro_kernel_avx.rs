use std::arch::x86_64::{
  __m256, _mm_add_ps, _mm_load_ps, _mm_store_ps, _mm256_add_ps, _mm256_castps256_ps128,
  _mm256_extractf128_ps, _mm256_hadd_ps, _mm256_load_ps, _mm256_mul_ps,
};

use cknittel_util::{array_enumerate_map::ArrayEnumerateMap, array_slice_of::ArraySliceOf};

pub const MICRO_KERNEL_W: usize = 16;
pub const MICRO_KERNEL_H: usize = 4;
pub const MICRO_KERNEL_SZ: usize = MICRO_KERNEL_H * MICRO_KERNEL_W;
pub const MICRO_KERNEL_SZ_FOR_OUT: usize = MICRO_KERNEL_SZ - (MICRO_KERNEL_W - MICRO_KERNEL_H);

const F32_PER_YMM: usize = 8;

#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn partial_dot_prod(lhs: &[f32; MICRO_KERNEL_W], rhs: &[f32; MICRO_KERNEL_W]) -> __m256 {
  let lhs_ptr = lhs as *const f32;
  let rhs_ptr = rhs as *const f32;

  let l1 = _mm256_load_ps(lhs_ptr);
  let l2 = _mm256_load_ps(lhs_ptr.add(F32_PER_YMM));
  let r1 = _mm256_load_ps(rhs_ptr);
  let r2 = _mm256_load_ps(rhs_ptr.add(F32_PER_YMM));

  let p1 = _mm256_mul_ps(l1, r1);
  let p2 = _mm256_mul_ps(l2, r2);

  _mm256_add_ps(p1, p2)
}

#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn mul_micro_kernel_avx(
  lhs: &[f32; MICRO_KERNEL_SZ],
  rhs: &[f32; MICRO_KERNEL_SZ],
  out: &mut [f32; MICRO_KERNEL_SZ_FOR_OUT],
) {
  let out_ptr = out as *mut f32;

  for row in 0..MICRO_KERNEL_H {
    let partial_dot_prods = [(); MICRO_KERNEL_H].enumerate_map(|i, _| {
      partial_dot_prod(
        lhs.slice_of::<MICRO_KERNEL_W>(row * MICRO_KERNEL_W),
        rhs.slice_of::<MICRO_KERNEL_W>(i * MICRO_KERNEL_W),
      )
    });

    let r01 = _mm256_hadd_ps(partial_dot_prods[0], partial_dot_prods[1]);
    let r23 = _mm256_hadd_ps(partial_dot_prods[2], partial_dot_prods[3]);

    let row_pair_sums = _mm256_hadd_ps(r01, r23);
    let lo_row_sums = _mm256_castps256_ps128(row_pair_sums);
    let hi_row_sums = _mm256_extractf128_ps::<1>(row_pair_sums);

    let row_sums = _mm_add_ps(lo_row_sums, hi_row_sums);

    let out_ptr = out_ptr.add(row * MICRO_KERNEL_W);
    let out_vec = _mm_load_ps(out_ptr);
    let out_vec = _mm_add_ps(row_sums, out_vec);
    _mm_store_ps(out_ptr, out_vec);
  }
}

pub fn mul_micro_kernel(
  lhs: &[f32; MICRO_KERNEL_SZ],
  rhs: &[f32; MICRO_KERNEL_SZ],
  out: &mut [f32; MICRO_KERNEL_SZ_FOR_OUT],
) {
  unsafe { mul_micro_kernel_avx(lhs, rhs, out) };
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;
  use rand::{RngExt, SeedableRng, rngs::StdRng};

  fn mul_micro_kernel_naive(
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

  #[repr(align(32))]
  struct FloatArray<const N: usize>(pub [f32; N]);

  #[gtest]
  fn test_micro_kernel() {
    let mut rng = StdRng::seed_from_u64(0x10923874_abcdef45);
    let lhs = FloatArray([(); MICRO_KERNEL_SZ].map(|_| rng.random::<f32>()));
    let rhs = FloatArray([(); MICRO_KERNEL_SZ].map(|_| rng.random::<f32>()));

    let mut out = FloatArray([0.; MICRO_KERNEL_SZ_FOR_OUT]);
    mul_micro_kernel(&lhs.0, &rhs.0, &mut out.0);

    let mut expected = FloatArray([0.; MICRO_KERNEL_SZ_FOR_OUT]);
    mul_micro_kernel_naive(&lhs.0, &rhs.0, &mut expected.0);

    expect_that!(out.0, pointwise!(approx_eq, expected.0));
  }
}
