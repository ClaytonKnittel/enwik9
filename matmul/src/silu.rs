use core::arch::x86_64::*;

/// Fast 2^t for 8 packed f32 lanes (~1.9e-4 max relative error).
/// Clamps t to [-126.0, 126.0] to avoid subnormals and overflow.
#[target_feature(enable = "avx2,fma")]
unsafe fn exp2_fast_ps_avx2(t: __m256) -> __m256 {
  // TODO: do we need to clamp?
  let t = _mm256_max_ps(
    _mm256_set1_ps(-126.0),
    _mm256_min_ps(_mm256_set1_ps(126.0), t),
  );

  let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(t);
  let f = _mm256_sub_ps(t, k);

  // Degree-3 fit for 2^f on [-0.5, 0.5] (3 FMAs).
  let mut p = _mm256_set1_ps(0.055_875_536);
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.242_294_63));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.693_127_3));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.999_948_2));

  let ki = _mm256_cvtps_epi32(k);
  let exp_bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(ki, _mm256_set1_epi32(127)));
  _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits))
}

/// Fast logistic sigmoid: 1 / (1 + exp(-x))
#[target_feature(enable = "avx2,fma")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn sigmoid_fast_ps_avx2(x: __m256) -> __m256 {
  let neg_log2e = _mm256_set1_ps(-core::f32::consts::LOG2_E);
  let exp_neg_x = exp2_fast_ps_avx2(_mm256_mul_ps(x, neg_log2e));
  let denom = _mm256_add_ps(_mm256_set1_ps(1.0), exp_neg_x);
  _mm256_rcp_ps(denom)
}

/// Fast SiLU (Swish-1): x / (1 + exp(-x))
///
/// # Safety
/// Requires AVX2 / FMA
#[target_feature(enable = "avx2,fma")]
pub fn silu_fast_ps_avx2(x: __m256) -> __m256 {
  _mm256_mul_ps(x, unsafe { sigmoid_fast_ps_avx2(x) })
}

#[cfg(test)]
mod tests {
  use crate::{mul::LhsIndexer, test_util::random_matrix};

  use super::*;
  use googletest::prelude::*;
  use rand::{RngExt, SeedableRng, rngs::StdRng};

  const TOLERANCE: f32 = 1e-3;

  fn sigmoid_naive(v: f32) -> f32 {
    v / (1. + (-v).exp())
  }

  fn sigmoid_avx(v: f32) -> f32 {
    let v = unsafe { _mm256_set1_ps(v) };
    let r = unsafe { silu_fast_ps_avx2(v) };
    unsafe { _mm256_cvtss_f32(r) }
  }

  #[gtest]
  fn test_sigmoid() {
    let mut rng = StdRng::seed_from_u64(0x12933589015af);
    for _ in 0..100 {
      let v = rng.random();
      expect_near!(sigmoid_avx(v), sigmoid_naive(v), TOLERANCE);
    }
  }

  #[gtest]
  fn test_apply_silu() {
    let mut rng = StdRng::seed_from_u64(0x1899709a9bd);
    let mut m = random_matrix::<32, 16, LhsIndexer, _>(&mut rng);
    let mut clone = m.clone();

    unsafe { m.apply_avx(|v| silu_fast_ps_avx2(v)) };
    clone.apply(sigmoid_naive);

    for ((c, lhs), (_, rhs)) in m.iter().zip(clone.iter()) {
      assert_that!(lhs, near(rhs, TOLERANCE), "index {:?}", c);
    }
  }
}
