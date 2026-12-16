use std::arch::x86_64::*;

pub const F32_PER_YMM: usize = 8;

#[target_feature(enable = "fma")]
pub fn split256_ps(v: __m256) -> (__m128, __m128) {
  let l = _mm256_castps256_ps128(v);
  let h = _mm256_extractf128_ps::<1>(v);
  (l, h)
}
