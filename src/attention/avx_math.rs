use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
pub fn exp256_ps(mut x: __m256) -> __m256 {
  let one = _mm256_set1_ps(1.0);
  let half = _mm256_set1_ps(0.5);
  let exp_hi = _mm256_set1_ps(88.376_26);
  let exp_lo = _mm256_set1_ps(-88.376_26);

  let cephes_log2ef = _mm256_set1_ps(std::f32::consts::LOG2_E);
  let cephes_exp_c1 = _mm256_set1_ps(0.693_359_4);
  let cephes_exp_c2 = _mm256_set1_ps(-2.121_944_4e-4);

  let cephes_exp_p0 = _mm256_set1_ps(1.987_569_1e-4);
  let cephes_exp_p1 = _mm256_set1_ps(1.398_199_9e-3);
  let cephes_exp_p2 = _mm256_set1_ps(8.333_452e-3);
  let cephes_exp_p3 = _mm256_set1_ps(4.166_579_6e-2);
  let cephes_exp_p4 = _mm256_set1_ps(1.666_666_5e-1);
  let cephes_exp_p5 = _mm256_set1_ps(5e-1);

  let pi32_0x7f = _mm256_set1_epi32(0x7f);

  x = _mm256_min_ps(x, exp_hi);
  x = _mm256_max_ps(x, exp_lo);

  // Express exp(x) as exp(g + n * log(2))
  let mut fx = _mm256_mul_ps(x, cephes_log2ef);
  fx = _mm256_add_ps(fx, half);

  let tmp = _mm256_floor_ps(fx);

  // If tmp > fx, subtract 1
  let mut mask = _mm256_cmp_ps(tmp, fx, _CMP_GT_OS);
  mask = _mm256_and_ps(mask, one);
  fx = _mm256_sub_ps(tmp, mask);

  let tmp_c1 = _mm256_mul_ps(fx, cephes_exp_c1);
  let mut z = _mm256_mul_ps(fx, cephes_exp_c2);
  x = _mm256_sub_ps(x, tmp_c1);
  x = _mm256_sub_ps(x, z);

  z = _mm256_mul_ps(x, x);

  let mut y = cephes_exp_p0;
  y = _mm256_add_ps(_mm256_mul_ps(y, x), cephes_exp_p1);
  y = _mm256_add_ps(_mm256_mul_ps(y, x), cephes_exp_p2);
  y = _mm256_add_ps(_mm256_mul_ps(y, x), cephes_exp_p3);
  y = _mm256_add_ps(_mm256_mul_ps(y, x), cephes_exp_p4);
  y = _mm256_add_ps(_mm256_mul_ps(y, x), cephes_exp_p5);
  y = _mm256_mul_ps(y, z);
  y = _mm256_add_ps(y, x);
  y = _mm256_add_ps(y, one);

  // Build 2^n
  let mut imm0 = _mm256_cvttps_epi32(fx);
  imm0 = _mm256_add_epi32(imm0, pi32_0x7f);
  imm0 = _mm256_slli_epi32(imm0, 23);
  let pow2n = _mm256_castsi256_ps(imm0);

  _mm256_mul_ps(y, pow2n)
}

#[derive(Clone, Copy, Debug)]
pub struct SinCosResult {
  sin: __m256,
  cos: __m256,
}

/// Cephes-style routine to compute sin/cos.
#[target_feature(enable = "avx2")]
pub unsafe fn sincos256_ps(x: __m256) -> SinCosResult {
  let sign_bit_sin = x;
  // Take the absolute value
  let x = _mm256_and_ps(
    x,
    _mm256_castsi256_ps(_mm256_set1_epi32(!(0x80000000_u32 as i32))),
  );
  // Extract the sign bit (upper one)
  let sign_bit_sin = _mm256_and_ps(
    sign_bit_sin,
    _mm256_castsi256_ps(_mm256_set1_epi32(0x80000000_u32 as i32)),
  );

  // Scale by 4/Pi
  const FRAC_4PI: f32 = 4. / std::f32::consts::PI;
  let y = _mm256_mul_ps(x, _mm256_set1_ps(FRAC_4PI));

  /* store the integer part of y in imm2 */
  let imm2 = _mm256_cvttps_epi32(y);

  /* j=(j+1) & (~1) (see the cephes sources) */
  let imm2 = _mm256_add_epi32(imm2, _mm256_set1_epi32(1));
  let imm2 = _mm256_and_si256(imm2, _mm256_set1_epi32(!1_i32));

  let y = _mm256_cvtepi32_ps(imm2);
  let imm4 = imm2;

  /* get the swap sign flag for the sine */
  let imm0 = _mm256_and_si256(imm2, _mm256_set1_epi32(4));
  let imm0 = _mm256_slli_epi32(imm0, 29);
  //v8sf swap_sign_bit_sin = _mm256_castsi256_ps(imm0);

  /* get the polynom selection mask for the sine*/
  let imm2 = _mm256_and_si256(imm2, _mm256_set1_epi32(2));
  let imm2 = _mm256_cmpeq_epi32(imm2, _mm256_set1_epi32(0));

  let swap_sign_bit_sin: __m256 = _mm256_castsi256_ps(imm0);
  let poly_mask: __m256 = _mm256_castsi256_ps(imm2);

  /* The magic pass: "Extended precision modular arithmetic"
  x = ((x - y * DP1) - y * DP2) - y * DP3; */
  let xmm1 = _mm256_set1_ps(-0.785_156_25);
  let xmm2 = _mm256_set1_ps(-2.418_756_5e-4);
  let xmm3 = _mm256_set1_ps(-3.774_895e-8);
  let xmm1 = _mm256_mul_ps(y, xmm1);
  let xmm2 = _mm256_mul_ps(y, xmm2);
  let xmm3 = _mm256_mul_ps(y, xmm3);
  let x = _mm256_add_ps(x, xmm1);
  let x = _mm256_add_ps(x, xmm2);
  let x = _mm256_add_ps(x, xmm3);

  let imm4 = _mm256_sub_epi32(imm4, _mm256_set1_epi32(2));
  let imm4 = _mm256_andnot_si256(imm4, _mm256_set1_epi32(4));
  let imm4 = _mm256_slli_epi32(imm4, 29);

  let sign_bit_cos: __m256 = _mm256_castsi256_ps(imm4);

  let sign_bit_sin = _mm256_xor_ps(sign_bit_sin, swap_sign_bit_sin);

  /* Evaluate the first polynom  (0 <= x <= Pi/4) */
  let z: __m256 = _mm256_mul_ps(x, x);
  let y = _mm256_set1_ps(2.443_315_7e-5);

  let y = _mm256_mul_ps(y, z);
  let y = _mm256_add_ps(y, _mm256_set1_ps(-1.388_731_6e-3));
  let y = _mm256_mul_ps(y, z);
  let y = _mm256_add_ps(y, _mm256_set1_ps(4.166_664_6e-2));
  let y = _mm256_mul_ps(y, z);
  let y = _mm256_mul_ps(y, z);
  let tmp: __m256 = _mm256_mul_ps(z, _mm256_set1_ps(0.5));
  let y = _mm256_sub_ps(y, tmp);
  let y = _mm256_add_ps(y, _mm256_set1_ps(1.0));

  /* Evaluate the second polynom  (Pi/4 <= x <= 0) */
  let y2: __m256 = _mm256_set1_ps(-1.951_529_6e-4);
  let y2 = _mm256_mul_ps(y2, z);
  let y2 = _mm256_add_ps(y2, _mm256_set1_ps(8.332_161e-3));
  let y2 = _mm256_mul_ps(y2, z);
  let y2 = _mm256_add_ps(y2, _mm256_set1_ps(-1.666_665_5e-1));
  let y2 = _mm256_mul_ps(y2, z);
  let y2 = _mm256_mul_ps(y2, x);
  let y2 = _mm256_add_ps(y2, x);

  /* select the correct result from the two polynoms */
  let xmm3 = poly_mask;
  let ysin2: __m256 = _mm256_and_ps(xmm3, y2);
  let ysin1: __m256 = _mm256_andnot_ps(xmm3, y);
  let y2 = _mm256_sub_ps(y2, ysin2);
  let y = _mm256_sub_ps(y, ysin1);

  let xmm1 = _mm256_add_ps(ysin1, ysin2);
  let xmm2 = _mm256_add_ps(y, y2);

  /* update the sign */
  let sin = _mm256_xor_ps(xmm1, sign_bit_sin);
  let cos = _mm256_xor_ps(xmm2, sign_bit_cos);

  SinCosResult { sin, cos }
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;
  use itertools::Itertools;
  use rand::{RngExt, SeedableRng, rngs::StdRng};

  #[gtest]
  fn test_exp_ps() {
    let mut rng = StdRng::seed_from_u64(0x543890329410);

    let inputs = (0..8).map(|_| rng.random::<f32>()).collect_vec();
    let expected = inputs.iter().map(|v| v.exp()).collect_vec();

    let out = unsafe {
      let v = _mm256_setr_ps(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
      );
      let v = exp256_ps(v);

      let mut floats = [0.; 8];
      _mm256_storeu_ps(floats.as_mut_ptr(), v);
      floats.into_iter().collect_vec()
    };

    expect_that!(out, pointwise!(approx_eq, expected));
  }

  #[gtest]
  fn test_sincos_ps() {
    let mut rng = StdRng::seed_from_u64(0x9049310859519);

    let inputs = (0..8).map(|_| rng.random::<f32>()).collect_vec();
    let expected = inputs.iter().map(|v| (v.sin(), v.cos())).collect_vec();

    let out = unsafe {
      let v = _mm256_setr_ps(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], inputs[7],
      );
      let res = sincos256_ps(v);

      let mut sin = [0.; 8];
      let mut cos = [0.; 8];
      _mm256_storeu_ps(sin.as_mut_ptr(), res.sin);
      _mm256_storeu_ps(cos.as_mut_ptr(), res.cos);
      sin.into_iter().zip(cos).collect_vec()
    };

    expect_that!(
      out,
      pointwise!(|(sin, cos)| (approx_eq(sin), approx_eq(cos)), expected)
    );
  }
}
