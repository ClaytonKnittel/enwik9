use matmul::{index::coord::LogicalCoord, mul::LhsMatrix};

#[cfg(target_feature = "fma")]
mod x86_64 {
  use matmul::mul::MAT_MICRO_KERNEL_H;

  use super::*;
  use std::arch::x86_64::*;

  #[target_feature(enable = "avx2,fma")]
  fn exp256_ps(mut x: __m256) -> __m256 {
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

  #[allow(unsafe_op_in_unsafe_fn)]
  #[target_feature(enable = "fma")]
  pub unsafe fn softmax_avx<const H: usize, const W: usize>(
    mut m: LhsMatrix<H, W>,
  ) -> LhsMatrix<H, W> {
    debug_assert_eq!(MAT_MICRO_KERNEL_H, 2 * 8);
    debug_assert!(H.is_multiple_of(MAT_MICRO_KERNEL_H));
    let block_size = W * MAT_MICRO_KERNEL_H;

    let mut ptr = m.array_mut().slice_mut().as_mut_ptr();
    let end = ptr.add(H * W);

    while ptr != end {
      let mut max1 = _mm256_set1_ps(f32::NEG_INFINITY);
      let mut max2 = _mm256_set1_ps(f32::NEG_INFINITY);

      let block_begin = ptr;
      let block_end = ptr.add(block_size);
      while ptr != block_end {
        let c1 = _mm256_load_ps(ptr);
        let c2 = _mm256_load_ps(ptr.add(8));
        max1 = _mm256_max_ps(max1, c1);
        max2 = _mm256_max_ps(max2, c2);

        ptr = ptr.add(16);
      }

      let mut exp_sum1 = _mm256_setzero_ps();
      let mut exp_sum2 = _mm256_setzero_ps();
      ptr = block_begin;
      while ptr != block_end {
        let c1 = _mm256_load_ps(ptr);
        let c2 = _mm256_load_ps(ptr.add(8));
        let norm1 = _mm256_sub_ps(c1, max1);
        let norm2 = _mm256_sub_ps(c2, max2);
        let exp1 = exp256_ps(norm1);
        let exp2 = exp256_ps(norm2);

        _mm256_store_ps(ptr, exp1);
        _mm256_store_ps(ptr.add(8), exp2);
        exp_sum1 = _mm256_add_ps(exp_sum1, exp1);
        exp_sum2 = _mm256_add_ps(exp_sum2, exp2);

        ptr = ptr.add(16);
      }

      let exp_sum1 = _mm256_div_ps(_mm256_set1_ps(1.), exp_sum1);
      let exp_sum2 = _mm256_div_ps(_mm256_set1_ps(1.), exp_sum2);

      ptr = block_begin;
      while ptr != block_end {
        let c1 = _mm256_load_ps(ptr);
        let c2 = _mm256_load_ps(ptr.add(8));
        let norm1 = _mm256_mul_ps(c1, exp_sum1);
        let norm2 = _mm256_mul_ps(c2, exp_sum2);

        _mm256_store_ps(ptr, norm1);
        _mm256_store_ps(ptr.add(8), norm2);

        ptr = ptr.add(16);
      }
    }

    m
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
  }
}

#[allow(unused_mut)]
pub fn softmax<const H: usize, const W: usize>(mut m: LhsMatrix<H, W>) -> LhsMatrix<H, W> {
  #[cfg(target_feature = "fma")]
  return unsafe { x86_64::softmax_avx(m) };

  #[allow(unreachable_code)]
  for r in 0..H {
    let max = (0..W)
      .map(|c| m[LogicalCoord { r, c }])
      .max_by(|f1, f2| f1.total_cmp(f2))
      .unwrap();
    let sum_inv = 1.
      / (0..W)
        .map(|c| (m[LogicalCoord { r, c }] - max).exp())
        .sum::<f32>();
    for c in 0..W {
      let v = m[LogicalCoord { r, c }];
      m[LogicalCoord { r, c }] = (v - max).exp() * sum_inv;
    }
  }

  m
}

#[cfg(test)]
mod tests {
  use crate::attention::test_util::{expect_matrix_eq, random_matrix};

  use super::*;
  use googletest::prelude::*;
  use matmul::{index::Indexer, matrix::Matrix, mul::LhsMatrix};
  use rand::{SeedableRng, rngs::StdRng};

  pub fn softmax_naive<const H: usize, const W: usize, I: Indexer>(
    mut m: Matrix<H, W, I>,
  ) -> Matrix<H, W, I> {
    for r in 0..H {
      let max = (0..W)
        .map(|c| m[LogicalCoord { r, c }])
        .max_by(|f1, f2| f1.total_cmp(f2))
        .unwrap();
      let sum_inv = 1.
        / (0..W)
          .map(|c| (m[LogicalCoord { r, c }] - max).exp())
          .sum::<f32>();
      for c in 0..W {
        let v = m[LogicalCoord { r, c }];
        m[LogicalCoord { r, c }] = (v - max).exp() * sum_inv;
      }
    }

    m
  }

  #[gtest]
  fn test_softmax_32_x_256() {
    let mut rng = StdRng::seed_from_u64(0x123904939108593);
    for _ in 0..10 {
      let m: LhsMatrix<32, 256> = random_matrix(&mut rng);
      expect_matrix_eq(softmax(m.clone()), softmax_naive(m));
    }
  }
}
