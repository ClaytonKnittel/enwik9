use matmul::{index::coord::LogicalCoord, mul::LhsMatrix};

#[cfg(target_feature = "fma")]
mod x86_64 {
  use super::*;
  use crate::attention::avx_math::exp256_ps;
  use matmul::mul::MAT_MICRO_KERNEL_H;
  use std::arch::x86_64::*;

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
