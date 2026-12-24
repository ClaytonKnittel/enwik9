use cknittel_util::array_slice_of::ArraySliceOf;

pub const MICRO_KERNEL_W: usize = 4;
pub const MICRO_KERNEL_H: usize = 4;

pub trait WriteBatch: Clone {
  unsafe fn write(&self, acc: Accumulator, out_ptr: *mut f32);
}

#[derive(Clone)]
pub struct LhsOutput;
impl WriteBatch for LhsOutput {
  unsafe fn write(&self, acc: Accumulator, out_ptr: *mut f32) {
    for (i, v) in acc.outputs.iter().enumerate() {
      unsafe { *out_ptr.add(i) += v };
    }
  }
}

#[derive(Clone)]
pub struct RhsTransposeOutput {
  #[allow(dead_code)]
  pub row_width: usize,
}
impl WriteBatch for RhsTransposeOutput {
  unsafe fn write(&self, acc: Accumulator, out_ptr: *mut f32) {
    unsafe { LhsOutput {}.write(acc, out_ptr) };
  }
}

pub struct Accumulator {
  outputs: [f32; Self::N_OUTPUTS],
}

impl Accumulator {
  const N_OUTPUTS: usize = MICRO_KERNEL_H * MICRO_KERNEL_W;

  fn new() -> Self {
    Self {
      outputs: [0.; Self::N_OUTPUTS],
    }
  }

  fn add(&mut self, lhs: [f32; MICRO_KERNEL_H], rhs: [f32; MICRO_KERNEL_W]) {
    for c in 0..MICRO_KERNEL_W {
      for r in 0..MICRO_KERNEL_H {
        self.outputs[c * MICRO_KERNEL_H + r] += lhs[r] * rhs[c];
      }
    }
  }
}

pub fn mul_micro_kernel<Output: WriteBatch>(
  lhs: &[f32],
  rhs: &[f32],
  out: *mut f32,
  k_c: usize,
  batch_writer: Output,
) {
  let mut acc = Accumulator::new();
  for k in 0..k_c {
    acc.add(
      *lhs.slice_of::<MICRO_KERNEL_H>(k * MICRO_KERNEL_H),
      *rhs.slice_of::<MICRO_KERNEL_W>(k * MICRO_KERNEL_W),
    );
  }

  unsafe { batch_writer.write(acc, out) };
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;
  use rand::{rngs::StdRng, RngExt, SeedableRng};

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
    mul_micro_kernel(&lhs.0, &rhs.0, out.0.as_mut_ptr(), K, LhsOutput);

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
    mul_micro_kernel(
      &lhs.0,
      &rhs.0,
      out.0.as_mut_ptr(),
      K,
      RhsTransposeOutput {
        row_width: MICRO_KERNEL_W,
      },
    );

    let mut expected = FloatArray([0.; MICRO_KERNEL_H * MICRO_KERNEL_W]);
    mul_micro_kernel_naive_rhs_out(&lhs.0, &rhs.0, &mut expected.0, K);

    expect_that!(out.0, pointwise!(approx_eq, expected.0));
  }
}
