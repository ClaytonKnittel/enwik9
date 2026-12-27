use std::arch::asm;

const VL: usize = 16;
const VL_BYTES: usize = std::mem::size_of::<f32>() * VL;

pub const MICRO_KERNEL_W: usize = 32;
pub const MICRO_KERNEL_H: usize = 32;

pub struct ScopedSme {}

impl ScopedSme {
  pub fn new() -> Self {
    unsafe {
      std::arch::asm!(
        "smstart",
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
        out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _,
        out("p4") _, out("p5") _, out("p6") _, out("p7") _,
        out("p8") _, out("p9") _, out("p10") _, out("p11") _,
        out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        options(nostack));
    }
    Self {}
  }
}

impl Drop for ScopedSme {
  fn drop(&mut self) {
    unsafe {
      std::arch::asm!(
        "smstop",
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _,
        out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        out("p0") _, out("p1") _, out("p2") _, out("p3") _,
        out("p4") _, out("p5") _, out("p6") _, out("p7") _,
        out("p8") _, out("p9") _, out("p10") _, out("p11") _,
        out("p12") _, out("p13") _, out("p14") _, out("p15") _,
        options(nostack));
    }
  }
}

pub trait WriteBatch: Clone {
  unsafe fn write(&self, acc: Accumulator, out_ptr: *mut f32);
}

#[derive(Clone)]
pub struct LhsOutput;
impl WriteBatch for LhsOutput {
  #[allow(unsafe_op_in_unsafe_fn)]
  unsafe fn write(&self, _: Accumulator, out_ptr: *mut f32) {
    const HALF_OUT_KERNEL_BYTES: usize =
      std::mem::size_of::<f32>() * MICRO_KERNEL_H * MICRO_KERNEL_W / 2;
    asm!(
      "mov w12, #0",

      "1:",
      // Top-left tile
      "mov z0.s, p0/m, za0v.s[w12, 0]",
      "st1w {{z0.s}}, p0, [{out}]",

      // Bottom-left tile
      "mov z0.s, p0/m, za2v.s[w12, 0]",
      "add {tmp}, {out}, {bl_offset}",
      "st1w {{z0.s}}, p0, [{tmp}]",

      // Top-right tile
      "mov z0.s, p0/m, za1v.s[w12, 0]",
      "add {tmp}, {out}, {tr_offset}",
      "st1w {{z0.s}}, p0, [{tmp}]",

      // Bottom-right tile
      "mov z0.s, p0/m, za3v.s[w12, 0]",
      "add {tmp}, {out}, {br_offset}",
      "st1w {{z0.s}}, p0, [{tmp}]",

      "add {out}, {out}, {vl2_bytes}",
      "add w12, w12, #1",
      "cmp w12, {vl_elements}",
      "b.lt 1b",

      out = inout(reg) out_ptr => _,
      vl_elements = const 16,
      vl2_bytes = const 2 * VL_BYTES,
      bl_offset = const VL_BYTES,
      tr_offset = const HALF_OUT_KERNEL_BYTES,
      br_offset = const HALF_OUT_KERNEL_BYTES + VL_BYTES,
      tmp = out(reg) _,
      out("w12") _,
      out("z0") _,
      options(nostack),
    );
  }
}

#[derive(Clone)]
pub struct RhsTransposeOutput {
  #[allow(dead_code)]
  pub row_width: usize,
}
impl WriteBatch for RhsTransposeOutput {
  #[allow(unsafe_op_in_unsafe_fn)]
  unsafe fn write(&self, acc: Accumulator, out_ptr: *mut f32) {
    LhsOutput {}.write(acc, out_ptr);
  }
}

pub struct Accumulator;

#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn rdsvl() -> u64 {
  let mut vl_bytes;
  asm!(
    "rdsvl {vl_bytes}, #1",
    vl_bytes = out(reg) vl_bytes,
    options(pure, nomem, nostack, preserves_flags)
  );
  vl_bytes
}

#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn gemm_32x32_sme_fmopa_f32<Output: WriteBatch>(
  lhs: *const f32,
  rhs: *const f32,
  out: *mut f32,
  k: usize,
  batch_writer: Output,
) {
  debug_assert!(k > 0);
  debug_assert_eq!(rdsvl(), (VL * std::mem::size_of::<f32>()) as u64);

  asm!(
      "zero {{za}}",

      // Fill the whole control register.
      "ptrue p0.s",

      // Accumulate the outer produce into the `ZA` registers
      "1:",
      "ld1w {{z0.s}}, p0/z, [{lhs}]",
      "add {tmp}, {lhs}, {vl_bytes}",
      "ld1w {{z1.s}}, p0/z, [{tmp}]",

      "ld1w {{z2.s}}, p0/z, [{rhs}]",
      "add {tmp}, {rhs}, {vl_bytes}",
      "ld1w {{z3.s}}, p0/z, [{tmp}]",

      // 4 outer products -> za0.s..za3.s
      "fmopa za0.s, p0/m, p0/m, z0.s, z2.s",
      "fmopa za1.s, p0/m, p0/m, z0.s, z3.s",
      "fmopa za2.s, p0/m, p0/m, z1.s, z2.s",
      "fmopa za3.s, p0/m, p0/m, z1.s, z3.s",

      "add {lhs}, {lhs}, {vl2_bytes}",
      "add {rhs}, {rhs}, {vl2_bytes}",
      "subs {k}, {k}, #1",
      "b.ne 1b",

      lhs = inout(reg) lhs => _,
      rhs = inout(reg) rhs => _,
      k = inout(reg) k => _,
      vl_bytes = const VL_BYTES,
      vl2_bytes = const 2 * VL_BYTES,
      tmp = out(reg) _,
      out("p0") _,
      out("z0") _,
      out("z1") _,
      out("z2") _,
      out("z3") _,
      options(nostack),
  );

  batch_writer.write(Accumulator, out);
}

pub fn mul_micro_kernel<Output: WriteBatch>(
  lhs: &[f32],
  rhs: &[f32],
  out: *mut f32,
  k: usize,
  batch_writer: Output,
) {
  unsafe { gemm_32x32_sme_fmopa_f32(lhs.as_ptr(), rhs.as_ptr(), out, k, batch_writer) };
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
    {
      let _scope = ScopedSme::new();
      mul_micro_kernel(&lhs.0, &rhs.0, out.0.as_mut_ptr(), K, LhsOutput);
    }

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
    {
      let _scope = ScopedSme::new();
      mul_micro_kernel(
        &lhs.0,
        &rhs.0,
        out.0.as_mut_ptr(),
        K,
        RhsTransposeOutput {
          row_width: MICRO_KERNEL_W,
        },
      );
    }

    let mut expected = FloatArray([0.; MICRO_KERNEL_H * MICRO_KERNEL_W]);
    mul_micro_kernel_naive_rhs_out(&lhs.0, &rhs.0, &mut expected.0, K);

    expect_that!(out.0, pointwise!(approx_eq, expected.0));
  }
}
