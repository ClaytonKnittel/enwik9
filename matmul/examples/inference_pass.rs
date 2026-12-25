use std::hint::black_box;

use matmul::mul::{LhsMatrix, RhsMatrix};

fn do_inference_pass() {
  const BATCH_SIZE: usize = 32;
  let input_batch = LhsMatrix::<BATCH_SIZE, 256>::zero();
  let w1 = RhsMatrix::<256, 768>::zero();
  let w2 = RhsMatrix::<256, 768>::zero();
  let w3 = RhsMatrix::<768, 256>::zero();
  black_box((&input_batch, &w1, &w2, &w3));

  let x1 = &input_batch * &w1;
  let mut x2 = &input_batch * &w2;
  x2.apply_silu();
  x2.element_wise_mul(&x1);

  let result = x2 * w3;
  black_box(result);
}

fn main() {
  do_inference_pass();
}
