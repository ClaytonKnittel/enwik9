use std::hint::black_box;

use matmul::{matrix::Matrix, mul::RhsMatrix};

fn do_inference_pass() {
  const BATCH_SIZE: usize = 32;
  let input_batch = Matrix::new([[0.; 256]; BATCH_SIZE]);
  let w1 = RhsMatrix::new([[0.; 768]; 256]);
  let w2 = RhsMatrix::new([[0.; 768]; 256]);
  let w3 = RhsMatrix::new([[0.; 256]; 768]);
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
