use std::hint::black_box;

use matmul::matrix::Matrix;

fn do_matmul<const H: usize, const K: usize, const W: usize>() {
  let mut lhs = Matrix::new([[0.; K]; H]);
  let mut rhs = Matrix::new([[0.; W]; K]);
  black_box(&mut lhs);
  black_box(&mut rhs);

  let p = lhs * rhs;
  black_box(p);
}

fn main() {
  do_matmul::<64, 64, 64>();
}
