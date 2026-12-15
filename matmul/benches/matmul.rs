use std::hint::black_box;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use matmul::{
  index::Indexer,
  matrix::Matrix,
  mul::{LhsIndexer, LhsMatrix, RhsMatrix},
  silu::silu_fast_ps_avx2,
};
use rand::{Rng, RngExt};

fn random_matrix<const H: usize, const W: usize, I: Indexer, R: Rng>(
  rng: &mut R,
) -> Matrix<H, W, I> {
  Matrix::from_fn(|_| rng.random::<f32>())
}

fn random_square_matrix_mul_pair<const W: usize, R: Rng>(
  rng: &mut R,
) -> (LhsMatrix<W, W>, RhsMatrix<W, W>) {
  (random_matrix(rng), random_matrix(rng))
}

fn bench_matmul(c: &mut Criterion) {
  let mut rng = rand::rng();
  let mut group = c.benchmark_group("matmul");

  group.throughput(Throughput::Elements(1));

  group.bench_function("16_x_16", |b| {
    b.iter_batched_ref(
      || random_square_matrix_mul_pair::<16, _>(&mut rng),
      |(lhs, rhs)| {
        let result = lhs * rhs;
        black_box(result);
      },
      BatchSize::SmallInput,
    );
  });

  group.bench_function("64_x_64", |b| {
    b.iter_batched_ref(
      || random_square_matrix_mul_pair::<64, _>(&mut rng),
      |(lhs, rhs)| {
        let result = lhs * rhs;
        black_box(result);
      },
      BatchSize::SmallInput,
    );
  });

  group.bench_function("256_x_256", |b| {
    b.iter_batched_ref(
      || random_square_matrix_mul_pair::<256, _>(&mut rng),
      |(lhs, rhs)| {
        let result = lhs * rhs;
        black_box(result);
      },
      BatchSize::SmallInput,
    );
  });

  group.bench_function("512_x_512", |b| {
    b.iter_batched_ref(
      || random_square_matrix_mul_pair::<512, _>(&mut rng),
      |(lhs, rhs)| {
        let result = lhs * rhs;
        black_box(result);
      },
      BatchSize::LargeInput,
    );
  });

  group.bench_function("1024_x_1024", |b| {
    b.iter_batched_ref(
      || random_square_matrix_mul_pair::<1024, _>(&mut rng),
      |(lhs, rhs)| {
        let result = lhs * rhs;
        black_box(result);
      },
      BatchSize::LargeInput,
    );
  });

  group.bench_function("256_x_192_x_256", |b| {
    b.iter_batched_ref(
      || {
        (
          random_matrix::<256, 192, _, _>(&mut rng),
          random_matrix::<192, 256, _, _>(&mut rng),
        )
      },
      |(lhs, rhs)| {
        let result = lhs * rhs;
        black_box(result);
      },
      BatchSize::SmallInput,
    );
  });
}

fn bench_silu(c: &mut Criterion) {
  let mut rng = rand::rng();
  let mut group = c.benchmark_group("silu");

  group.throughput(Throughput::Elements(1));

  group.bench_function("16_x_16", |b| {
    b.iter_batched_ref(
      || random_matrix::<16, 16, LhsIndexer, _>(&mut rng),
      |m| {
        unsafe { m.apply_avx(|v| silu_fast_ps_avx2(v)) };
        black_box(m);
      },
      BatchSize::SmallInput,
    );
  });

  group.bench_function("64_x_64", |b| {
    b.iter_batched_ref(
      || random_matrix::<64, 64, LhsIndexer, _>(&mut rng),
      |m| {
        unsafe { m.apply_avx(|v| silu_fast_ps_avx2(v)) };
        black_box(m);
      },
      BatchSize::SmallInput,
    );
  });

  group.bench_function("256_x_256", |b| {
    b.iter_batched_ref(
      || random_matrix::<256, 256, LhsIndexer, _>(&mut rng),
      |m| {
        unsafe { m.apply_avx(|v| silu_fast_ps_avx2(v)) };
        black_box(m);
      },
      BatchSize::SmallInput,
    );
  });
}

criterion_group!(benches, bench_matmul, bench_silu);
criterion_main!(benches);
