use std::{hint::black_box, time::Duration};

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use matmul::{index::Indexer, matrix::Matrix, mul::RhsIndexer};
use rand::{Rng, RngExt};

fn random_matrix<const H: usize, const W: usize, I: Indexer, R: Rng>(
  rng: &mut R,
) -> Matrix<H, W, I> {
  Matrix::from_fn(|_| rng.random::<f32>())
}

fn bench_inference(c: &mut Criterion) {
  let mut rng = rand::rng();
  let mut group = c.benchmark_group("inference");

  group.throughput(Throughput::Elements(1));
  group.measurement_time(Duration::from_secs(10));

  group.bench_function("batch32", |b| {
    b.iter_batched_ref(
      || {
        (
          random_matrix::<32, 256, _, _>(&mut rng),
          random_matrix::<256, 768, RhsIndexer, _>(&mut rng),
          random_matrix::<256, 768, RhsIndexer, _>(&mut rng),
          random_matrix::<768, 256, RhsIndexer, _>(&mut rng),
        )
      },
      |(input_batch, w1, w2, w3)| {
        let x1 = &*input_batch * &*w1;
        let mut x2 = input_batch * w2;
        x2.apply_silu();
        x2.element_wise_mul(&x1);

        let result = &x2 * &*w3;
        black_box(result);
      },
      BatchSize::LargeInput,
    );
  });

  group.bench_function("attention_p1", |b| {
    b.iter_batched_ref(
      || {
        (
          random_matrix::<32, 256, _, _>(&mut rng),
          random_matrix::<256, 256, RhsIndexer, _>(&mut rng),
          random_matrix::<256, 256, RhsIndexer, _>(&mut rng),
          random_matrix::<256, 256, RhsIndexer, _>(&mut rng),
        )
      },
      |(input_batch, wq, wk, wv)| {
        let q = input_batch.mul_l(wq);
        let k = input_batch.mul_rt(wk);
        let v = input_batch.mul_l(wv);

        let k = k.transpose();
        let c = q * k;

        black_box((c, v));
      },
      BatchSize::LargeInput,
    );
  });
}

criterion_group!(benches, bench_inference);
criterion_main!(benches);
