use std::{hint::black_box, time::Duration};

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use enwik9::attention::{AttentionModel, config::CKPT_FILE};
use rand::{Rng, RngExt, distr::Alphanumeric};
use safetensors::SafeTensors;

fn random_string<R: Rng>(len: usize, rng: &mut R) -> String {
  let mut out = String::with_capacity(len);
  for _ in 0..len {
    out.push(rng.sample(Alphanumeric) as char);
  }
  out
}

fn bench_attn(c: &mut Criterion) {
  let mut rng = rand::rng();
  let mut group = c.benchmark_group("attn");

  group.throughput(Throughput::Elements(1));
  group.measurement_time(Duration::from_secs(20));

  let weights_bytes = std::fs::read(CKPT_FILE).unwrap();
  let st = SafeTensors::deserialize(&weights_bytes).unwrap();
  let model = AttentionModel::new(&st);

  group.bench_function("forward_pass", |b| {
    b.iter_batched(
      || random_string(32, &mut rng),
      |input| {
        let output = model.predict_next_tokens(&input);
        black_box(output);
      },
      BatchSize::LargeInput,
    );
  });
}

criterion_group!(benches, bench_attn);
criterion_main!(benches);
