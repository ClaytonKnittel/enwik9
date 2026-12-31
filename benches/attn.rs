use std::{hint::black_box, time::Duration};

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use enwik9::attention::{AttentionModelState, config::CKPT_FILE};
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

  group.bench_function("forward_pass", |b| {
    b.iter_batched(
      || {
        let input = random_string(32, &mut rng);
        let mut model = AttentionModelState::new(&st);
        for c in input.chars() {
          model.advance(c);
        }
        model
      },
      |model| {
        let output = model.predict();
        black_box(output);
      },
      BatchSize::LargeInput,
    );
  });

  group.bench_function("auto_regressive_attn", |b| {
    b.iter_batched(
      || {
        let input = random_string(1, &mut rng);
        let mut model = AttentionModelState::new(&st);
        for c in input.chars() {
          model.advance(c);
        }
        model
      },
      |mut model| {
        for _ in 0..64 {
          let output = model.predict();
          model.advance(output[0].0);
          black_box(output);
        }
      },
      BatchSize::LargeInput,
    );
  });
}

criterion_group!(benches, bench_attn);
criterion_main!(benches);
