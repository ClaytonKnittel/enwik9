use std::fmt::Debug;

use cknittel_util::debug_assert_le;
use enwik9::{
  distribution::{CumulativeSample, Distribution, Sample},
  fixed32::Fixed32,
  prediction_model::PredictionModel,
  token::Token,
};
use googletest::prelude::*;
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::test_util::expect_roundtrip_with_prototype;

mod test_util;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AsciiToken {
  byte: u8,
}

impl AsciiToken {
  const N_VALUES: usize = i8::MAX as usize + 1;

  fn from_byte(byte: u8) -> Self {
    debug_assert_le!(byte, i8::MAX as u8);
    Self { byte }
  }
}

impl Token for AsciiToken {
  fn end() -> Self {
    Self { byte: b'\0' }
  }
}

#[derive(Clone)]
struct AsciiDistribution {
  buffer: [usize; AsciiToken::N_VALUES],
}

impl AsciiDistribution {
  fn from_slice(distribution: [usize; AsciiToken::N_VALUES]) -> Self {
    let mut total = 0;
    Self {
      buffer: distribution.map(|p| {
        total += p;
        total
      }),
    }
  }

  fn total(&self) -> usize {
    self.buffer[AsciiToken::N_VALUES - 1]
  }
}

impl Distribution for AsciiDistribution {
  type Token = AsciiToken;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<AsciiToken>> {
    self
      .buffer
      .iter()
      .enumerate()
      .scan(Fixed32::zero(), |c, (i, &count)| {
        let v = Fixed32::frac(count as u64, self.total() as u64);
        let p = v - *c;
        *c = v;
        Some(Sample {
          token: AsciiToken::from_byte(i as u8),
          p,
        })
      })
  }

  fn p(&self, token: AsciiToken) -> CumulativeSample<AsciiToken> {
    let v = self.buffer[token.byte as usize];
    let c = if token.byte > 0 {
      self.buffer[token.byte as usize - 1]
    } else {
      0
    };

    let c = Fixed32::frac(c as u64, self.total() as u64);
    let p = Fixed32::frac(v as u64, self.total() as u64) - c;
    CumulativeSample {
      token,
      range: enwik9::distribution::SampleRange { c, p },
    }
  }
}

#[derive(Clone)]
struct AsciiPredictionModel {
  distr: AsciiDistribution,
}

impl PredictionModel for AsciiPredictionModel {
  type Token = AsciiToken;
  type Distribution = AsciiDistribution;

  fn predict_next(&self) -> Self::Distribution {
    self.distr.clone()
  }
}

fn fuzz_model<M>(seed: u64, model: &M)
where
  M: PredictionModel<Token = AsciiToken> + Clone,
{
  let mut rng = StdRng::seed_from_u64(seed);

  for _ in 0..100 {
    let len = rng.random_range(0..1024);
    let input =
      (0..len).map(|_| AsciiToken::from_byte(rng.random_range(1..AsciiToken::N_VALUES as u8)));

    expect_roundtrip_with_prototype(input, model);
  }
}

#[gtest]
fn test_uniform() {
  let model = AsciiPredictionModel {
    distr: AsciiDistribution::from_slice([1; AsciiToken::N_VALUES]),
  };
  fuzz_model(0x12345678abcdef08, &model);
}

#[gtest]
fn test_triangle_distr() {
  let mut acc = 0;
  let model = AsciiPredictionModel {
    distr: AsciiDistribution::from_slice([0; AsciiToken::N_VALUES].map(|_| {
      acc += 1;
      acc
    })),
  };
  fuzz_model(0xfedcba8765432108, &model);
}
