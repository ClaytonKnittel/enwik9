use std::fmt::Debug;

use cknittel_util::debug_assert_ge;
use enwik9::{
  arithmetic_coder::ArithmeticCoder, fixed32::Fixed32, prediction_model::PredictionModel,
};
use googletest::prelude::*;
use itertools::Itertools;
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::test_util::{
  ABDistribution, ABToken, AFixedProbability, UniformPredictionModel, expect_roundtrip,
};
mod test_util;

fn encoding_to_str(encoding: impl Iterator<Item = bool>) -> String {
  String::from_iter(encoding.map(|b| if b { '1' } else { '0' }))
}

struct AVeryLikely {
  model: AFixedProbability,
}

impl AVeryLikely {
  const NUM_A: usize = 21;
}

impl Default for AVeryLikely {
  fn default() -> Self {
    // We can have 21 'a' characters and still only output a single bit.
    debug_assert_ge!((31f64 / 32.).powi(Self::NUM_A as i32), 0.5);
    Self {
      model: AFixedProbability {
        p_a: Fixed32::one() / 32 * 31,
        length: Self::NUM_A,
      },
    }
  }
}

impl PredictionModel for AVeryLikely {
  type Token = ABToken;
  type Distribution = ABDistribution;

  fn predict_next(&self) -> Self::Distribution {
    self.model.predict_next()
  }

  fn advance(&mut self, token: Self::Token) {
    self.model.advance(token);
  }
}

#[gtest]
fn test_encode_ab() {
  let mut model = UniformPredictionModel {};
  expect_eq!(
    encoding_to_str(model.encode(ABToken::from_str("ab"))),
    "00110"
  );
}

#[gtest]
fn test_a_very_likely() {
  let mut model = AVeryLikely::default();
  let input = String::from_iter(std::iter::once('a').cycle().take(AVeryLikely::NUM_A));
  expect_eq!(
    encoding_to_str(model.encode(ABToken::from_str(&input))),
    "01"
  );
}

#[gtest]
fn test_a_very_unlikely() {
  // With p(a) = 1/32, each 'a' character costs exactly 5 = log2(32) bits.
  let mut model = AFixedProbability {
    p_a: Fixed32::one() / 32,
    length: 2,
  };
  expect_eq!(
    encoding_to_str(model.encode(ABToken::from_str("aa"))),
    "00000000001"
  );
}

#[gtest]
fn test_roundtrip_ab() {
  expect_roundtrip::<UniformPredictionModel>(ABToken::from_str("ab"));
}

fn fuzz_model<M>(seed: u64)
where
  M: PredictionModel<Token = ABToken> + Default,
{
  let mut rng = StdRng::seed_from_u64(seed);

  for _ in 0..100 {
    let len = rng.random_range(0..1024);
    let input = (0..len).map(|_| {
      if rng.random_bool(0.5) {
        ABToken::A
      } else {
        ABToken::B
      }
    });

    expect_roundtrip::<M>(input);
  }
}

#[gtest]
fn test_roundtrip_ab_fuzz() {
  fuzz_model::<UniformPredictionModel>(0x30a0cf9398afb913);
}

#[gtest]
fn test_roundtrip_a_likely_fuzz() {
  fuzz_model::<AVeryLikely>(0xfc9bfddebc0d9d53);
}
