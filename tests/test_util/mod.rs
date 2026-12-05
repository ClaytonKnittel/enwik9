use std::fmt::Debug;

use enum_table::{EnumTable, Enumerable};
use enwik9::{
  arithmetic_coder::ArithmeticCoder,
  distribution::{CumulativeSample, Distribution, Sample, SampleRange},
  fixed32::Fixed32,
  prediction_model::PredictionModel,
  token::Token,
};
use googletest::prelude::*;
use itertools::Itertools;

fn expect_roundtrip_impl<M, F>(tokens: impl IntoIterator<Item = M::Token>, mut create_model_fn: F)
where
  M: PredictionModel,
  M::Token: Debug,
  F: FnMut() -> M,
{
  let tokens = tokens.into_iter().collect_vec();

  let mut encoder = create_model_fn();
  let encoding = encoder.encode(tokens.iter().cloned());

  let mut decoder = create_model_fn();
  let decoded = decoder.decode(encoding).collect_vec();

  expect_that!(decoded, container_eq(tokens));
}

pub fn expect_roundtrip<M>(tokens: impl IntoIterator<Item = M::Token>)
where
  M: PredictionModel + Default,
  M::Token: Debug,
{
  expect_roundtrip_impl(tokens, M::default);
}

pub fn expect_roundtrip_with_prototype<M>(tokens: impl IntoIterator<Item = M::Token>, model: &M)
where
  M: PredictionModel + Clone,
  M::Token: Debug,
{
  expect_roundtrip_impl(tokens, || model.clone());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Enumerable)]
pub enum ABToken {
  A,
  B,
  End,
}

impl ABToken {
  pub fn from_str(input: &str) -> impl Iterator<Item = Self> {
    input.chars().map(|c| match c {
      'a' => ABToken::A,
      'b' => ABToken::B,
      _ => panic!("Unexpected symbol in ABToken input string"),
    })
  }
}

impl Token for ABToken {
  fn end() -> Self {
    Self::End
  }
}

pub struct ABDistribution {
  buckets: EnumTable<ABToken, Fixed32, { ABToken::COUNT }>,
}

impl ABDistribution {
  pub fn new(table: EnumTable<ABToken, Fixed32, { ABToken::COUNT }>) -> Self {
    let mut c = Fixed32::zero();
    let res = Self {
      buckets: table.map(|_, p| {
        let v = p + c;
        c += p;
        v
      }),
    };
    debug_assert_eq!(c, Fixed32::one());
    res
  }
}

impl Distribution for ABDistribution {
  type Token = ABToken;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<ABToken>> {
    self
      .buckets
      .iter()
      .scan(Fixed32::zero(), |c, (&token, &v)| {
        let p = v - *c;
        *c = v;
        Some(Sample { token, p })
      })
  }

  fn p(&self, token: ABToken) -> CumulativeSample<ABToken> {
    let v = self.buckets[token];
    let i = token.variant_index();

    let (c, p) = if i == 0 {
      (Fixed32::zero(), v)
    } else {
      let c = self.buckets[ABToken::VARIANTS[i - 1]];
      (c, v - c)
    };

    CumulativeSample {
      token,
      range: SampleRange { c, p },
    }
  }
}

#[derive(Default)]
pub struct UniformPredictionModel {}

impl PredictionModel for UniformPredictionModel {
  type Token = ABToken;
  type Distribution = ABDistribution;

  fn predict_next(&self) -> Self::Distribution {
    ABDistribution::new(EnumTable::from_fn(|token| {
      let p = Fixed32::one() / 3;
      match token {
        ABToken::A => p,
        ABToken::B => p,
        ABToken::End => Fixed32::one() - 2 * p,
      }
    }))
  }
}

pub struct AFixedProbability {
  pub p_a: Fixed32,
  pub length: usize,
}

impl PredictionModel for AFixedProbability {
  type Token = ABToken;
  type Distribution = ABDistribution;

  fn predict_next(&self) -> Self::Distribution {
    // We can't have the very unlikely elements have actual zero probability,
    // in case we encounter them. 4e is large enough to survive rounding
    // errors.
    let mut table = EnumTable::from_elem(4 * Fixed32::epsilon());
    if self.length == 0 {
      table[ABToken::End] = Fixed32::one() - 8 * Fixed32::epsilon();
    } else {
      table[ABToken::A] = self.p_a;
      table[ABToken::B] = Fixed32::one() - self.p_a - 4 * Fixed32::epsilon();
    }

    ABDistribution::new(table)
  }

  fn advance(&mut self, _token: Self::Token) {
    self.length = self.length.saturating_sub(1);
  }
}
