use enum_table::{EnumTable, Enumerable};
use enwik9::{
  distribution::{CumulativeSample, Distribution, Sample, SampleRange},
  fixed32::Fixed32,
  prediction_model::PredictionModel,
  token::Token,
};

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
    let mut table = EnumTable::from_elem(Fixed32::zero());
    if self.length == 0 {
      table[ABToken::End] = Fixed32::one();
    } else {
      table[ABToken::A] = self.p_a;
      table[ABToken::B] = Fixed32::one() - self.p_a;
    }

    ABDistribution::new(table)
  }

  fn advance(&mut self, _token: Self::Token) {
    self.length = self.length.saturating_sub(1);
  }
}
