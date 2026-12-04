use cknittel_util::debug_assert_ge;
use enum_table::{EnumTable, Enumerable};
use enwik9::{
  arithmetic_coder::ArithmeticCoder,
  distribution::{CumulativeSample, Distribution, Sample, SampleRange},
  fixed32::Fixed32,
  prediction_model::PredictionModel,
  token::Token,
};
use googletest::prelude::*;

#[derive(Clone, Copy, PartialEq, Eq, Enumerable)]
enum ABToken {
  A,
  B,
  End,
}

impl ABToken {
  fn from_str(input: &str) -> impl Iterator<Item = Self> {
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

struct ABDistribution {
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
    self.buckets.iter().map(|(&token, &p)| Sample { token, p })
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

struct UniformPredictionModel {}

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

struct AVeryLikely {
  p_a: Fixed32,
  length: usize,
}

impl PredictionModel for AVeryLikely {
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

fn encoding_to_str(encoding: impl Iterator<Item = bool>) -> String {
  String::from_iter(encoding.map(|b| if b { '1' } else { '0' }))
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
  const NUM_A: usize = 21;
  // We can have 21 'a' characters and still only output a single bit.
  debug_assert_ge!((31f64 / 32.).powi(NUM_A as i32), 0.5);

  let mut model = AVeryLikely {
    p_a: Fixed32::one() / 32 * 31,
    length: NUM_A,
  };
  let input = String::from_iter(std::iter::once('a').cycle().take(NUM_A));
  expect_eq!(
    encoding_to_str(model.encode(ABToken::from_str(&input))),
    "01"
  );
}
