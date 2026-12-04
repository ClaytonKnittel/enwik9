use cknittel_util::debug_assert_ge;
use enwik9::{arithmetic_coder::ArithmeticCoder, fixed32::Fixed32};
use googletest::prelude::*;

use crate::test_util::{ABToken, AFixedProbability, UniformPredictionModel};
mod test_util;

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

  let mut model = AFixedProbability {
    p_a: Fixed32::one() / 32 * 31,
    length: NUM_A,
  };
  let input = String::from_iter(std::iter::once('a').cycle().take(NUM_A));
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
