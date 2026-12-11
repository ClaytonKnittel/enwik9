use arithmetic_coder::{
  distribution::{Distribution, Sample, SampleRange},
  fixed32::Fixed32,
};

use crate::simple_predictor::byte_token::ByteToken;

#[derive(Clone)]
pub struct ByteDistribution {
  buffer: [SampleRange; ByteToken::N_VALUES],
}

impl ByteDistribution {
  pub fn from_slice(distribution: [usize; ByteToken::N_VALUES]) -> Self {
    let total = distribution.iter().sum::<usize>() as u64;
    let mut running_total = 0;
    Self {
      buffer: distribution.map(|count| {
        let c = Fixed32::frac(running_total, total);
        let d = Fixed32::frac(running_total + count as u64, total);
        let res = SampleRange { c, p: d - c };
        running_total += count as u64;
        res
      }),
    }
  }
}

impl Distribution for &ByteDistribution {
  type Token = ByteToken;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<ByteToken>> {
    self.buffer.iter().enumerate().map(|(i, sample)| Sample {
      token: ByteToken::from_byte(i as u8),
      p: sample.p,
    })
  }

  fn p(&self, token: ByteToken) -> SampleRange {
    let b = token.to_byte() as usize;
    self.buffer[b].clone()
  }
}
