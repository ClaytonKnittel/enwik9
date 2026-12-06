use crate::{
  distribution::{Distribution, Sample, SampleRange},
  fixed32::Fixed32,
  simple_predictor::byte_token::ByteToken,
};

#[derive(Clone)]
pub struct ByteDistribution {
  buffer: [usize; ByteToken::N_VALUES],
}

impl ByteDistribution {
  pub fn from_slice(distribution: [usize; ByteToken::N_VALUES]) -> Self {
    let mut total = 0;
    Self {
      buffer: distribution.map(|p| {
        total += p;
        total
      }),
    }
  }

  fn total(&self) -> usize {
    self.buffer[ByteToken::N_VALUES - 1]
  }
}

impl Distribution for &ByteDistribution {
  type Token = ByteToken;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<ByteToken>> {
    self
      .buffer
      .iter()
      .enumerate()
      .scan(Fixed32::zero(), |c, (i, &count)| {
        let v = Fixed32::frac(count as u64, self.total() as u64);
        let p = v - *c;
        *c = v;
        Some(Sample {
          token: ByteToken::from_byte(i as u8),
          p,
        })
      })
  }

  fn p(&self, token: ByteToken) -> SampleRange {
    let b = token.to_byte() as usize;
    let v = self.buffer[b];
    let c = if b > 0 { self.buffer[b - 1] } else { 0 };

    let c = Fixed32::frac(c as u64, self.total() as u64);
    let p = Fixed32::frac(v as u64, self.total() as u64) - c;
    SampleRange { c, p }
  }
}
