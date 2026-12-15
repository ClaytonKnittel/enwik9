use arithmetic_coder::{
  distribution::{Distribution, Sample, SampleRange},
  fixed32::Fixed32,
};
use cknittel_util::array_enumerate_map::ArrayEnumerateMap;

use crate::byte_token::ByteToken;

#[derive(Clone)]
pub struct ByteDistribution {
  buffer: [SampleRange; ByteToken::N_VALUES],
}

impl ByteDistribution {
  pub const fn from_slice(distribution: [usize; ByteToken::N_VALUES]) -> Self {
    let mut total = 0;
    let mut i = 0;
    while i < ByteToken::N_VALUES {
      total += distribution[i] as u64;
      i += 1;
    }

    let mut buffer = [SampleRange {
      c: Fixed32::zero(),
      p: Fixed32::zero(),
    }; ByteToken::N_VALUES];
    let mut running_total = 0;
    i = 0;
    while i < ByteToken::N_VALUES {
      let count = distribution[i] as u64;
      let c = Fixed32::frac(running_total, total);
      let d = Fixed32::frac(running_total + count, total);
      buffer[i] = SampleRange { c, p: d.sub(c) };
      running_total += count;
      i += 1;
    }

    Self { buffer }
  }

  pub fn singleton(next_byte: u8) -> Self {
    let next_byte = next_byte as usize;
    Self {
      buffer: [(); ByteToken::N_VALUES].enumerate_map(|byte, _| {
        if byte < next_byte {
          SampleRange {
            c: Fixed32::zero(),
            p: Fixed32::zero(),
          }
        } else if byte == next_byte {
          SampleRange {
            c: Fixed32::zero(),
            p: Fixed32::one(),
          }
        } else {
          SampleRange {
            c: Fixed32::one(),
            p: Fixed32::zero(),
          }
        }
      }),
    }
  }

  pub fn from_options(bytes: &[u8]) -> Self {
    debug_assert!(bytes.is_sorted_by(|a, b| a < b));

    let mut i = 0;
    Self {
      buffer: [(); ByteToken::N_VALUES].enumerate_map(|byte, _| {
        if i == bytes.len() {
          return SampleRange {
            c: Fixed32::one(),
            p: Fixed32::zero(),
          };
        }

        let c = Fixed32::frac(i as u64, bytes.len() as u64);
        if byte == bytes[i] as usize {
          i += 1;
          SampleRange {
            c,
            p: Fixed32::frac(i as u64, bytes.len() as u64) - c,
          }
        } else {
          SampleRange {
            c,
            p: Fixed32::zero(),
          }
        }
      }),
    }
  }
}

impl Distribution for ByteDistribution {
  type Token = ByteToken;

  fn iter_impl(&self) -> impl Iterator<Item = Sample<ByteToken>> {
    self.buffer.iter().enumerate().map(|(i, sample)| Sample {
      token: ByteToken::from_byte(i as u8),
      p: sample.p,
    })
  }

  fn p(&self, token: ByteToken) -> SampleRange {
    let b = token.to_byte() as usize;
    self.buffer[b]
  }
}
