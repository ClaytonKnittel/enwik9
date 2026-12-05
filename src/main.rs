use std::{
  fs::File,
  io::{BufReader, BufWriter, Read, Write},
};

use enwik9::{
  arithmetic_coder::ArithmeticCoder,
  bit_stream::BitStreamWriter,
  distribution::{Distribution, Sample, SampleRange},
  fixed32::Fixed32,
  iter_bits::IterBits,
  prediction_model::PredictionModel,
  token::Token,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ByteToken {
  byte: u8,
}

impl ByteToken {
  const N_VALUES: usize = u8::MAX as usize + 1;

  fn from_byte(byte: u8) -> Self {
    Self { byte }
  }

  fn to_byte(self) -> u8 {
    self.byte
  }
}

impl Token for ByteToken {
  fn end() -> Self {
    Self { byte: b'\0' }
  }
}

#[derive(Clone)]
struct ByteDistribution {
  buffer: [usize; ByteToken::N_VALUES],
}

impl ByteDistribution {
  fn from_slice(distribution: [usize; ByteToken::N_VALUES]) -> Self {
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

impl Distribution for ByteDistribution {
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
    let v = self.buffer[token.byte as usize];
    let c = if token.byte > 0 {
      self.buffer[token.byte as usize - 1]
    } else {
      0
    };

    let c = Fixed32::frac(c as u64, self.total() as u64);
    let p = Fixed32::frac(v as u64, self.total() as u64) - c;
    SampleRange { c, p }
  }
}

#[derive(Clone)]
struct BytePredictionModel {
  distr: ByteDistribution,
}

impl PredictionModel for BytePredictionModel {
  type Token = ByteToken;
  type Distribution = ByteDistribution;

  fn predict_next(&self) -> Self::Distribution {
    self.distr.clone()
  }
}

enum Mode {
  Compress,
  Decompress,
}

struct Args {
  mode: Mode,
  input: String,
  output: String,
}

#[cfg(not(minsize))]
fn usage() -> ! {
  use std::process::exit;
  eprintln!("Usage: --(de)?compress <input_file> <output_file>");
  exit(-1);
}

#[cfg(not(minsize))]
fn parse_args() -> Args {
  use itertools::Itertools;

  let args = std::env::args().collect_vec();
  if args.len() != 4 {
    usage();
  }

  if args[1] != "--compress" && args[1] != "--decompress" {
    usage();
  }

  Args {
    mode: if args[1] == "--compress" {
      Mode::Compress
    } else {
      Mode::Decompress
    },
    input: args[2].clone(),
    output: args[3].clone(),
  }
}

#[cfg(minsize)]
fn parse_args() -> Args {
  let mut args = std::env::args();
  args.next();
  let mode = args.next().unwrap();
  Args {
    mode: if mode == "--compress" {
      Mode::Compress
    } else {
      Mode::Decompress
    },
    input: args.next().unwrap(),
    output: args.next().unwrap(),
  }
}

fn main() {
  let args = parse_args();

  let reader = BufReader::new(File::open(args.input).unwrap());
  let mut writer = BufWriter::new(File::create(args.output).unwrap());

  let mut model = BytePredictionModel {
    distr: ByteDistribution::from_slice([1; ByteToken::N_VALUES]),
  };
  match args.mode {
    Mode::Compress => {
      let tokens = reader.bytes().map(Result::unwrap).map(ByteToken::from_byte);
      let output_bits = model.encode(tokens);

      let mut writer = BitStreamWriter::new(writer);

      for bit in output_bits {
        writer.put_bit(bit);
      }
    }
    Mode::Decompress => {
      let bit_stream = reader.bytes().flat_map(|b| b.unwrap().iter_bits());
      let tokens = model.decode(bit_stream);
      for token in tokens {
        writer.write_all(&token.to_byte().to_le_bytes()).unwrap();
      }
    }
  }
}
