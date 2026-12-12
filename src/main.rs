use std::{
  fs::File,
  io::{BufReader, BufWriter, Read, Write},
  process::exit,
};

use arithmetic_coder::ArithmeticCoder;
use enwik9::{
  bit_stream::BitStreamWriter,
  iter_bits::IterBits,
  metadata::Metadata,
  simple_predictor::{
    byte_distribution::ByteDistribution, byte_token::ByteToken, model::BytePredictionModel,
  },
};
use peekread::BufPeekReader;

enum Mode {
  Compress,
  Decompress,
}

struct Args {
  mode: Mode,
  input: String,
  output: String,
}

fn usage() -> ! {
  eprintln!("Usage: --(de)?compress <input_file> <output_file>");
  exit(-1);
}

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

fn main() {
  let args = parse_args();

  let reader = BufReader::new(File::open(args.input).unwrap());
  let mut writer = BufWriter::new(File::create(args.output).unwrap());

  let mut model = BytePredictionModel::new(ByteDistribution::from_slice([1; ByteToken::N_VALUES]));
  match args.mode {
    Mode::Compress => {
      // let mut reader = BufPeekReader::new(reader);
      // let metadata = Metadata::parse(&mut reader);

      // println!("Metadata:\n{metadata:?}");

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
