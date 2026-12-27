use std::{
  collections::BTreeSet,
  fs::File,
  io::{BufReader, BufWriter, Read, Write},
  process::exit,
};

use arithmetic_coder::ArithmeticCoder;
use enwik9::{
  attention::attention_is_all_i_need, bit_stream::BitStreamWriter, byte_token::ByteToken,
  iter_bits::IterBits, parse_state::EnwikParseState,
};
use itertools::Itertools;
use safetensors::SafeTensors;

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
  let weights_bytes = std::fs::read("data/ckpt_00001999.safetensors").unwrap();
  let st = SafeTensors::deserialize(&weights_bytes).unwrap();

  // for (name, view) in st.tensors() {
  //   println!("{name}: {:?}", view.shape());
  // }

  attention_is_all_i_need(&st);

  let args = parse_args();

  let mut reader = BufReader::new(File::open(args.input).unwrap());
  {
    let mut chars = BTreeSet::new();
    let mut s = String::new();
    reader.read_to_string(&mut s).unwrap();
    for c in s.chars() {
      chars.insert(c);
    }
    for (i, c) in chars.iter().enumerate().take(128) {
      println!("{i}: {c:?}");
    }

    return;
  }
  let mut writer = BufWriter::new(File::create(args.output).unwrap());

  let mut model = EnwikParseState::new();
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
