use std::{
  fs::File,
  io::{BufReader, BufWriter, Read, Write, stdout},
  process::exit,
};

use arithmetic_coder::ArithmeticCoder;
use enwik9::{
  bit_stream::BitStreamWriter, byte_token::ByteToken, iter_bits::IterBits,
  parse_state::EnwikParseState,
};
use itertools::Itertools;
use rand::{RngExt, SeedableRng, rngs::StdRng};

enum Args {
  Compress { input: String, output: String },
  Decompress { input: String, output: String },
  Predict,
}

fn usage() -> ! {
  eprintln!("Usage: [--predict|--(de)?compress <input_file> <output_file>]");
  exit(-1);
}

fn parse_args() -> Args {
  let args = std::env::args().collect_vec();

  if args.len() == 2 && args[1] == "--predict" {
    return Args::Predict;
  }

  if args.len() != 4 {
    usage();
  }

  if args[1] != "--compress" && args[1] != "--decompress" {
    usage();
  }

  let input = args[2].clone();
  let output = args[3].clone();
  if args[1] == "--compress" {
    Args::Compress { input, output }
  } else {
    Args::Decompress { input, output }
  }
}

fn predict() {
  fn set_up_predictor<'a>(
    st: &safetensors::SafeTensors<'a>,
    input: &str,
  ) -> enwik9::attention::AttentionModelState<'a> {
    let mut model = enwik9::attention::AttentionModelState::new(st);
    for c in input.chars() {
      model.advance(c);
    }
    model
  }

  let mut rng = StdRng::seed_from_u64(0x8249067489175398);

  let weights_bytes = std::fs::read(enwik9::attention::config::CKPT_FILE).unwrap();
  let st = safetensors::SafeTensors::deserialize(&weights_bytes).unwrap();
  for (name, view) in st.tensors() {
    println!("{}: {:?}", name, view.shape());
  }

  let mut model = set_up_predictor(&st, r#"<text xml:space="preserve">"#);
  loop {
    let prediction = model.predict();
    let p = rng.random::<f32>();
    let token = prediction
      .iter()
      .scan(0., |s, (token, p)| {
        if *token as u32 > 0x7f {
          return None;
        }
        *s += p;
        Some((token, *s))
      })
      .take(100)
      .find_map(|(token, c)| (c > p).then_some(*token))
      .unwrap_or_else(|| prediction[0].0);
    model.advance(token);
    print!("{}", token);
    stdout().flush().unwrap();
    if token == '<' {
      println!();
      break;
    }
  }
}

fn main() {
  let args = parse_args();

  let (input, output, compress) = match args {
    Args::Compress { input, output } => (input, output, true),
    Args::Decompress { input, output } => (input, output, false),
    Args::Predict => {
      return predict();
    }
  };

  let reader = BufReader::new(File::open(input).unwrap());
  let mut writer = BufWriter::new(File::create(output).unwrap());

  let mut model = EnwikParseState::new();
  if compress {
    let tokens = reader.bytes().map(Result::unwrap).map(ByteToken::from_byte);
    let output_bits = model.encode(tokens);

    let mut writer = BitStreamWriter::new(writer);

    for bit in output_bits {
      writer.put_bit(bit);
    }
  } else {
    let bit_stream = reader.bytes().flat_map(|b| b.unwrap().iter_bits());
    let tokens = model.decode(bit_stream);
    for token in tokens {
      writer.write_all(&token.to_byte().to_le_bytes()).unwrap();
    }
  }
}
