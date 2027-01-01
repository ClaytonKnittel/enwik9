pub const CKPT_FILE: &str = "testdata/ckpt_00000999.safetensors";

pub const BATCH_SIZE: usize = 1;
pub const SEQ_LEN: usize = 32;
pub const EMBED_DIM: usize = 256;
pub const NUM_LAYERS: usize = 3;
pub const NUM_HEADS: usize = 4;
pub const HEAD_DIM: usize = 64;
pub const ATTN_DIM: usize = NUM_HEADS * HEAD_DIM;
pub const FF_DIM: usize = 1024;
pub const VOCAB_SIZE: usize = 10784;

pub const CHAR_MAP: [char; 128] = [
  '\0', '\t', '\n', ' ', '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', //
  '-', '.', '/', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', //
  '=', '>', '?', '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', //
  'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', '\\', //
  ']', '^', '_', '`', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', //
  'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', //
  '}', '~', '\u{81}', '\u{8d}', '\u{91}', '\u{92}', '\u{94}', '\u{97}', '\u{a0}', '¡', '¢', '£',
  '¤', '¥', '¦', '§', //
  '¨', '©', 'ª', '«', '¬', '\u{ad}', '®', '¯', '°', '±', '²', '³', '\u{b4}', 'µ', '\u{b6}', '·',
];

pub fn char_to_index(c: char) -> usize {
  CHAR_MAP
    .iter()
    .enumerate()
    .find_map(|(i, ch)| (*ch == c).then_some(i))
    .unwrap()
}
