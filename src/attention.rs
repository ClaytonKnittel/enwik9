use cknittel_util::array_enumerate_map::ArrayEnumerateMap;
use itertools::Itertools;
use matmul::{
  index::{Indexer, coord::LogicalCoord},
  matrix::Matrix,
  mul::{LhsMatrix, RhsMatrix, TransposedRhsMatrix},
};
use safetensors::SafeTensors;

pub const CKPT_FILE: &str = "testdata/ckpt_00001999.safetensors";

const BATCH_SIZE: usize = 1;
const SEQ_LEN: usize = 32;
const EMBED_DIM: usize = 256;
const NUM_LAYERS: usize = 3;
const NUM_HEADS: usize = 4;
const HEAD_DIM: usize = 64;
const ATTN_DIM: usize = NUM_HEADS * HEAD_DIM;
const FF_DIM: usize = 1024;
const VOCAB_SIZE: usize = 10784;

const CHAR_MAP: [char; 128] = [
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

fn char_to_index(c: char) -> usize {
  CHAR_MAP
    .iter()
    .enumerate()
    .find_map(|(i, ch)| (*ch == c).then_some(i))
    .unwrap()
}

fn load_as_f32_array<'a>(st: &SafeTensors<'a>, name: &str) -> &'a [f32] {
  let bytes = st.tensor(name).unwrap();
  assert_eq!(bytes.data().len() % 4, 0);
  let (prefix, v, suffux) = unsafe { bytes.data().align_to::<f32>() };
  assert_eq!(prefix.len(), 0);
  assert_eq!(suffux.len(), 0);
  v
}

fn rope<I: Indexer>(m: &Matrix<SEQ_LEN, HEAD_DIM, I>) -> Matrix<SEQ_LEN, HEAD_DIM, I> {
  Matrix::from_fn(|coord| {
    const BASE: f32 = 10_000.;
    let output_x = coord.c < (HEAD_DIM / 2);
    let pair_index = coord.c % (HEAD_DIM / 2);

    let x = m[LogicalCoord {
      r: coord.r,
      c: pair_index,
    }];
    let y = m[LogicalCoord {
      r: coord.r,
      c: pair_index + HEAD_DIM / 2,
    }];

    let theta = coord.r as f32 * BASE.powf(-2. * pair_index as f32 / HEAD_DIM as f32);
    let sin = theta.sin();
    let cos = theta.cos();

    if output_x {
      x * cos - y * sin
    } else {
      x * sin + y * cos
    }
  })
}

fn softmax<const H: usize, const W: usize, I: Indexer>(mut m: Matrix<H, W, I>) -> Matrix<H, W, I> {
  for r in 0..H {
    let max = (0..W)
      .map(|c| m[LogicalCoord { r, c }])
      .max_by(|f1, f2| f1.total_cmp(f2))
      .unwrap();
    let sum_inv = 1.
      / (0..W)
        .map(|c| (m[LogicalCoord { r, c }] - max).exp())
        .sum::<f32>();
    for c in 0..W {
      let v = m[LogicalCoord { r, c }];
      m[LogicalCoord { r, c }] = (v - max).exp() * sum_inv;
    }
  }

  m
}

struct Normalizer<'a> {
  beta: &'a [f32],
  gamma: &'a [f32],
}

impl<'a> Normalizer<'a> {
  fn new(st: &SafeTensors<'a>, name_prefix: &str) -> Self {
    let beta = load_as_f32_array(st, &format!("{name_prefix}.beta"));
    let gamma = load_as_f32_array(st, &format!("{name_prefix}.gamma"));
    Self { beta, gamma }
  }

  fn layer_norm<const BATCH: usize, I: Indexer>(&self, m: &mut Matrix<BATCH, EMBED_DIM, I>) {
    for r in 0..BATCH {
      let mean = (0..EMBED_DIM)
        .map(|c| m[LogicalCoord { r, c }])
        .sum::<f32>()
        / EMBED_DIM as f32;
      let var = (0..EMBED_DIM)
        .map(|c| {
          let v = m[LogicalCoord { r, c }];
          (v - mean) * (v - mean)
        })
        .sum::<f32>();
      let (mean, stddev) = (mean, (var / (EMBED_DIM - 1) as f32 + 1e-9).sqrt());

      for c in 0..EMBED_DIM {
        let coord = LogicalCoord { r, c };
        let v = m[coord];
        m[coord] = (v - mean) / stddev * self.gamma[c] + self.beta[c];
      }
    }
  }
}

struct Layer<'a> {
  pre_attn_norm: Normalizer<'a>,
  q_proj: RhsMatrix<EMBED_DIM, ATTN_DIM>,
  k_proj: RhsMatrix<EMBED_DIM, ATTN_DIM>,
  v_proj: RhsMatrix<EMBED_DIM, ATTN_DIM>,
  o_proj: RhsMatrix<ATTN_DIM, EMBED_DIM>,

  pre_mlp_norm: Normalizer<'a>,
  mlp_ffw1: RhsMatrix<EMBED_DIM, FF_DIM>,
  mlp_ffw2: RhsMatrix<FF_DIM, EMBED_DIM>,
}

impl<'a> Layer<'a> {
  fn new(st: &SafeTensors<'a>, name_prefix: &str) -> Self {
    let pre_attn_norm = Normalizer::new(st, &format!("{name_prefix}.pre_attn_norm"));

    // [256, 256]
    let q_proj = load_as_f32_array(st, &format!("{name_prefix}.attn.q_proj.weight"));
    let k_proj = load_as_f32_array(st, &format!("{name_prefix}.attn.k_proj.weight"));
    let v_proj = load_as_f32_array(st, &format!("{name_prefix}.attn.v_proj.weight"));
    let q_proj =
      RhsMatrix::<EMBED_DIM, ATTN_DIM>::from_fn(|LogicalCoord { r, c }| q_proj[r + c * EMBED_DIM]);
    let k_proj =
      RhsMatrix::<EMBED_DIM, ATTN_DIM>::from_fn(|LogicalCoord { r, c }| k_proj[r + c * EMBED_DIM]);
    let v_proj =
      RhsMatrix::<EMBED_DIM, ATTN_DIM>::from_fn(|LogicalCoord { r, c }| v_proj[r + c * EMBED_DIM]);

    // [256, 256]
    let o_proj = load_as_f32_array(st, &format!("{name_prefix}.attn.o_proj.weight"));
    let o_proj =
      RhsMatrix::<ATTN_DIM, EMBED_DIM>::from_fn(|LogicalCoord { r, c }| o_proj[r + c * ATTN_DIM]);

    let pre_mlp_norm = Normalizer::new(st, &format!("{name_prefix}.pre_mlp_norm"));

    // [1024, 256]
    let mlp_ffw1 = load_as_f32_array(st, &format!("{name_prefix}.mlp.ffw1.weight"));
    // [256, 1024]
    let mlp_ffw2 = load_as_f32_array(st, &format!("{name_prefix}.mlp.ffw2.weight"));
    let mlp_ffw1 =
      RhsMatrix::<EMBED_DIM, FF_DIM>::from_fn(|LogicalCoord { r, c }| mlp_ffw1[r + c * EMBED_DIM]);
    let mlp_ffw2 =
      RhsMatrix::<FF_DIM, EMBED_DIM>::from_fn(|LogicalCoord { r, c }| mlp_ffw2[r + c * FF_DIM]);

    Self {
      pre_attn_norm,
      q_proj,
      k_proj,
      v_proj,
      o_proj,
      pre_mlp_norm,
      mlp_ffw1,
      mlp_ffw2,
    }
  }

  fn forward_pass(
    &self,
    x: &LhsMatrix<{ BATCH_SIZE * SEQ_LEN }, EMBED_DIM>,
  ) -> LhsMatrix<{ BATCH_SIZE * SEQ_LEN }, EMBED_DIM> {
    let mut x_copy = x.clone();
    self.pre_attn_norm.layer_norm(&mut x_copy);

    let q = x_copy.mul_l(&self.q_proj);
    let k = x_copy.mul_rt(&self.k_proj);
    let v = x_copy.mul_l(&self.v_proj);

    // reshape
    // B * N matrices of size [T, H] = [128, 64]
    let qkvs = (0..(BATCH_SIZE * NUM_HEADS))
      .map(|i| {
        let head = i % NUM_HEADS;
        let batch = i / NUM_HEADS;
        (
          LhsMatrix::<SEQ_LEN, HEAD_DIM>::from_fn(|LogicalCoord { r, c }| {
            q[LogicalCoord {
              r: r + batch * SEQ_LEN,
              c: c + head * HEAD_DIM,
            }]
          }),
          TransposedRhsMatrix::<SEQ_LEN, HEAD_DIM>::from_fn(|LogicalCoord { r, c }| {
            k[LogicalCoord {
              r: r + batch * SEQ_LEN,
              c: c + head * HEAD_DIM,
            }]
          }),
          RhsMatrix::<SEQ_LEN, HEAD_DIM>::from_fn(|LogicalCoord { r, c }| {
            v[LogicalCoord {
              r: r + batch * SEQ_LEN,
              c: c + head * HEAD_DIM,
            }]
          }),
        )
      })
      .collect_vec();

    let qs = qkvs.iter().map(|(q, _, _)| rope(q));
    let ks = qkvs.iter().map(|(_, k, _)| rope(k));

    let qkt = qs.zip(ks).map(|(q, k)| q.mul_l(&k.transpose()));
    let qkt = qkt.map(|mut qkt| {
      for (coord, v) in qkt.iter_mut() {
        if coord.c > coord.r {
          *v = f32::NEG_INFINITY;
        } else {
          *v *= 1. / (HEAD_DIM as f32).sqrt();
        }
      }
      qkt
    });
    let qkt = qkt.map(softmax);

    let vs = qkvs.iter().map(|(_, _, v)| v);
    // BATCH_SIZE * NUM_HEADS of [SEQ_LEN, HEAD_DIM]
    let weighted_vs = vs.zip(qkt).map(|(v, qkt)| qkt.mul_l(v)).collect_vec();

    // BATCH_SIZE of [SEQ_LEN, NUM_HEADS * HEAD_DIM]
    let reshaped_vs = [(); BATCH_SIZE].enumerate_map(|batch, _| {
      let vs = &weighted_vs[batch * NUM_HEADS..(batch + 1) * NUM_HEADS];
      LhsMatrix::<SEQ_LEN, ATTN_DIM>::from_fn(|LogicalCoord { r, c }| {
        let head = c / HEAD_DIM;
        let c = c % HEAD_DIM;
        vs[head][LogicalCoord { r, c }]
      })
    });

    let attn_outs = reshaped_vs.enumerate_map(|_batch, v| v.mul_l(&self.o_proj));
    let attn_out = x + &attn_outs[0];

    let mut ffw = attn_out.clone();
    self.pre_mlp_norm.layer_norm(&mut ffw);

    let mut ff = ffw.mul_l(&self.mlp_ffw1);
    ff.apply(|v| v.max(0.));
    ffw = ff.mul_l(&self.mlp_ffw2);

    &ffw + &attn_out
  }
}

pub struct AttentionModel<'a> {
  lm_head: &'a [f32],
  embedding_table: RhsMatrix<EMBED_DIM, VOCAB_SIZE>,
  layers: Vec<Layer<'a>>,
  post_lm: Normalizer<'a>,
}

impl<'a> AttentionModel<'a> {
  pub fn new(st: &SafeTensors<'a>) -> Self {
    let lm_head = load_as_f32_array(st, "lm_head.weight");
    let embedding_table =
      RhsMatrix::<EMBED_DIM, VOCAB_SIZE>::from_fn(|coord| lm_head[coord.c * EMBED_DIM + coord.r]);

    let layers = (0..NUM_LAYERS)
      .map(|layer| Layer::new(st, &format!("transformer_blocks.{layer}")))
      .collect();

    let post_lm = Normalizer::new(st, "post_ln");

    Self {
      lm_head,
      embedding_table,
      layers,
      post_lm,
    }
  }

  fn forward_pass(&self, input: &str) -> LhsMatrix<{ BATCH_SIZE * SEQ_LEN }, VOCAB_SIZE> {
    assert_eq!(input.len(), SEQ_LEN);

    let mut x = LhsMatrix::<{ BATCH_SIZE * SEQ_LEN }, EMBED_DIM>::from_fn(|coord| {
      let pos = coord.r % SEQ_LEN;
      let batch = coord.r / SEQ_LEN;
      assert_eq!(batch, 0);
      let c = input.as_bytes()[pos] as char;
      self.lm_head[char_to_index(c) * EMBED_DIM + coord.c]
    });

    for layer in &self.layers {
      x = layer.forward_pass(&x);
    }

    self.post_lm.layer_norm(&mut x);

    let output = x.mul_l(&self.embedding_table);
    softmax(output)
  }

  pub fn predict_next_tokens(&self, input: &str) -> Vec<(char, f32)> {
    let output = self.forward_pass(input);

    let r = SEQ_LEN - 1;
    let mut row = (0..VOCAB_SIZE)
      .map(|c| output[LogicalCoord { r, c }])
      .enumerate()
      .map(|(i, p)| {
        (
          if i < CHAR_MAP.len() {
            CHAR_MAP[i]
          } else {
            '\u{FFFD}'
          },
          p,
        )
      })
      .collect_vec();
    row.sort_by(|(_, p1), (_, p2)| p2.total_cmp(p1));
    row
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;

  #[gtest]
  fn test_attn_sally() {
    let weights_bytes = std::fs::read(CKPT_FILE).unwrap();
    let st = SafeTensors::deserialize(&weights_bytes).unwrap();
    let model = AttentionModel::new(&st);

    expect_that!(
      model
        .predict_next_tokens("Sally went to the farmer's marke")
        .into_iter()
        .take(10)
        .collect_vec(),
      contains_each![
        (eq(&'d'), near(0.421, 1e-3)),
        (eq(&'t'), near(0.225, 1e-3)),
        (eq(&'r'), near(0.173, 1e-3)),
      ]
    );
  }

  #[gtest]
  fn test_attn_we_the_people() {
    let weights_bytes = std::fs::read(CKPT_FILE).unwrap();
    let st = SafeTensors::deserialize(&weights_bytes).unwrap();
    let model = AttentionModel::new(&st);

    expect_that!(
      model
        .predict_next_tokens("We the People of the United Stat")
        .into_iter()
        .take(10)
        .collect_vec(),
      contains_each![(eq(&'e'), near(0.999, 1e-3))]
    );
  }
}
