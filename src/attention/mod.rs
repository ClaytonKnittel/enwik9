use cknittel_util::array_enumerate_map::ArrayEnumerateMap;
use itertools::Itertools;
use matmul::{
  index::{Indexer, coord::LogicalCoord},
  matrix::Matrix,
  mul::{LhsMatrix, RhsMatrix, TransposedRhsMatrix},
};
use safetensors::SafeTensors;

use crate::attention::{
  config::*,
  rope::{rope_lhs, rope_rhs_t},
};

#[cfg(target_feature = "fma")]
mod avx_math;
pub mod config;
mod rope;
mod softmax;
#[cfg(test)]
mod test_util;

fn load_as_f32_array<'a>(st: &SafeTensors<'a>, name: &str) -> &'a [f32] {
  let bytes = st.tensor(name).unwrap();
  assert_eq!(bytes.data().len() % 4, 0);
  let (prefix, v, suffux) = unsafe { bytes.data().align_to::<f32>() };
  assert_eq!(prefix.len(), 0);
  assert_eq!(suffux.len(), 0);
  v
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
    let qkvs = [(); BATCH_SIZE * NUM_HEADS].enumerate_map(|i, _| {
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
    });

    let qs = qkvs.iter().map(|(q, _, _)| rope_lhs(q));
    let ks = qkvs.iter().map(|(_, k, _)| rope_rhs_t(k));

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
    let qkt = qkt.map(softmax::softmax);

    let vs = qkvs.iter().map(|(_, _, v)| v);
    // BATCH_SIZE * NUM_HEADS of [SEQ_LEN, HEAD_DIM]
    let mut weighted_vs = vs.zip(qkt).map(|(v, qkt)| qkt.mul_l(v));

    // BATCH_SIZE of [SEQ_LEN, NUM_HEADS * HEAD_DIM]
    let reshaped_vs = [(); BATCH_SIZE].map(|_| {
      let vs = [(); NUM_HEADS].map(|_| weighted_vs.next().unwrap());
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

struct AttentionModel<'a> {
  lm_head: &'a [f32],
  embedding_table: RhsMatrix<EMBED_DIM, VOCAB_SIZE>,
  layers: Vec<Layer<'a>>,
  post_lm: Normalizer<'a>,
}

impl<'a> AttentionModel<'a> {
  fn new(st: &SafeTensors<'a>) -> Self {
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

  fn forward_pass(
    &self,
    x: &LhsMatrix<{ BATCH_SIZE * SEQ_LEN }, EMBED_DIM>,
  ) -> LhsMatrix<{ BATCH_SIZE * SEQ_LEN }, VOCAB_SIZE> {
    let mut out = self.layers[0].forward_pass(x);
    for layer in &self.layers[1..] {
      out = layer.forward_pass(&out);
    }

    self.post_lm.layer_norm(&mut out);

    let output = out.mul_l(&self.embedding_table);
    softmax::softmax(output)
  }
}

pub struct AttentionModelState<'a> {
  model: AttentionModel<'a>,
  input: LhsMatrix<{ BATCH_SIZE * SEQ_LEN }, EMBED_DIM>,
  /// The number of tokens that have been populated in `input` so far. Capped at `SEQ_LEN`.
  input_len: u32,
}

impl<'a> AttentionModelState<'a> {
  pub fn new(st: &SafeTensors<'a>) -> Self {
    Self {
      model: AttentionModel::new(st),
      input: Matrix::zero(),
      input_len: 0,
    }
  }

  pub fn reset(&mut self) {
    self.input_len = 0;
  }

  pub fn predict(&self) -> Vec<(char, f32)> {
    assert_ne!(self.input_len, 0);
    let output = self.model.forward_pass(&self.input);

    let r = self.input_len as usize - 1;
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

  pub fn advance(&mut self, token: char) {
    if self.input_len as usize == SEQ_LEN {
      // Shift all rows up one
      for r in 0..BATCH_SIZE * SEQ_LEN - 1 {
        for c in 0..EMBED_DIM {
          let v = self.input[LogicalCoord { r: r + 1, c }];
          self.input[LogicalCoord { r, c }] = v;
        }
      }
    } else {
      self.input_len += 1;
    }

    // Add `token`'s embedding to the now-empty last row
    let r = self.input_len as usize - 1;
    for c in 0..EMBED_DIM {
      self.input[LogicalCoord { r, c }] = self.model.lm_head[char_to_index(token) * EMBED_DIM + c];
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use googletest::prelude::*;

  fn set_up_predictor<'a>(st: &SafeTensors<'a>, input: &str) -> AttentionModelState<'a> {
    let mut model = AttentionModelState::new(st);
    for c in input.chars() {
      model.advance(c);
    }
    model
  }

  #[gtest]
  fn test_attn_sally() {
    let weights_bytes = std::fs::read(CKPT_FILE).unwrap();
    let st = SafeTensors::deserialize(&weights_bytes).unwrap();

    expect_that!(
      set_up_predictor(&st, "Sally went to the farmer's marke")
        .predict()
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

    expect_that!(
      set_up_predictor(&st, "We the People of the United Stat")
        .predict()
        .into_iter()
        .take(10)
        .collect_vec(),
      contains_each![(eq(&'e'), near(0.999, 1e-3))]
    );
  }
}
