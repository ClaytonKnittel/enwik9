use safetensors::SafeTensors;
use std::f32::consts::FRAC_2_PI;

const VOCAB_SIZE: usize = 50257;
const MAX_POS: usize = 2048;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 4 * HIDDEN_SIZE;
const NUM_LAYERS: usize = 8;
const NUM_HEADS: usize = 16;
const HEAD_DIM: usize = HIDDEN_SIZE / NUM_HEADS;
const WINDOW_SIZE: usize = 256;
const LAYER_NORM_EPS: f32 = 1e-5;

#[derive(Clone)]
struct LayerWeights<'a> {
  ln_1_w: &'a [f32],
  ln_1_b: &'a [f32],
  q_proj: &'a [f32],     // [64, 64]
  k_proj: &'a [f32],     // [64, 64]
  v_proj: &'a [f32],     // [64, 64]
  out_proj_w: &'a [f32], // [64, 64]
  out_proj_b: &'a [f32], // [64]
  ln_2_w: &'a [f32],
  ln_2_b: &'a [f32],
  c_fc_w: &'a [f32],   // [256, 64]
  c_fc_b: &'a [f32],   // [256]
  c_proj_w: &'a [f32], // [64, 256]
  c_proj_b: &'a [f32], // [64]
  is_local: bool,
}

#[derive(Clone)]
pub struct TinyStoriesModel<'a> {
  wte: &'a [f32], // [50257, 64]
  wpe: &'a [f32], // [2048, 64]
  ln_f_w: &'a [f32],
  ln_f_b: &'a [f32],
  layers: Vec<LayerWeights<'a>>,
  cache: KvCache,
}

#[derive(Clone)]
struct KvCache {
  // [layer][pos * HIDDEN_SIZE + dim]
  k: Vec<Vec<f32>>,
  v: Vec<Vec<f32>>,
}

impl KvCache {
  fn new() -> Self {
    Self {
      k: vec![Vec::new(); NUM_LAYERS],
      v: vec![Vec::new(); NUM_LAYERS],
    }
  }
  fn seq_len(&self) -> usize {
    self.k[0].len() / HIDDEN_SIZE
  }
}

fn as_f32_slice<'a>(st: &'a SafeTensors<'a>, name: &str) -> &'a [f32] {
  let view = st
    .tensor(name)
    .unwrap_or_else(|_| panic!("missing tensor: {name}"));
  let bytes = view.data();
  assert_eq!(bytes.len() % 4, 0);
  // Safetensors stores little-endian IEEE-754 f32; safe to cast if aligned,
  // or copy if unaligned. Here we verify alignment.
  let (prefix, floats, suffix) = unsafe { bytes.align_to::<f32>() };
  assert!(
    prefix.is_empty() && suffix.is_empty(),
    "unaligned f32 buffer for {name}"
  );
  floats
}

impl<'a> TinyStoriesModel<'a> {
  pub fn from_safetensors(st: &'a SafeTensors<'a>) -> Self {
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for i in 0..NUM_LAYERS {
      layers.push(LayerWeights {
        ln_1_w: as_f32_slice(st, &format!("transformer.h.{i}.ln_1.weight")),
        ln_1_b: as_f32_slice(st, &format!("transformer.h.{i}.ln_1.bias")),
        q_proj: as_f32_slice(
          st,
          &format!("transformer.h.{i}.attn.attention.q_proj.weight"),
        ),
        k_proj: as_f32_slice(
          st,
          &format!("transformer.h.{i}.attn.attention.k_proj.weight"),
        ),
        v_proj: as_f32_slice(
          st,
          &format!("transformer.h.{i}.attn.attention.v_proj.weight"),
        ),
        out_proj_w: as_f32_slice(
          st,
          &format!("transformer.h.{i}.attn.attention.out_proj.weight"),
        ),
        out_proj_b: as_f32_slice(
          st,
          &format!("transformer.h.{i}.attn.attention.out_proj.bias"),
        ),
        ln_2_w: as_f32_slice(st, &format!("transformer.h.{i}.ln_2.weight")),
        ln_2_b: as_f32_slice(st, &format!("transformer.h.{i}.ln_2.bias")),
        c_fc_w: as_f32_slice(st, &format!("transformer.h.{i}.mlp.c_fc.weight")),
        c_fc_b: as_f32_slice(st, &format!("transformer.h.{i}.mlp.c_fc.bias")),
        c_proj_w: as_f32_slice(st, &format!("transformer.h.{i}.mlp.c_proj.weight")),
        c_proj_b: as_f32_slice(st, &format!("transformer.h.{i}.mlp.c_proj.bias")),
        is_local: i % 2 == 1, // ["global", "local"] * 4
      });
    }

    Self {
      wte: as_f32_slice(st, "transformer.wte.weight"),
      wpe: as_f32_slice(st, "transformer.wpe.weight"),
      ln_f_w: as_f32_slice(st, "transformer.ln_f.weight"),
      ln_f_b: as_f32_slice(st, "transformer.ln_f.bias"),
      layers,
      cache: KvCache::new(),
    }
  }

  /// Single-token forward pass updating `cache`, returning logits over VOCAB_SIZE.
  pub fn forward_token(&mut self, token_id: usize, pos: usize) -> Vec<f32> {
    assert!(
      token_id < VOCAB_SIZE && pos < MAX_POS,
      "{token_id} >= {VOCAB_SIZE} || {pos} >= {MAX_POS}"
    );

    // 1. Token + Position Embedding
    let mut x = [0.0f32; HIDDEN_SIZE];
    let tok_off = token_id * HIDDEN_SIZE;
    let pos_off = pos * HIDDEN_SIZE;
    for d in 0..HIDDEN_SIZE {
      x[d] = self.wte[tok_off + d] + self.wpe[pos_off + d];
    }

    // 2. Transformer Blocks
    for (layer_idx, layer) in self.layers.iter().enumerate() {
      let norm1 = layer_norm(&x, layer.ln_1_w, layer.ln_1_b);

      let q = matvec(&norm1, layer.q_proj, HIDDEN_SIZE, HIDDEN_SIZE);
      let k = matvec(&norm1, layer.k_proj, HIDDEN_SIZE, HIDDEN_SIZE);
      let v = matvec(&norm1, layer.v_proj, HIDDEN_SIZE, HIDDEN_SIZE);

      // Append K, V to cache
      self.cache.k[layer_idx].extend_from_slice(&k);
      self.cache.v[layer_idx].extend_from_slice(&v);
      let total_len = self.cache.seq_len();

      // Local sliding window vs Global causal window
      let start_pos = if layer.is_local {
        total_len.saturating_sub(WINDOW_SIZE)
      } else {
        0
      };

      // Multi-head attention (scaling = 1.0 in GPT-Neo)
      let mut attn_concat = [0.0f32; HIDDEN_SIZE];
      let mut scores = vec![0.0f32; total_len - start_pos];

      for h in 0..NUM_HEADS {
        let h_off = h * HEAD_DIM;
        let q_head = &q[h_off..h_off + HEAD_DIM];

        let mut max_score = f32::NEG_INFINITY;
        for (idx, t) in (start_pos..total_len).enumerate() {
          let k_head =
            &self.cache.k[layer_idx][t * HIDDEN_SIZE + h_off..t * HIDDEN_SIZE + h_off + HEAD_DIM];
          let mut dot = 0.0f32;
          for d in 0..HEAD_DIM {
            dot += q_head[d] * k_head[d];
          }
          scores[idx] = dot; // scaling == 1.0
          if dot > max_score {
            max_score = dot;
          }
        }

        // Softmax
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
          *s = (*s - max_score).exp();
          sum_exp += *s;
        }
        let inv_sum = 1.0 / sum_exp;

        // Weighted sum of V
        for (idx, t) in (start_pos..total_len).enumerate() {
          let prob = scores[idx] * inv_sum;
          let v_head =
            &self.cache.v[layer_idx][t * HIDDEN_SIZE + h_off..t * HIDDEN_SIZE + h_off + HEAD_DIM];
          for d in 0..HEAD_DIM {
            attn_concat[h_off + d] += prob * v_head[d];
          }
        }
      }

      // Output projection + Residual
      let attn_out = matvec_bias(
        &attn_concat,
        layer.out_proj_w,
        layer.out_proj_b,
        HIDDEN_SIZE,
        HIDDEN_SIZE,
      );
      for d in 0..HIDDEN_SIZE {
        x[d] += attn_out[d];
      }

      // Pre-MLP LayerNorm
      let norm2 = layer_norm(&x, layer.ln_2_w, layer.ln_2_b);

      // MLP: Linear(64 -> 256) -> gelu_new -> Linear(256 -> 64) + Residual
      let mut hidden = matvec_bias(
        &norm2,
        layer.c_fc_w,
        layer.c_fc_b,
        INTERMEDIATE_SIZE,
        HIDDEN_SIZE,
      );
      for val in &mut hidden {
        *val = gelu_new(*val);
      }
      let mlp_out = matvec_bias(
        &hidden,
        layer.c_proj_w,
        layer.c_proj_b,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
      );
      for d in 0..HIDDEN_SIZE {
        x[d] += mlp_out[d];
      }
    }

    // 3. Final LayerNorm + Tied LM Head (wte)
    let x_norm = layer_norm(&x, self.ln_f_w, self.ln_f_b);
    matvec(&x_norm, self.wte, VOCAB_SIZE, HIDDEN_SIZE)
  }

  pub fn forward_token_at_end(&mut self, token_id: usize) -> Vec<f32> {
    self.forward_token(token_id, self.cache.seq_len())
  }
}

#[inline]
fn layer_norm(x: &[f32; HIDDEN_SIZE], w: &[f32], b: &[f32]) -> [f32; HIDDEN_SIZE] {
  let mean = x.iter().sum::<f32>() / (HIDDEN_SIZE as f32);
  let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (HIDDEN_SIZE as f32);
  let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();

  let mut out = [0.0f32; HIDDEN_SIZE];
  for i in 0..HIDDEN_SIZE {
    out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
  }
  out
}

#[inline]
fn gelu_new(x: f32) -> f32 {
  let inner = FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x);
  0.5 * x * (1.0 + inner.tanh())
}

/// Computes y = W * x where W is [out_dim, in_dim] row-major.
#[inline]
fn matvec(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
  let mut out = vec![0.0f32; out_dim];
  for r in 0..out_dim {
    let row = &w[r * in_dim..(r + 1) * in_dim];
    let mut acc = 0.0f32;
    for c in 0..in_dim {
      acc += row[c] * x[c];
    }
    out[r] = acc;
  }
  out
}

#[inline]
fn matvec_bias(x: &[f32], w: &[f32], b: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
  let mut out = matvec(x, w, out_dim, in_dim);
  for r in 0..out_dim {
    out[r] += b[r];
  }
  out
}
