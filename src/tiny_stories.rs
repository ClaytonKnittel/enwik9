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
  len: usize,   // number of valid tokens currently in cache (<= MAX_POS)
  write: usize, // next ring-buffer write slot in 0..MAX_POS
}

impl KvCache {
  fn new() -> Self {
    Self {
      k: vec![vec![0.0; MAX_POS * HIDDEN_SIZE]; NUM_LAYERS],
      v: vec![vec![0.0; MAX_POS * HIDDEN_SIZE]; NUM_LAYERS],
      len: 0,
      write: 0,
    }
  }

  fn push(&mut self, layer: usize, k_vec: &[f32], v_vec: &[f32]) {
    let off = self.write * HIDDEN_SIZE;
    self.k[layer][off..off + HIDDEN_SIZE].copy_from_slice(k_vec);
    self.v[layer][off..off + HIDDEN_SIZE].copy_from_slice(v_vec);
  }

  fn advance(&mut self) {
    self.write = (self.write + 1) % MAX_POS;
    if self.len < MAX_POS {
      self.len += 1;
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

  /// Single-token forward pass supporting arbitrary `total_pos` (> 2048)
  /// via a sliding 2048-token KV ring buffer and clamped learned WPE.
  pub fn forward_token(&mut self, token_id: usize, total_pos: usize) -> Vec<f32> {
    assert!(token_id < VOCAB_SIZE);

    // 1. Token + Clamped Position Embedding (learned WPE max index is 2047)
    let wpe_pos = total_pos.min(MAX_POS - 1);
    let mut x = [0.0f32; HIDDEN_SIZE];
    let tok_off = token_id * HIDDEN_SIZE;
    let pos_off = wpe_pos * HIDDEN_SIZE;
    for d in 0..HIDDEN_SIZE {
      x[d] = self.wte[tok_off + d] + self.wpe[pos_off + d];
    }

    // Number of historical tokens before the current token (at most MAX_POS - 1)
    let history_len = self.cache.len.min(MAX_POS - 1);
    let new_len = history_len + 1;

    // 2. Transformer Blocks
    for (layer_idx, layer) in self.layers.iter().enumerate() {
      let norm1 = layer_norm(&x, layer.ln_1_w, layer.ln_1_b);

      let q = matvec(&norm1, layer.q_proj, HIDDEN_SIZE, HIDDEN_SIZE);
      let k = matvec(&norm1, layer.k_proj, HIDDEN_SIZE, HIDDEN_SIZE);
      let v = matvec(&norm1, layer.v_proj, HIDDEN_SIZE, HIDDEN_SIZE);

      // Write current token's K/V into the active ring-buffer slot
      self.cache.push(layer_idx, &k, &v);

      // Determine how many tokens back from the newest token this layer attends to
      let attend_len = if layer.is_local {
        new_len.min(WINDOW_SIZE)
      } else {
        new_len
      };

      // Oldest chronological offset in the ring buffer:
      // When cache.len < MAX_POS, chronological index `t` (0..new_len) equals slot `t`.
      // When full (cache.len == MAX_POS), slot `(cache.write + 1) % MAX_POS` is oldest,
      // and `cache.write` is the newest token just pushed.
      let oldest_slot = if self.cache.len < MAX_POS {
        0
      } else {
        (self.cache.write + 1) % MAX_POS
      };
      let start_age = new_len - attend_len; // 0 = oldest in buffer, new_len - 1 = newest

      let mut attn_concat = [0.0f32; HIDDEN_SIZE];
      let mut scores = [0.0f32; MAX_POS]; // stack-allocated, zero heap churn per token

      for h in 0..NUM_HEADS {
        let h_off = h * HEAD_DIM;
        let q_head = &q[h_off..h_off + HEAD_DIM];

        let mut max_score = f32::NEG_INFINITY;
        for (i, age) in (start_age..new_len).enumerate() {
          let slot = (oldest_slot + age) % MAX_POS;
          let base = slot * HIDDEN_SIZE + h_off;
          let k_head = &self.cache.k[layer_idx][base..base + HEAD_DIM];

          let mut dot = 0.0f32;
          for d in 0..HEAD_DIM {
            dot += q_head[d] * k_head[d];
          }
          scores[i] = dot; // scaling == 1.0 in GPT-Neo
          if dot > max_score {
            max_score = dot;
          }
        }

        let mut sum_exp = 0.0f32;
        for s in &mut scores[..attend_len] {
          *s = (*s - max_score).exp();
          sum_exp += *s;
        }
        let inv_sum = 1.0 / sum_exp;

        for (i, age) in (start_age..new_len).enumerate() {
          let prob = scores[i] * inv_sum;
          let slot = (oldest_slot + age) % MAX_POS;
          let base = slot * HIDDEN_SIZE + h_off;
          let v_head = &self.cache.v[layer_idx][base..base + HEAD_DIM];

          for d in 0..HEAD_DIM {
            attn_concat[h_off + d] += prob * v_head[d];
          }
        }
      }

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

      let norm2 = layer_norm(&x, layer.ln_2_w, layer.ln_2_b);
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

    // Advance ring buffer cursor once all layers have read/written this step
    self.cache.advance();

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
