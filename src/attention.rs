use cknittel_util::array_enumerate_map::ArrayEnumerateMap;
use itertools::Itertools;
use matmul::{
  index::{Indexer, coord::LogicalCoord},
  matrix::Matrix,
  mul::{LhsMatrix, RhsMatrix, TransposedRhsMatrix},
};
use safetensors::SafeTensors;

fn load_as_f32_array<'a>(st: &SafeTensors<'a>, name: &str) -> &'a [f32] {
  let bytes = st.tensor(name).unwrap();
  assert_eq!(bytes.data().len() % 4, 0);
  unsafe { bytes.data().align_to::<f32>().1 }
}

const BATCH_SIZE: usize = 1;
const SEQ_LEN: usize = 128;
const EMBED_DIM: usize = 256;
const NUM_HEADS: usize = 4;
const HEAD_DIM: usize = 64;
const ATTN_DIM: usize = NUM_HEADS * HEAD_DIM;
const FF_DIM: usize = 1024;
const VOCAB_SIZE: usize = 10784;

fn layer_norm<'a, const BATCH: usize, I: Indexer>(
  m: &mut Matrix<BATCH, EMBED_DIM, I>,
  st: &SafeTensors<'a>,
  name_prefix: &str,
) {
  // [256]
  let beta = load_as_f32_array(st, &format!("{name_prefix}.beta"));
  // [256]
  let gamma = load_as_f32_array(st, &format!("{name_prefix}.gamma"));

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
    let (mean, stddev) = (mean, (var / EMBED_DIM as f32).sqrt());

    for c in 0..EMBED_DIM {
      let coord = LogicalCoord { r, c };
      let v = m[coord];
      m[coord] = (v - mean) / stddev * gamma[c] + beta[c];
    }
  }
}

fn rope<I: Indexer>(m: &Matrix<SEQ_LEN, HEAD_DIM, I>) -> Matrix<SEQ_LEN, HEAD_DIM, I> {
  Matrix::from_fn(|coord| {
    const BASE: f32 = 10_000.;
    let output_x = coord.c.is_multiple_of(2);
    let pair_index = coord.c / 2;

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
      y * sin + x * cos
    }
  })
}

fn softmax<I: Indexer>(mut m: Matrix<SEQ_LEN, SEQ_LEN, I>) -> Matrix<SEQ_LEN, SEQ_LEN, I> {
  for r in 0..SEQ_LEN {
    let sum_inv = 1.
      / (0..SEQ_LEN)
        .map(|c| m[LogicalCoord { r, c }].exp())
        .sum::<f32>();
    for c in 0..SEQ_LEN {
      m[LogicalCoord { r, c }] *= sum_inv;
    }
  }

  m
}

pub fn attention_is_all_i_need<'a>(st: &SafeTensors<'a>) {
  // [10800, 256]
  let lm_head = load_as_f32_array(st, "lm_head.weight");
  let embedding_table =
    RhsMatrix::<EMBED_DIM, VOCAB_SIZE>::from_fn(|coord| lm_head[coord.c * EMBED_DIM + coord.r]);

  const INPUT: &str = "Sally went to the farmer's marke";
  let mut x = LhsMatrix::<{ BATCH_SIZE * SEQ_LEN }, EMBED_DIM>::from_fn(|coord| {
    let pos = coord.r % SEQ_LEN;
    let batch = coord.r / SEQ_LEN;
    let c = if batch == 0 && pos >= SEQ_LEN - INPUT.len() {
      INPUT.as_bytes()[pos - (SEQ_LEN - INPUT.len())]
    } else {
      b'\0'
    };
    lm_head[c as usize * EMBED_DIM + coord.c].max(0.)
  });

  for layer in 0..=2 {
    let mut x_copy = x.clone();
    layer_norm(
      &mut x_copy,
      st,
      &format!("transformer_blocks.{layer}.pre_attn_norm"),
    );

    // [256, 256]
    let q_proj = load_as_f32_array(
      st,
      &format!("transformer_blocks.{layer}.attn.q_proj.weight"),
    );
    let k_proj = load_as_f32_array(
      st,
      &format!("transformer_blocks.{layer}.attn.k_proj.weight"),
    );
    let v_proj = load_as_f32_array(
      st,
      &format!("transformer_blocks.{layer}.attn.v_proj.weight"),
    );
    let q_proj =
      RhsMatrix::<EMBED_DIM, ATTN_DIM>::from_fn(|LogicalCoord { r, c }| q_proj[r * ATTN_DIM + c]);
    let k_proj =
      RhsMatrix::<EMBED_DIM, ATTN_DIM>::from_fn(|LogicalCoord { r, c }| k_proj[r * ATTN_DIM + c]);
    let v_proj =
      RhsMatrix::<EMBED_DIM, ATTN_DIM>::from_fn(|LogicalCoord { r, c }| v_proj[r * ATTN_DIM + c]);

    let q = x_copy.mul_l(&q_proj);
    let k = x_copy.mul_rt(&k_proj);
    let v = x_copy.mul_l(&v_proj);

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
      qkt.apply(|v| v / (HEAD_DIM as f32).sqrt());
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

    // [256, 256]
    let o_proj = load_as_f32_array(
      st,
      &format!("transformer_blocks.{layer}.attn.o_proj.weight"),
    );
    let o_proj =
      RhsMatrix::<ATTN_DIM, EMBED_DIM>::from_fn(|LogicalCoord { r, c }| o_proj[r * EMBED_DIM + c]);

    let attn_outs = reshaped_vs.enumerate_map(|_batch, v| v.mul_l(&o_proj));
    let attn_out = &attn_outs[0];

    x += attn_out;
    layer_norm(
      &mut x,
      st,
      &format!("transformer_blocks.{layer}.pre_mlp_norm"),
    );

    // [1024, 256]
    let mlp_ffw1 = load_as_f32_array(st, &format!("transformer_blocks.{layer}.mlp.ffw1.weight"));
    // [256, 1024]
    let mlp_ffw2 = load_as_f32_array(st, &format!("transformer_blocks.{layer}.mlp.ffw2.weight"));
    let mlp_ffw1 =
      RhsMatrix::<EMBED_DIM, FF_DIM>::from_fn(|LogicalCoord { r, c }| mlp_ffw1[r + c * EMBED_DIM]);
    let mlp_ffw2 =
      RhsMatrix::<FF_DIM, EMBED_DIM>::from_fn(|LogicalCoord { r, c }| mlp_ffw2[r + c * FF_DIM]);

    let mut ff = x.mul_l(&mlp_ffw1);
    ff.apply(|v| v.max(0.));
    x = ff.mul_l(&mlp_ffw2);

    x += attn_out;
  }

  layer_norm(&mut x, st, "post_ln");

  let output = x * embedding_table;

  for r in BATCH_SIZE - 1..BATCH_SIZE {
    let row = (0..VOCAB_SIZE)
      .map(|c| output[LogicalCoord { r, c }].exp())
      .collect_vec();
    let sum = row.iter().sum::<f32>();
    let mut row = row.into_iter().map(|p| p / sum).enumerate().collect_vec();
    row.sort_by(|(_, p1), (_, p2)| p2.total_cmp(p1));

    for (i, p) in row.iter().take(10) {
      println!("  {:?} ({}): {p:.3}", char::from_u32(*i as u32).unwrap(), i);
    }
  }
}
