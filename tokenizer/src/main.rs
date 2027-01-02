use std::{
  collections::{HashMap, HashSet},
  fs::File,
  io::{BufReader, Read},
};

use tokenizer::chunker::{ChunkToken, Chunker};

#[derive(Debug, Clone)]
pub struct BpeMerge {
  pub rank: u32,
  pub left: u32,
  pub right: u32,
  pub merged_id: u32,
}

#[derive(Debug, Clone)]
pub struct TrainedBpe {
  pub vocab_size: u32,
  pub merges: Vec<BpeMerge>,
  /// Packed key `(left << 32) | right` -> `(rank, merged_id)`.
  pub merge_lookup: HashMap<u64, (u32, u32)>,
  pub vocab_bytes: HashMap<u32, Vec<u8>>,
}

#[inline]
const fn pack_pair(left: u32, right: u32) -> u64 {
  ((left as u64) << 32) | (right as u64)
}

/// Trains byte-level BPE using an incremental `pair_counts` table and an
/// inverted index (`pair_to_seqs`) so each merge only rewrites affected chunks.
pub fn train_bpe(
  chunks: &[(&[u8], usize)],
  target_vocab_size: u32,
  min_frequency: i64,
) -> TrainedBpe {
  assert!(target_vocab_size >= 256, "target_vocab_size must be >= 256");
  assert!(min_frequency >= 1, "min_frequency must be >= 1");

  let mut sequences: Vec<(Vec<u32>, usize)> = chunks
    .iter()
    .filter(|(bytes, count)| !bytes.is_empty() && *count > 0)
    .map(|(bytes, count)| (bytes.iter().map(|&b| b as u32).collect(), *count))
    .collect();

  let mut vocab_bytes: HashMap<u32, Vec<u8>> = (0u32..256).map(|id| (id, vec![id as u8])).collect();

  let mut pair_counts: HashMap<u64, i64> = HashMap::new();
  let mut pair_to_seqs: HashMap<u64, HashSet<usize>> = HashMap::new();

  // 1. Initial seed pass over all sequences.
  for (seq_idx, (seq, weight)) in sequences.iter().enumerate() {
    let w = *weight as i64;
    for pair in seq.windows(2) {
      let key = pack_pair(pair[0], pair[1]);
      *pair_counts.entry(key).or_insert(0) += w;
      pair_to_seqs.entry(key).or_default().insert(seq_idx);
    }
  }

  let mut merges: Vec<BpeMerge> = Vec::new();
  let mut merge_lookup: HashMap<u64, (u32, u32)> = HashMap::new();

  let mut next_id: u32 = 256;
  let mut rank: u32 = 0;

  while next_id < target_vocab_size {
    // 2. Pick highest-count pair; tie-break deterministically by smaller packed key.
    let Some((&best_key, &best_count)) = pair_counts
      .iter()
      .filter(|(_, c)| **c >= min_frequency)
      .max_by(|(k_a, c_a), (k_b, c_b)| c_a.cmp(c_b).then_with(|| k_b.cmp(k_a)))
    else {
      break;
    };

    let best_left = (best_key >> 32) as u32;
    let best_right = best_key as u32;

    // 3. Register merged token.
    let merged_id = next_id;
    next_id += 1;

    let mut expanded = vocab_bytes[&best_left].clone();
    expanded.extend_from_slice(&vocab_bytes[&best_right]);
    vocab_bytes.insert(merged_id, expanded);

    merges.push(BpeMerge {
      rank,
      left: best_left,
      right: best_right,
      merged_id,
    });
    merge_lookup.insert(best_key, (rank, merged_id));
    rank += 1;

    // 4. Only touch sequences that actually contain `best_key`.
    let Some(affected_seqs) = pair_to_seqs.remove(&best_key) else {
      pair_counts.remove(&best_key);
      continue;
    };

    // Accumulate net count deltas across all affected sequences before applying,
    // so overlapping pairs inside a single sequence are accounted for cleanly.
    let mut deltas: HashMap<u64, i64> = HashMap::new();
    let mut pairs_to_remove_seq: Vec<(u64, usize)> = Vec::new();
    let mut pairs_to_add_seq: Vec<(u64, usize)> = Vec::new();

    for seq_idx in affected_seqs {
      let weight = sequences[seq_idx].1 as i64;
      let old_seq = std::mem::take(&mut sequences[seq_idx].0);

      // Remove old pair contributions for this sequence.
      for pair in old_seq.windows(2) {
        let k = pack_pair(pair[0], pair[1]);
        *deltas.entry(k).or_insert(0) -= weight;
        pairs_to_remove_seq.push((k, seq_idx));
      }

      // Rewrite sequence with greedy non-overlapping merges of `best_key`.
      let mut new_seq = Vec::with_capacity(old_seq.len());
      let mut i = 0;
      while i < old_seq.len() {
        if i + 1 < old_seq.len() && old_seq[i] == best_left && old_seq[i + 1] == best_right {
          new_seq.push(merged_id);
          i += 2;
        } else {
          new_seq.push(old_seq[i]);
          i += 1;
        }
      }

      // Add new pair contributions for this sequence.
      for pair in new_seq.windows(2) {
        let k = pack_pair(pair[0], pair[1]);
        *deltas.entry(k).or_insert(0) += weight;
        pairs_to_add_seq.push((k, seq_idx));
      }

      sequences[seq_idx].0 = new_seq;
    }

    // Update inverted index.
    for (k, seq_idx) in pairs_to_remove_seq {
      if let Some(set) = pair_to_seqs.get_mut(&k) {
        set.remove(&seq_idx);
        if set.is_empty() {
          pair_to_seqs.remove(&k);
        }
      }
    }
    for (k, seq_idx) in pairs_to_add_seq {
      pair_to_seqs.entry(k).or_default().insert(seq_idx);
    }

    // Apply deltas to global pair counts; prune zero/negative entries.
    for (k, delta) in deltas {
      let entry = pair_counts.entry(k).or_insert(0);
      *entry += delta;
      if *entry <= 0 {
        pair_counts.remove(&k);
      }
    }
    pair_counts.remove(&best_key);
  }

  TrainedBpe {
    vocab_size: next_id,
    merges,
    merge_lookup,
    vocab_bytes,
  }
}

/// Helper to aggregate raw texts into deduplicated `(chunk_bytes, count)` pairs.
/// Pass your chunker's output per document here so merges stay within chunks.
pub fn count_chunks(chunk_lists: &[Vec<Vec<u8>>]) -> Vec<(Vec<u8>, u64)> {
  let mut counts: HashMap<Vec<u8>, u64> = HashMap::new();
  for doc_chunks in chunk_lists {
    for chunk in doc_chunks {
      if !chunk.is_empty() {
        *counts.entry(chunk.clone()).or_insert(0) += 1;
      }
    }
  }
  counts.into_iter().collect()
}

fn build_corpus() -> Vec<(String, usize)> {
  let mut chunk_map = HashMap::new();
  let mut chunk_sizes = HashMap::<usize, usize>::new();

  let f = BufReader::new(File::open("data/enwik9").unwrap());
  for c in Chunker::tokenize(f.bytes().map(|b| b.unwrap()))
    .scan(None, |s, b| match b {
      ChunkToken::ChunkBoundary => {
        let v = String::from_utf8(s.take().unwrap()).unwrap();
        *chunk_sizes.entry(v.len()).or_default() += 1;
        Some(Some(v))
      }
      ChunkToken::Byte(b) => {
        match s {
          Some(inner) => {
            inner.push(b);
          }
          None => {
            *s = Some(vec![b]);
          }
        }
        Some(None)
      }
    })
    .flatten()
  {
    *chunk_map.entry(c).or_default() += 1;
  }

  let mut chunk_sizes = chunk_sizes.into_iter().collect::<Vec<_>>();
  chunk_sizes.sort_by_key(|(k, _)| *k);
  let total = chunk_sizes
    .iter()
    .map(|(size, count)| size * count)
    .sum::<usize>();
  let mut running_total = 0;
  for (c, count) in chunk_sizes {
    println!(
      "chunk: {c} ({count}) ({}%) (cumulative {}%)",
      100.
        * ((running_total + c * count) as f64 / total as f64 - running_total as f64 / total as f64),
      100. * (running_total + c * count) as f64 / total as f64
    );
    running_total += c * count;
  }
  chunk_map.into_iter().collect()
}

fn main() {
  let corpus = build_corpus();

  let chunks: Vec<(&[u8], usize)> = corpus
    .iter()
    .map(|(s, count)| (s.as_bytes(), *count))
    .collect();

  let model = train_bpe(&chunks, 4096, 2);

  let mut longest_word = 0;
  for m in &model.merges {
    let l = String::from_utf8_lossy(&model.vocab_bytes[&m.left]);
    let r = String::from_utf8_lossy(&model.vocab_bytes[&m.right]);
    let merged = String::from_utf8_lossy(&model.vocab_bytes[&m.merged_id]);
    println!(
      "rank={} ({}, {}) -> {} ({:?})",
      m.rank, m.left, m.right, m.merged_id, merged
    );
    longest_word = longest_word.max(merged.len());
    let _ = (l, r);
  }

  println!("longest token: {longest_word}");
}
