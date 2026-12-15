use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Clone)]
pub struct BpeTokenizer {
    pub merges: Vec<(u32, u32, u32)>,
    pub vocab: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    pub fn train(text: &str, vocab_size: usize) -> Self {
        let mut vocab: Vec<Vec<u8>> = (0u8..=255).map(|b| vec![b]).collect();
        let mut merges = Vec::new();
        let bytes = text.as_bytes();
        let sample_len = bytes.len().min(600_000);
        let mut ids: Vec<u32> = bytes[..sample_len].iter().map(|&b| b as u32).collect();

        while vocab.len() < vocab_size {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for w in ids.windows(2) {
                if w[0] != 10 && w[1] != 10 {
                    *counts.entry((w[0], w[1])).or_insert(0) += 1;
                }
            }
            let Some((&best_pair, &best_cnt)) = counts.iter().max_by_key(|(_, &c)| c) else {
                break;
            };
            if best_cnt < 3 {
                break;
            }
            let new_id = vocab.len() as u32;
            let mut merged_bytes = vocab[best_pair.0 as usize].clone();
            merged_bytes.extend_from_slice(&vocab[best_pair.1 as usize]);
            vocab.push(merged_bytes);
            merges.push((best_pair.0, best_pair.1, new_id));

            let mut next_ids = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                    next_ids.push(new_id);
                    i += 2;
                } else {
                    next_ids.push(ids[i]);
                    i += 1;
                }
            }
            ids = next_ids;
        }
        Self { merges, vocab }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = text.as_bytes().iter().map(|&b| b as u32).collect();
        for &(a, b, new_id) in &self.merges {
            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    next.push(new_id);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            ids = next;
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(bytes) = self.vocab.get(id as usize) {
                out.extend_from_slice(bytes);
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn save(&self, path: &str) -> Result<()> {
        std::fs::write(path, serde_json::to_string(self)?)?;
        Ok(())
    }

    pub fn load(path: &str) -> Result<Self> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }
}
