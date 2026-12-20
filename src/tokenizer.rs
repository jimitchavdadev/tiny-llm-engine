use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub vocab: Vec<String>,
    pub vocab_scores: Vec<f32>,
    pub max_token_length: usize,
    lookup: HashMap<String, usize>,
}

impl Tokenizer {
    pub fn from_bytes(bytes: &[u8], vocab_size: usize) -> Result<Self, String> {
        if bytes.len() < 4 {
            return Err("tokenizer binary too short".to_string());
        }
        let mut offset = 0usize;
        let max_token_length = i32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        offset += 4;

        let mut vocab = Vec::with_capacity(vocab_size);
        let mut vocab_scores = Vec::with_capacity(vocab_size);
        let mut lookup = HashMap::with_capacity(vocab_size);

        for id in 0..vocab_size {
            if offset + 8 > bytes.len() {
                return Err(format!("unexpected EOF reading tokenizer entry {}", id));
            }
            let score = f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
            let len = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            offset += 4;
            if len < 0 || offset + (len as usize) > bytes.len() {
                return Err(format!("invalid token byte length {} at entry {}", len, id));
            }
            let piece = String::from_utf8_lossy(&bytes[offset..offset + len as usize]).into_owned();
            offset += len as usize;
            lookup.entry(piece.clone()).or_insert(id);
            vocab.push(piece);
            vocab_scores.push(score);
        }

        Ok(Self {
            vocab,
            vocab_scores,
            max_token_length,
            lookup,
        })
    }

    pub fn load(path: &Path, vocab_size: usize) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        Self::from_bytes(&bytes, vocab_size)
    }

    pub fn decode(&self, prev_token: usize, token: usize) -> String {
        let piece = self.vocab.get(token).map(|s| s.as_str()).unwrap_or("");
        let piece = if prev_token == 1 && piece.starts_with(' ') {
            &piece[1..]
        } else {
            piece
        };
        if let Some(hex) = piece.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
            if let Ok(byte_val) = u8::from_str_radix(hex, 16) {
                return (byte_val as char).to_string();
            }
        }
        piece.to_string()
    }

    pub fn encode(&self, text: &str, bos: bool, eos: bool) -> Vec<usize> {
        let mut tokens = Vec::new();
        if bos {
            tokens.push(1);
        }
        if !text.is_empty() {
            if let Some(&dummy_prefix) = self.lookup.get(" ") {
                tokens.push(dummy_prefix);
            }
            for ch in text.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.lookup.get(s) {
                    tokens.push(id);
                } else {
                    for &b in s.as_bytes() {
                        tokens.push((b as usize) + 3);
                    }
                }
            }
        }

        loop {
            let mut best_score = f32::NEG_INFINITY;
            let mut best_id = None;
            let mut best_idx = None;

            for i in 0..tokens.len().saturating_sub(1) {
                let merged = format!("{}{}", self.vocab[tokens[i]], self.vocab[tokens[i + 1]]);
                if let Some(&id) = self.lookup.get(&merged) {
                    if self.vocab_scores[id] > best_score {
                        best_score = self.vocab_scores[id];
                        best_id = Some(id);
                        best_idx = Some(i);
                    }
                }
            }

            match (best_idx, best_id) {
                (Some(idx), Some(id)) => {
                    tokens[idx] = id;
                    tokens.remove(idx + 1);
                }
                _ => break,
            }
        }

        if eos {
            tokens.push(2);
        }
        tokens
    }
}
