use std::fs;
use std::path::Path;

use crate::config::Config;

#[derive(Debug, Clone)]
pub struct TransformerWeights {
    pub token_embedding_table: Vec<f32>, // (vocab_size, dim)
    pub rms_att_weight: Vec<f32>,        // (n_layers, dim)
    pub wq: Vec<f32>,                    // (n_layers, dim, n_heads * head_size)
    pub wk: Vec<f32>,                    // (n_layers, kv_dim, dim)
    pub wv: Vec<f32>,                    // (n_layers, kv_dim, dim)
    pub wo: Vec<f32>,                    // (n_layers, dim, n_heads * head_size)
    pub rms_ffn_weight: Vec<f32>,        // (n_layers, dim)
    pub w1: Vec<f32>,                    // (n_layers, hidden_dim, dim)
    pub w2: Vec<f32>,                    // (n_layers, dim, hidden_dim)
    pub w3: Vec<f32>,                    // (n_layers, hidden_dim, dim)
    pub rms_final_weight: Vec<f32>,      // (dim,)
    pub wcls: Option<Vec<f32>>,          // (vocab_size, dim) when unshared
}

fn read_i32_le(bytes: &[u8], offset: &mut usize) -> Result<i32, String> {
    if *offset + 4 > bytes.len() {
        return Err("unexpected EOF while reading i32 header".to_string());
    }
    let val = i32::from_le_bytes(bytes[*offset..*offset + 4].try_into().unwrap());
    *offset += 4;
    Ok(val)
}

fn read_f32_slice(bytes: &[u8], offset: &mut usize, count: usize) -> Result<Vec<f32>, String> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| "tensor byte count overflow".to_string())?;
    if *offset + byte_len > bytes.len() {
        return Err(format!(
            "unexpected EOF reading {} floats (need {} bytes at offset {}, total {})",
            count,
            byte_len,
            *offset,
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes[*offset..*offset + byte_len].chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    *offset += byte_len;
    Ok(out)
}

pub fn load_llama2_bin_bytes(bytes: &[u8]) -> Result<(Config, TransformerWeights), String> {
    let mut offset = 0usize;
    let dim = read_i32_le(bytes, &mut offset)?;
    let hidden_dim = read_i32_le(bytes, &mut offset)?;
    let n_layers = read_i32_le(bytes, &mut offset)?;
    let n_heads = read_i32_le(bytes, &mut offset)?;
    let n_kv_heads = read_i32_le(bytes, &mut offset)?;
    let raw_vocab = read_i32_le(bytes, &mut offset)?;
    let seq_len = read_i32_le(bytes, &mut offset)?;

    if dim <= 0 || hidden_dim <= 0 || n_layers <= 0 || n_heads <= 0 || n_kv_heads <= 0 || seq_len <= 0 {
        return Err("invalid negative or zero hyperparameter in checkpoint header".to_string());
    }
    if dim % n_heads != 0 || n_heads % n_kv_heads != 0 {
        return Err("invalid head divisibility in checkpoint header".to_string());
    }

    let shared_weights = raw_vocab > 0;
    let vocab_size = raw_vocab.unsigned_abs() as usize;

    let cfg = Config {
        dim: dim as usize,
        hidden_dim: hidden_dim as usize,
        n_layers: n_layers as usize,
        n_heads: n_heads as usize,
        n_kv_heads: n_kv_heads as usize,
        vocab_size,
        seq_len: seq_len as usize,
        shared_weights,
    };

    let head_size = cfg.head_size();
    let kv_dim = cfg.kv_dim();

    let token_embedding_table = read_f32_slice(bytes, &mut offset, cfg.vocab_size * cfg.dim)?;
    let rms_att_weight = read_f32_slice(bytes, &mut offset, cfg.n_layers * cfg.dim)?;
    let wq = read_f32_slice(bytes, &mut offset, cfg.n_layers * cfg.dim * (cfg.n_heads * head_size))?;
    let wk = read_f32_slice(bytes, &mut offset, cfg.n_layers * cfg.dim * kv_dim)?;
    let wv = read_f32_slice(bytes, &mut offset, cfg.n_layers * cfg.dim * kv_dim)?;
    let wo = read_f32_slice(bytes, &mut offset, cfg.n_layers * (cfg.n_heads * head_size) * cfg.dim)?;
    let rms_ffn_weight = read_f32_slice(bytes, &mut offset, cfg.n_layers * cfg.dim)?;
    let w1 = read_f32_slice(bytes, &mut offset, cfg.n_layers * cfg.dim * cfg.hidden_dim)?;
    let w2 = read_f32_slice(bytes, &mut offset, cfg.n_layers * cfg.hidden_dim * cfg.dim)?;
    let w3 = read_f32_slice(bytes, &mut offset, cfg.n_layers * cfg.dim * cfg.hidden_dim)?;
    let rms_final_weight = read_f32_slice(bytes, &mut offset, cfg.dim)?;

    let freq_cis_bytes = cfg.seq_len * (head_size / 2) * 2 * 4;
    let wcls_bytes = if shared_weights { 0 } else { cfg.vocab_size * cfg.dim * 4 };
    let remaining = bytes.len() - offset;

    // Support both llama2.c v0 checkpoints (with freq_cis_real/imag) and v1 checkpoints (without them).
    if remaining == freq_cis_bytes + wcls_bytes {
        offset += freq_cis_bytes;
    } else if remaining != wcls_bytes {
        return Err(format!(
            "unexpected trailing byte count {}: expected {} (no freq_cis) or {} (with freq_cis)",
            remaining,
            wcls_bytes,
            freq_cis_bytes + wcls_bytes
        ));
    }

    let wcls = if shared_weights {
        None
    } else {
        Some(read_f32_slice(bytes, &mut offset, cfg.vocab_size * cfg.dim)?)
    };

    let weights = TransformerWeights {
        token_embedding_table,
        rms_att_weight,
        wq,
        wk,
        wv,
        wo,
        rms_ffn_weight,
        w1,
        w2,
        w3,
        rms_final_weight,
        wcls,
    };

    Ok((cfg, weights))
}

pub fn load_llama2_bin(path: &Path) -> Result<(Config, TransformerWeights), String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    load_llama2_bin_bytes(&bytes)
}
