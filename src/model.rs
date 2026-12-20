use std::time::Instant;

use crate::config::Config;
use crate::kv_cache::KVCache;
use crate::loader::TransformerWeights;
use crate::math::{apply_rope, matmul, rmsnorm, silu, softmax};
use crate::profiler::Profiler;
pub use crate::state::RunState;

pub struct Transformer {
    pub config: Config,
    pub weights: TransformerWeights,
}

impl Transformer {
    pub fn new(config: Config, weights: TransformerWeights) -> Self {
        Self { config, weights }
    }

    pub fn weight_bytes_per_token(&self) -> u64 {
        let c = &self.config;
        let kv_dim = c.kv_dim();
        let per_layer = c.dim * 2
            + c.dim * c.dim
            + c.dim * kv_dim * 2
            + c.dim * c.dim
            + 3 * c.dim * c.hidden_dim;
        let total = c.dim + c.n_layers * per_layer + c.dim + c.vocab_size * c.dim;
        (total * 4) as u64
    }

    pub fn forward(
        &self,
        token: usize,
        pos: usize,
        state: &mut RunState,
        kv_cache: &mut KVCache,
        mut profiler: Option<&mut Profiler>,
    ) -> Result<(), String> {
        let c = &self.config;
        if token >= c.vocab_size {
            return Err(format!("token id {} >= vocab_size {}", token, c.vocab_size));
        }
        if pos >= c.seq_len {
            return Err(format!("position {} >= seq_len {}", pos, c.seq_len));
        }

        let dim = c.dim;
        let kv_dim = c.kv_dim();
        let kv_mul = c.kv_mul();
        let hidden_dim = c.hidden_dim;
        let head_size = c.head_size();
        let inv_sqrt_head = 1.0f32 / (head_size as f32).sqrt();

        let t0 = Instant::now();
        let emb_start = token * dim;
        state.x.copy_from_slice(&self.weights.token_embedding_table[emb_start..emb_start + dim]);
        if let Some(ref mut p) = profiler {
            p.add_embed(t0.elapsed());
            p.steps += 1;
            p.bytes_read_per_token = self.weight_bytes_per_token();
        }

        for l in 0..c.n_layers {
            let t = Instant::now();
            rmsnorm(&mut state.xb, &state.x, &self.weights.rms_att_weight[l * dim..(l + 1) * dim]);
            if let Some(ref mut p) = profiler {
                p.add_rmsnorm(t.elapsed());
            }

            let t = Instant::now();
            matmul(&mut state.q, &state.xb, &self.weights.wq[l * dim * dim..(l + 1) * dim * dim]);
            matmul(kv_cache.key_slot_mut(l, pos), &state.xb, &self.weights.wk[l * dim * kv_dim..(l + 1) * dim * kv_dim]);
            matmul(kv_cache.value_slot_mut(l, pos), &state.xb, &self.weights.wv[l * dim * kv_dim..(l + 1) * dim * kv_dim]);
            if let Some(ref mut p) = profiler {
                p.add_qkv_proj(t.elapsed());
            }

            let t = Instant::now();
            apply_rope(&mut state.q, pos, head_size, 10000.0);
            apply_rope(kv_cache.key_slot_mut(l, pos), pos, head_size, 10000.0);
            if let Some(ref mut p) = profiler {
                p.add_rope(t.elapsed());
            }

            let t = Instant::now();
            state.xb.fill(0.0);
            for h in 0..c.n_heads {
                let q_head = &state.q[h * head_size..(h + 1) * head_size];
                let att_head = &mut state.att[h * c.seq_len..h * c.seq_len + pos + 1];
                let kv_off = (h / kv_mul) * head_size;

                for t_pos in 0..=pos {
                    let k_t = &kv_cache.key_at(l, t_pos)[kv_off..kv_off + head_size];
                    let score: f32 = q_head.iter().zip(k_t).map(|(a, b)| a * b).sum();
                    att_head[t_pos] = score * inv_sqrt_head;
                }
                softmax(att_head);

                let xb_head = &mut state.xb[h * head_size..(h + 1) * head_size];
                for t_pos in 0..=pos {
                    let a = att_head[t_pos];
                    let v_t = &kv_cache.value_at(l, t_pos)[kv_off..kv_off + head_size];
                    for (dst, &v) in xb_head.iter_mut().zip(v_t) {
                        *dst += a * v;
                    }
                }
            }
            if let Some(ref mut p) = profiler {
                p.add_attention(t.elapsed());
            }

            let t = Instant::now();
            matmul(&mut state.xb2, &state.xb, &self.weights.wo[l * dim * dim..(l + 1) * dim * dim]);
            for (x, &dx) in state.x.iter_mut().zip(&state.xb2) {
                *x += dx;
            }
            if let Some(ref mut p) = profiler {
                p.add_o_proj(t.elapsed());
            }

            let t = Instant::now();
            rmsnorm(&mut state.xb, &state.x, &self.weights.rms_ffn_weight[l * dim..(l + 1) * dim]);
            if let Some(ref mut p) = profiler {
                p.add_rmsnorm(t.elapsed());
            }

            let t = Instant::now();
            matmul(&mut state.hb, &state.xb, &self.weights.w1[l * dim * hidden_dim..(l + 1) * dim * hidden_dim]);
            matmul(&mut state.hb2, &state.xb, &self.weights.w3[l * dim * hidden_dim..(l + 1) * dim * hidden_dim]);
            for (h1, &h3) in state.hb.iter_mut().zip(&state.hb2) {
                *h1 = silu(*h1) * h3;
            }
            matmul(&mut state.xb, &state.hb, &self.weights.w2[l * hidden_dim * dim..(l + 1) * hidden_dim * dim]);
            for (x, &dx) in state.x.iter_mut().zip(&state.xb) {
                *x += dx;
            }
            if let Some(ref mut p) = profiler {
                p.add_ffn(t.elapsed());
            }
        }

        let t = Instant::now();
        state.xb.copy_from_slice(&state.x);
        rmsnorm(&mut state.x, &state.xb, &self.weights.rms_final_weight);
        if let Some(ref mut p) = profiler {
            p.add_rmsnorm(t.elapsed());
        }

        let t = Instant::now();
        let wcls = self.weights.wcls.as_deref().unwrap_or(&self.weights.token_embedding_table);
        matmul(&mut state.logits, &state.x, wcls);
        if let Some(ref mut p) = profiler {
            p.add_lm_head(t.elapsed());
        }
        Ok(())
    }
}
