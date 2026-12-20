use crate::math::softmax;

#[derive(Debug, Clone)]
pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    rng_state: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_p,
            rng_state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let val = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (val as f32) / 16_777_216.0f32
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> usize {
        if self.temperature <= 0.0 {
            return argmax(logits);
        }
        for v in logits.iter_mut() {
            *v /= self.temperature;
        }
        softmax(logits);
        let coin = self.next_f32();
        if self.top_p <= 0.0 || self.top_p >= 1.0 {
            sample_mult(logits, coin)
        } else {
            sample_top_p(logits, self.top_p, coin)
        }
    }
}

pub fn argmax(logits: &[f32]) -> usize {
    let mut best_i = 0;
    let mut best_v = logits[0];
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn sample_mult(probs: &[f32], coin: f32) -> usize {
    let mut cdf = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if coin < cdf {
            return i;
        }
    }
    probs.len() - 1
}

fn sample_top_p(probs: &[f32], topp: f32, coin: f32) -> usize {
    let cutoff = (1.0f32 - topp) / ((probs.len() - 1).max(1) as f32);
    let mut candidates: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p >= cutoff)
        .map(|(i, &p)| (i, p))
        .collect();

    if candidates.is_empty() {
        return argmax(probs);
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut cumulative = 0.0f32;
    let mut last_idx = candidates.len() - 1;
    for (i, &(_, p)) in candidates.iter().enumerate() {
        cumulative += p;
        if cumulative > topp {
            last_idx = i;
            break;
        }
    }

    let r = coin * cumulative;
    let mut cdf = 0.0f32;
    for &(tok, p) in &candidates[..=last_idx] {
        cdf += p;
        if r < cdf {
            return tok;
        }
    }
    candidates[last_idx].0
}
