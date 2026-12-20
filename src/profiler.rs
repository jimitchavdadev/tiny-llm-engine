use std::time::Duration;

#[derive(Debug, Default, Clone)]
pub struct Profiler {
    pub steps: usize,
    pub embed_ns: u64,
    pub rmsnorm_ns: u64,
    pub qkv_proj_ns: u64,
    pub rope_ns: u64,
    pub attention_ns: u64,
    pub o_proj_ns: u64,
    pub ffn_ns: u64,
    pub lm_head_ns: u64,
    pub sample_ns: u64,
    pub bytes_read_per_token: u64,
}

impl Profiler {
    pub fn total_ns(&self) -> u64 {
        self.embed_ns
            + self.rmsnorm_ns
            + self.qkv_proj_ns
            + self.rope_ns
            + self.attention_ns
            + self.o_proj_ns
            + self.ffn_ns
            + self.lm_head_ns
            + self.sample_ns
    }

    pub fn add_embed(&mut self, d: Duration) {
        self.embed_ns += d.as_nanos() as u64;
    }
    pub fn add_rmsnorm(&mut self, d: Duration) {
        self.rmsnorm_ns += d.as_nanos() as u64;
    }
    pub fn add_qkv_proj(&mut self, d: Duration) {
        self.qkv_proj_ns += d.as_nanos() as u64;
    }
    pub fn add_rope(&mut self, d: Duration) {
        self.rope_ns += d.as_nanos() as u64;
    }
    pub fn add_attention(&mut self, d: Duration) {
        self.attention_ns += d.as_nanos() as u64;
    }
    pub fn add_o_proj(&mut self, d: Duration) {
        self.o_proj_ns += d.as_nanos() as u64;
    }
    pub fn add_ffn(&mut self, d: Duration) {
        self.ffn_ns += d.as_nanos() as u64;
    }
    pub fn add_lm_head(&mut self, d: Duration) {
        self.lm_head_ns += d.as_nanos() as u64;
    }
    pub fn add_sample(&mut self, d: Duration) {
        self.sample_ns += d.as_nanos() as u64;
    }

    pub fn format_report(&self) -> String {
        let total = self.total_ns().max(1);
        let total_ms = total as f64 / 1_000_000.0;
        let tok_s = if total > 0 {
            self.steps as f64 / (total as f64 / 1_000_000_000.0)
        } else {
            0.0
        };
        let total_gb = (self.bytes_read_per_token as f64 * self.steps as f64) / 1e9;
        let bw_gbs = total_gb / (total as f64 / 1_000_000_000.0).max(1e-9);

        let stages = [
            ("embed", self.embed_ns),
            ("rmsnorm", self.rmsnorm_ns),
            ("qkv_proj", self.qkv_proj_ns),
            ("rope", self.rope_ns),
            ("attention", self.attention_ns),
            ("o_proj", self.o_proj_ns),
            ("ffn", self.ffn_ns),
            ("lm_head", self.lm_head_ns),
            ("sample", self.sample_ns),
        ];

        let mut out = String::new();
        out.push_str(&format!(
            "\n=== Profiler Report ({} steps, {:.2} ms total, {:.2} tok/s, ~{:.2} GB/s effective weight BW) ===\n",
            self.steps, total_ms, tok_s, bw_gbs
        ));
        for (name, ns) in stages {
            let pct = (ns as f64 * 100.0) / total as f64;
            let us_per_tok = (ns as f64 / 1_000.0) / self.steps.max(1) as f64;
            out.push_str(&format!("  {:<10} {:>8.1} us/tok ({:>5.1}%)\n", name, us_per_tok, pct));
        }
        let matmul_pct = ((self.qkv_proj_ns + self.o_proj_ns + self.ffn_ns + self.lm_head_ns) as f64
            * 100.0)
            / total as f64;
        out.push_str(&format!(
            "Diagnosis: Linear matmul projections account for {:.1}% of decode time (memory-bandwidth bound on single-batch token decode).\n",
            matmul_pct
        ));
        out
    }
}
