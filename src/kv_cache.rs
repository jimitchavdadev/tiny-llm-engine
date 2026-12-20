#[derive(Debug, Clone)]
pub struct KVCache {
    pub n_layers: usize,
    pub seq_len: usize,
    pub kv_dim: usize,
    pub key_cache: Vec<f32>,
    pub value_cache: Vec<f32>,
}

impl KVCache {
    pub fn new(n_layers: usize, seq_len: usize, kv_dim: usize) -> Self {
        let total = n_layers * seq_len * kv_dim;
        Self {
            n_layers,
            seq_len,
            kv_dim,
            key_cache: vec![0.0; total],
            value_cache: vec![0.0; total],
        }
    }

    pub fn clear(&mut self) {
        self.key_cache.fill(0.0);
        self.value_cache.fill(0.0);
    }

    #[inline]
    pub fn key_slot_mut(&mut self, layer: usize, pos: usize) -> &mut [f32] {
        let offset = layer * self.seq_len * self.kv_dim + pos * self.kv_dim;
        &mut self.key_cache[offset..offset + self.kv_dim]
    }

    #[inline]
    pub fn value_slot_mut(&mut self, layer: usize, pos: usize) -> &mut [f32] {
        let offset = layer * self.seq_len * self.kv_dim + pos * self.kv_dim;
        &mut self.value_cache[offset..offset + self.kv_dim]
    }

    #[inline]
    pub fn key_at(&self, layer: usize, pos: usize) -> &[f32] {
        let offset = layer * self.seq_len * self.kv_dim + pos * self.kv_dim;
        &self.key_cache[offset..offset + self.kv_dim]
    }

    #[inline]
    pub fn value_at(&self, layer: usize, pos: usize) -> &[f32] {
        let offset = layer * self.seq_len * self.kv_dim + pos * self.kv_dim;
        &self.value_cache[offset..offset + self.kv_dim]
    }
}
