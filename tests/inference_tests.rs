use tiny_llm_engine::config::Config;
use tiny_llm_engine::kv_cache::KVCache;
use tiny_llm_engine::loader::load_llama2_bin_bytes;
use tiny_llm_engine::math::{apply_rope, matmul, rmsnorm, softmax};
use tiny_llm_engine::model::{RunState, Transformer};
use tiny_llm_engine::profiler::Profiler;
use tiny_llm_engine::safetensors::{f16_to_f32, SafeTensorsFile};
use tiny_llm_engine::sampler::Sampler;
use tiny_llm_engine::tokenizer::Tokenizer;

fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn test_math_kernels() {
    let x = [3.0f32, 4.0];
    let w = [1.0f32, 2.0];
    let mut out = [0.0f32; 2];
    rmsnorm(&mut out, &x, &w);
    // mean(9, 16) = 12.5, inv_rms ~ 1/sqrt(12.5) = 0.2828427
    assert!(approx_eq(out[0], 3.0 / 12.5f32.sqrt(), 1e-4));
    assert!(approx_eq(out[1], 2.0 * 4.0 / 12.5f32.sqrt(), 1e-4));

    let mut sm = [1.0f32, 2.0, 3.0];
    softmax(&mut sm);
    let sum: f32 = sm.iter().sum();
    assert!(approx_eq(sum, 1.0, 1e-6));
    assert!(sm[2] > sm[1] && sm[1] > sm[0]);

    let mat = [
        1.0, 2.0, 3.0, 4.0, 5.0,
        2.0, 0.0, -1.0, 1.0, 3.0,
    ];
    let vec = [1.0, 1.0, 2.0, 0.0, -1.0];
    let mut mv = [0.0f32; 2];
    matmul(&mut mv, &vec, &mat);
    assert!(approx_eq(mv[0], 1.0 + 2.0 + 6.0 - 5.0, 1e-6));
    assert!(approx_eq(mv[1], 2.0 - 2.0 - 3.0, 1e-6));

    let mut rope_v = [1.0f32, 0.0, 0.0, 1.0];
    apply_rope(&mut rope_v, 0, 4, 10000.0);
    // pos=0 means cos(0)=1, sin(0)=0 -> unchanged
    assert!(approx_eq(rope_v[0], 1.0, 1e-6));
    assert!(approx_eq(rope_v[3], 1.0, 1e-6));
}

#[test]
fn test_safetensors_f32_f16_bf16() {
    let header = br#"{"w_f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"w_bf16":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]},"w_f16":{"dtype":"F16","shape":[2],"data_offsets":[12,16]}}"#;
    let mut raw = Vec::new();
    raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
    raw.extend_from_slice(header);

    raw.extend_from_slice(&1.5f32.to_le_bytes());
    raw.extend_from_slice(&(-2.25f32).to_le_bytes());

    let bf_a: u16 = (3.5f32.to_bits() >> 16) as u16;
    let bf_b: u16 = ((-0.5f32).to_bits() >> 16) as u16;
    raw.extend_from_slice(&bf_a.to_le_bytes());
    raw.extend_from_slice(&bf_b.to_le_bytes());

    // IEEE 754 F16: 1.0 = 0x3C00, -2.0 = 0xC000
    raw.extend_from_slice(&0x3C00u16.to_le_bytes());
    raw.extend_from_slice(&0xC000u16.to_le_bytes());

    let st = SafeTensorsFile::from_bytes(raw).unwrap();
    assert_eq!(st.tensor_as_f32("w_f32").unwrap(), vec![1.5, -2.25]);
    assert_eq!(st.tensor_as_f32("w_bf16").unwrap(), vec![3.5, -0.5]);
    assert_eq!(st.tensor_as_f32("w_f16").unwrap(), vec![1.0, -2.0]);
    assert!(approx_eq(f16_to_f32(0x3C00), 1.0, 1e-6));
}

#[test]
fn test_synthetic_llama2_bin_forward_and_kv_cache() {
    // Build a deterministic tiny Llama2 binary checkpoint in memory (v1 layout, GQA enabled: 4 Q heads, 2 KV heads)
    let dim = 8usize;
    let hidden_dim = 16usize;
    let n_layers = 2usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let vocab_size = 12usize;
    let seq_len = 8usize;

    let mut bytes = Vec::new();
    for v in [dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len] {
        bytes.extend_from_slice(&(v as i32).to_le_bytes());
    }

    let kv_dim = (dim * n_kv_heads) / n_heads;
    let total_floats = vocab_size * dim
        + n_layers * dim
        + n_layers * dim * dim
        + n_layers * dim * kv_dim * 2
        + n_layers * dim * dim
        + n_layers * dim
        + n_layers * dim * hidden_dim * 2
        + n_layers * hidden_dim * dim
        + dim;

    for idx in 0..total_floats {
        let val = (((idx % 17) as f32) - 8.0) * 0.03;
        bytes.extend_from_slice(&val.to_le_bytes());
    }

    let (cfg, weights) = load_llama2_bin_bytes(&bytes).unwrap();
    assert_eq!(cfg, Config {
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        vocab_size,
        seq_len,
        shared_weights: true,
    });

    let model = Transformer::new(cfg.clone(), weights);
    let mut state1 = RunState::new(&cfg);
    let mut kv1 = KVCache::new(cfg.n_layers, cfg.seq_len, cfg.kv_dim());
    let mut prof = Profiler::default();

    model.forward(1, 0, &mut state1, &mut kv1, Some(&mut prof)).unwrap();
    model.forward(3, 1, &mut state1, &mut kv1, Some(&mut prof)).unwrap();
    let logits_a = state1.logits.clone();

    // Fresh run with identical inputs must match bit-for-bit
    let mut state2 = RunState::new(&cfg);
    let mut kv2 = KVCache::new(cfg.n_layers, cfg.seq_len, cfg.kv_dim());
    model.forward(1, 0, &mut state2, &mut kv2, None).unwrap();
    model.forward(3, 1, &mut state2, &mut kv2, None).unwrap();
    assert_eq!(logits_a, state2.logits);
    assert_eq!(prof.steps, 2);
    assert!(prof.total_ns() > 0);

    let mut sampler = Sampler::new(0.0, 0.9, 123);
    let tok = sampler.sample(&mut state2.logits);
    assert!(tok < vocab_size);
}

#[test]
fn test_bpe_tokenizer_roundtrip() {
    let entries = [
        ("", 0.0f32),
        ("<s>", 0.0),
        ("</s>", 0.0),
        (" ", 0.0),
        ("h", -1.0),
        ("i", -1.0),
        ("hi", 5.0),
    ];
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&4i32.to_le_bytes()); // max_token_length
    for (s, score) in entries {
        bytes.extend_from_slice(&score.to_le_bytes());
        bytes.extend_from_slice(&(s.len() as i32).to_le_bytes());
        bytes.extend_from_slice(s.as_bytes());
    }
    let tok = Tokenizer::from_bytes(&bytes, entries.len()).unwrap();
    let ids = tok.encode("hi", true, false);
    assert_eq!(ids, vec![1, 3, 6]); // BOS, space, merged "hi"
    assert_eq!(tok.decode(1, 3), "");
    assert_eq!(tok.decode(3, 6), "hi");
}
