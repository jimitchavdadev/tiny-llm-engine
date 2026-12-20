# tiny-llm-engine

A pure **Rust** tiny LLM inference engine built from scratch — zero PyTorch, zero ONNX Runtime, zero external ML frameworks at runtime.

## Why Rust?
- Explicit memory layout (`Vec<f32>`, contiguous row-major slices, pre-allocated KV cache buffers) with zero GC pauses.
- Safe slice/bounds abstractions alongside tight SIMD/cache-friendly matrix-vector kernels.
- Built-in high-resolution per-stage profiler (`Instant::now()`) measuring exact microsecond breakdowns across embedding, RMSNorm, QKV projection, RoPE, attention, FFN, logits, and sampling.
- Tiny binary (< 5 MB release) keeping the project well below the 1 GB folder cap (weights are `.gitignore`d and fetched on demand via script).

## Architecture
- **Weight Loader**:
  - Native Llama-2 `.bin` checkpoint & BPE `tokenizer.bin` loader (compatible with Karpathy `llama2.c` open tiny checkpoints such as `stories15M.bin`, ~58 MB).
  - Standalone `safetensors` header + `f32`/`f16`/`bf16` tensor reader for HuggingFace tiny open checkpoints.
- **Transformer Forward Pass**:
  - Token embedding lookup
  - `RMSNorm`
  - Causal Multi-Head / Grouped-Query Attention with Rotary Positional Embeddings (`RoPE`)
  - Pre-allocated layer-wise `KV Cache` (`[layer][seq][kv_dim]`)
  - SwiGLU Feed-Forward Network (`w1`, `w2`, `w3`)
  - Classifier (`lm_head`) + greedy / temperature / top-p sampling
- **Built-in Profiler**:
  - Stage-by-stage latency, percentage breakdown, tokens/sec, and estimated memory bandwidth (GB/s) to empirically diagnose why naive CPU inference is memory-bandwidth bound.

## Quickstart
```bash
cargo test
./scripts/download_weights.sh   # downloads stories15M.bin (~58 MB) + tokenizer.bin (~500 KB) into weights/
cargo run --release -- --model weights/stories15M.bin --tokenizer weights/tokenizer.bin --prompt "Once upon a time" --steps 64 --profile
```

## Git Workflow
- Never commit directly to `main`.
- Implement phases on a feature branch, verify tests and profiler run, then merge into `main`.
