# Implementation Plan — `tiny-llm-engine`

## Phase 1: Scaffold, Docs & Skills
- [x] Initialize standalone git repo and GitHub remote
- [x] Install project-local skills from `skills.sh`
- [x] Write `README.md`, `PLAN.md`, `STATE.md`, `AGENTS.md`

## Phase 2: Binary & SafeTensors Weight Loaders + Tokenizer
- [ ] Llama-2 `.bin` header + float32 weight loader (with weight tying support)
- [ ] SafeTensors JSON header + `f32`/`f16`/`bf16` decoder
- [ ] BPE `tokenizer.bin` loader + greedy BPE encoder & UTF-8 decoder

## Phase 3: Transformer Forward Pass, Attention & KV Cache
- [ ] `rmsnorm`, `softmax` (numerically stable), `matmul` (row-major matrix-vector)
- [ ] `RoPE` rotary embeddings, causal multi-head / GQA attention, SwiGLU FFN
- [ ] Pre-allocated `KVCache` + `Sampler` (argmax, temperature, top-p)

## Phase 4: Profiler, Real Model Inference & Optimization
- [ ] Per-operator `Profiler` (stage timings, tok/s, effective GB/s bandwidth)
- [ ] Weight download script for `stories15M.bin` (< 65 MB) + real CPU inference & profiling report
- [ ] Unit tests for kernels, KV cache equivalence (cached vs full recompute), and checkpoint roundtrip
