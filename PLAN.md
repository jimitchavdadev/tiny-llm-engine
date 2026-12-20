# Implementation Plan — `tiny-llm-engine`

## Phase 1: Scaffold, Docs & Skills
- [x] Initialize standalone git repo and GitHub remote
- [x] Install project-local skills from `skills.sh`
- [x] Write `README.md`, `PLAN.md`, `STATE.md`, `AGENTS.md`

## Phase 2: Binary & SafeTensors Weight Loaders + Tokenizer
- [x] Llama-2 `.bin` header + float32 weight loader (supports v0 `freq_cis` and v1 checkpoints + weight tying)
- [x] SafeTensors JSON header + `f32`/`f16`/`bf16` decoder
- [x] BPE `tokenizer.bin` loader + greedy BPE encoder & UTF-8 / `<0xXX>` decoder

## Phase 3: Transformer Forward Pass, Attention & KV Cache
- [x] `rmsnorm`, `softmax` (numerically stable), `matmul` (4-way unrolled row-major matrix-vector)
- [x] `RoPE` rotary embeddings, causal multi-head / GQA attention, SwiGLU FFN
- [x] Pre-allocated `KVCache` + `Sampler` (argmax, temperature, top-p)

## Phase 4: Profiler, Real Model Inference & Optimization
- [x] Per-operator `Profiler` (stage timings, tok/s, effective GB/s bandwidth)
- [x] Weight download script for `stories15M.bin` (~58 MB) + real CPU inference & profiling report
- [x] Unit tests for kernels, KV cache equivalence, SafeTensors, and BPE tokenizer
