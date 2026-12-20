# Project State — `tiny-llm-engine`

- **Status**: Phases 1–4 Complete, verified on real `stories15M.bin` weights, and merged to `main`
- **Active Branch**: `main` (merged from `feat/implementation-phases`)
- **Last Verified Commands**:
  - `cargo test`: 4/4 passed (`test_math_kernels`, `test_bpe_tokenizer_roundtrip`, `test_safetensors_f32_f16_bf16`, `test_synthetic_llama2_bin_forward_and_kv_cache`)
  - `cargo run --release -- --model weights/stories15M.bin --tokenizer weights/tokenizer.bin --prompt "Once upon a time" --steps 64 --temp 0.0 --profile`: 100.65 tok/s (~6.13 GB/s effective weight BW; 97.7% in linear matmul projections, with `lm_head` at 58.4% and `ffn` at 26.2%)
- **Folder Size Cap**: < 1 GB (check with `du -sh .`)

## Where We Left Off
Core pure-Rust inference engine (Llama-2 `.bin` + SafeTensors loaders, BPE tokenizer, RoPE/GQA/SwiGLU forward pass, KV cache, sampler, and stage profiler) is complete and verified against `stories15M.bin`.

## Resume Checklist & Next Ideas
1. Run `cargo test` and `./scripts/download_weights.sh` to reproduce the baseline profiler report.
2. Next optimization ideas: multi-threaded `matmul` across output rows (`std::thread::scope`), explicit AVX2/NEON SIMD dot products, and `Q8_0` int8 weight quantization to break the single-thread memory-bandwidth bottleneck (~6.13 GB/s -> multi-core RAM saturation).
