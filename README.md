# tiny-llm-engine

`tiny-llm-engine` is a standalone transformer inference engine written in Rust using only the standard library. It loads Llama-family binary checkpoints and SafeTensors files directly into memory, executes causal attention with rotary position embeddings and a pre-allocated KV cache, and measures per-operator latency across every decode step.

Read [ARCHITECTURE.md](ARCHITECTURE.md) for the tensor layouts, forward-pass data flow, module boundaries, and profiling methodology.

## Purpose and scope

Most inference tutorials rely on Python runtimes or C++ tensor libraries that hide the memory access cost of autoregressive decoding. This project isolates the inference path into readable Rust modules so every matrix-vector multiply, normalization step, and KV cache lookup can be timed directly.

The engine targets single-batch CPU execution on small open checkpoints such as `stories15M.bin` (15M parameters, 6 layers, 6 heads, 288 model dimension, 32,000 vocabulary). It does not implement batched prefill, tensor parallelism, GPU kernels, or quantized `Q8_0` weights.

## Build and quickstart

Requirements: Rust toolchain (`rustc` and `cargo`, edition 2021) and `curl` for downloading sample weights.

```bash
cargo build --release
./scripts/download_weights.sh
cargo run --release -- --model weights/stories15M.bin --tokenizer weights/tokenizer.bin --prompt "Once upon a time" --steps 64 --temp 0.0 --profile
```

## CLI reference

| Flag | Default | Description |
|---|---|---|
| `--model`, `-m` | required | Path to a Llama-2 `.bin` checkpoint |
| `--tokenizer`, `-z` | required | Path to a BPE `tokenizer.bin` file |
| `--prompt`, `-p` | `"Once upon a time"` | Initial text prompt |
| `--steps`, `-n` | `64` | Maximum generation steps (clamped to `seq_len`) |
| `--temp`, `-t` | `0.0` | Sampling temperature; `0.0` selects greedy argmax |
| `--top-p` | `0.9` | Nucleus probability cutoff when `--temp > 0` |
| `--seed` | `42` | Seed for the `xorshift64*` sampler |
| `--profile` | off | Print stage timings and effective bandwidth to stderr |
| `--inspect-safetensors` | none | Print tensor names, dtypes, and shapes from a `.safetensors` file and exit |

## Verification and measured baseline

Run the unit and CLI integration tests:

```bash
cargo test
```

The test suite verifies RMSNorm, softmax, unrolled matmul, RoPE at position 0, SafeTensors `F32`/`F16`/`BF16` decoding, synthetic multi-layer GQA forward passes with KV cache determinism, BPE token roundtrips, and CLI execution.

Running `stories15M.bin` in release mode on an Intel Core i5-8350U (64 greedy steps, single thread) yielded:

- Wall time: `635.85 ms` (`100.65 tok/s`, `~6.13 GB/s` effective weight bandwidth)
- `lm_head`: `5792.5 us/tok` (`58.4%`)
- `ffn`: `2595.1 us/tok` (`26.2%`)
- `qkv_proj`: `983.0 us/tok` (`9.9%`)
- `o_proj`: `324.7 us/tok` (`3.3%`)
- `attention`: `108.3 us/tok` (`1.1%`)
- `rope`, `rmsnorm`, `sample`, `embed`: `1.1%` combined

Linear projections account for `97.7%` of decode latency because every generated token streams roughly `60.8 MB` of `f32` weights once through CPU caches without weight reuse across a batch.
