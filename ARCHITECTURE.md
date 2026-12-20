# System architecture

`tiny-llm-engine` separates checkpoint parsing, token encoding, state buffers, and transformer math into independent modules under `src/` with zero external crate dependencies.

## System design and decode flow

Each decode step transforms one token ID and sequence position `pos` into next-token logits while appending one key vector and one value vector per layer to `KVCache`:

```
token_id, pos
   |
   v
token_embedding_table[token_id] ---> state.x
   |
   +--> for layer in 0..n_layers:
          1. rmsnorm(x, rms_att_weight) -----------> state.xb
          2. wq * xb -> state.q; wk * xb -> kv_cache.K[layer, pos]; wv * xb -> kv_cache.V[layer, pos]
          3. apply_rope(state.q, pos); apply_rope(K[layer, pos], pos)
          4. multi-head / GQA causal attention over K[layer, 0..=pos], V[layer, 0..=pos] -> state.xb
          5. wo * xb + state.x -> state.x  (residual)
          6. rmsnorm(x, rms_ffn_weight) -> state.xb
          7. w2 * (silu(w1 * xb) * (w3 * xb)) + state.x -> state.x  (SwiGLU + residual)
   |
   v
rmsnorm(x, rms_final_weight) ---> wcls * xb ---> state.logits ---> Sampler ---> next_token
```

Prompt tokens are fed sequentially through `Transformer::forward` using teacher forcing until the prompt ends, after which `Sampler::sample` selects subsequent tokens from `state.logits`.

## Code architecture

| File | Responsibility | Key symbols |
|---|---|---|
| `src/config.rs` | Hyperparameters and head geometry helpers | `Config`, `head_size`, `kv_dim`, `kv_mul` |
| `src/loader.rs` | Llama-2 binary checkpoint parser | `TransformerWeights`, `load_llama2_bin_bytes` |
| `src/safetensors/mod.rs` | SafeTensors header and `F32`/`F16`/`BF16` reader | `SafeTensorsFile`, `DType`, `f16_to_f32` |
| `src/safetensors/json.rs` | Minimal recursive-descent JSON object parser | `parse_json_object`, `JsonVal` |
| `src/tokenizer.rs` | Binary BPE vocabulary loader, encoder, decoder | `Tokenizer` |
| `src/math.rs` | Vector and matrix kernels | `rmsnorm`, `softmax`, `matmul`, `apply_rope`, `silu` |
| `src/kv_cache.rs` | Contiguous per-layer key and value storage | `KVCache` |
| `src/state.rs` | Pre-allocated scratch activations | `RunState` |
| `src/model.rs` | Transformer block execution and timing hooks | `Transformer::forward` |
| `src/sampler.rs` | Greedy, temperature, and top-p sampling | `Sampler`, `argmax` |
| `src/profiler.rs` | Stage nanosecond aggregation and bandwidth report | `Profiler` |
| `src/cli.rs` | Argument parser | `parse_cli` / `parse_args`, `CliArgs` |
| `src/main.rs` | Generation loop and CLI dispatch | `main` |

## Binary formats and memory layout

The `.bin` loader reads a 28-byte little-endian `i32` header (`dim`, `hidden_dim`, `n_layers`, `n_heads`, `n_kv_heads`, `vocab_size`, `seq_len`), where a positive `vocab_size` indicates weight tying between `token_embedding_table` and the classifier head. Based on remaining byte count, `load_llama2_bin_bytes` accepts both legacy v0 files containing `freq_cis_real` and `freq_cis_imag` tables (such as `stories15M.bin`, `60,816,028` bytes) and v1 files without precomputed frequency tables.

`KVCache` allocates two flat `Vec<f32>` buffers sized `n_layers * seq_len * kv_dim`, indexed at `layer * seq_len * kv_dim + pos * kv_dim`. Grouped-query attention maps query head `h` to KV head `h / (n_heads / n_kv_heads)`, matching `llama2.c` layout without duplicating key or value heads in memory.

## Design choices and known limits

- **Owned `Vec<f32>` buffers over `mmap`**: Reading weights into aligned `Vec<f32>` keeps all file formats uniform (`loader.rs` and `safetensors/`) without `unsafe` pointer casting. The cost is one upfront copy at startup (`~56 ms` for `stories15M.bin`).
- **Four-way unrolled scalar `matmul`**: `src/math.rs` unrolls inner dot products by 4 elements to aid compiler auto-vectorization without platform intrinsics. Single-threaded decode still hits the memory-bandwidth ceiling on larger vocabularies (`lm_head` alone reads `32,000 * 288 * 4` bytes per token).
- **SafeTensors scope**: `SafeTensorsFile` decodes `F32`, `F16`, and `BF16` tensors into `f32` and exposes CLI inspection (`--inspect-safetensors`), while full HuggingFace config JSON mapping to `TransformerWeights` is left out of scope.
