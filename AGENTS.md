# AGENTS.md — `tiny-llm-engine`

## Resume Protocol
When opening this repository in a new session:
1. Read `STATE.md` and `PLAN.md` immediately to resume from the exact checkpoint.
2. Check `git status` and `git branch -a`.

## Rules
- **No PyTorch / No ML Frameworks**: Zero runtime bindings to PyTorch, TensorFlow, ONNX, candle, or llama.cpp. Math kernels, loaders, attention, and KV cache must be pure Rust.
- **Branching**: Never commit directly to `main`. Implement phases on a feature branch, test, then merge into `main`.
- **Self-Contained Isolation**: Keep everything inside this directory; never share code/weights/scripts with sibling projects.
- **Size Cap**: Keep total directory size strictly under **1 GB** (`du -sh .`). Do not commit large model binary weights to git (`.gitignore` excludes `weights/*.bin`, `weights/*.safetensors`).

## Installed Local Skills (`.agents/skills/`)
- `rust-best-practices`
- `memory-hierarchy-and-caches`
- `simd-intrinsics`
- `floating-point`
- `universal-scalability-law`
- `e2e-testing-patterns`
- `technical-writing`
