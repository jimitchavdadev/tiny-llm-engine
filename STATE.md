# Project State — `tiny-llm-engine`

- **Status**: Phase 1 Complete (Scaffold, docs, skills on `main`; ready to branch for Phase 2–4)
- **Active Branch**: `main`
- **Last Verified Command**: `npx skills add` audit checks passed
- **Folder Size Cap**: < 1 GB (currently < 1 MB)

## Where We Left Off
Project scaffold, documentation, and local skills (`rust-best-practices`, `memory-hierarchy-and-caches`, `simd-intrinsics`, `floating-point`, `universal-scalability-law`) are ready. Next step is branching from `main` to build the pure-Rust weight loaders, tokenizer, transformer forward pass with KV cache, and profiler.

## Resume Checklist
1. Read `PLAN.md` and check current git branch (`git status && git branch -a`).
2. Run `cargo test` to verify unit & integration tests.
3. Run `./scripts/download_weights.sh` if `weights/stories15M.bin` is not present locally, then run `--profile`.
