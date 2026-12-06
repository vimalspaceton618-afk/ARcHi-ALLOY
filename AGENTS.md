# Codex engineering instructions for ARcHi ALLOY-RS

This repository is a Rust-first foundation-model research-training runtime.
Do not claim GPU, distributed, BF16, CUDA, ROCm or 131B training until
implemented, benchmarked and independently validated.

## Existing implementation
- Tiny FP64 CPU TARS-like attention + top-K SwiGLU MoE, scalar autodiff, AdamW,
  masked next-token loss, checkpoint/restart and CLI.
- ADA-Datasets v0.4 remains the authority for source rights, deterministic
  splits, packing, original BPE tokenizer IDs, benchmark holdouts and governance.
- tools/export_ada_packed.py uses the official verified TrainingRelease reader
  and emits immutable token IDs and loss masks only (no raw training documents).
- Rust packed.rs verifies a separately pinned export SHA and source release SHA,
  token ranges, special-token masks, all split digests and active target counts.
- Rust CLI invokes official ADA governance checks before training and again
  before checkpoint publication; this uses Python only as a verification bridge.
- The CPU oracle is deliberately limited to context 32 and vocabulary 512.
  Reject larger inputs; never silently remap original ADA token IDs.

## Invariants and validation
1. Inspect current source in main and reproduce failures before changing code.
2. Run cargo fmt --all -- --check, cargo test --workspace --all-targets,
   and cargo clippy --workspace --all-targets -- -D warnings.
3. Run GitHub Actions' synthetic ADA release export and packed-token training.
4. Validation and test splits must never enter the optimizer training loop.
5. Private input data, credentials and training weights never enter Git history.
6. Do not launch paid GPUs or large jobs without operator approval.
7. Do not merge while current-head CI is failing or incomplete.
8. Use a feature branch, review diff, and squash merge passing PRs.

## Next implementation milestone
- Numerical forward/backward parity against the actual Python TARS neural
  source, especially layer layout, RMSNorm, MoE routing and auxiliary loss.
- Scalable Rust Arrow/Parquet reader for complete immutable ADA v0.4 packed
  releases without reading entire shards into memory.
- Feature-gated Burn/CubeCL GPU backend with CPU parity, then NVIDIA CUDA and
  AMD ROCm benchmarks. BF16/FP32 and expert-parallel collectives only after
  hardware tests and deterministic restart verification.
- Explicit TP/PP/EP/DP ownership semantics and failure-injected communication.

131,687,321,600 is the projected TARS source parameter formula, not a
verified ALLOY distributed model count or trained checkpoint.

## Gate-0 parity reference

Run the `tars-reference-parity` GitHub Actions job, which downloads the exact pinned
Python TARS `neural.py` source and compares loss, gradients and the AdamW step
with the Rust CPU model. One small configuration passing is not a proof of
universal source equivalence. Keep all future Cuda/ROCm kernels behind the same
parity checks, and preserve the original BPE IDs and masks.

## v0.5 backend rules

Only cpu-oracle is a verified TARS training backend. Burn Flex is an opt-in
CPU tensor-autodiff probe; it must never be advertised as TARS training.
CUDA/ROCm, BF16 and distributed training remain unsupported and must fail
closed. The coordinator retains data governance and cursor ownership and
may advance only after a backend optimizer step completes. Run the default
CPU, pinned Python TARS parity and opt-in Burn Flex CI jobs before merging.

## v0.6 Burn TARS feature

The optional burn_tars.rs graph reproduces tiny TARS attention/MoE using
Burn f32 tensor autodiff for scientific reference. Run its Rust and pinned
Python parity fixtures. Do not advertise it as a Burn training backend:
optimizer integration, tie-policy equivalence, BF16, CUDA, ROCm and distributed
recovery remain separate validation gates.

## v0.7 opt-in Burn Flex CPU training

The native governed ADA trainer may select --backend burn-flex only when
built with --features burn-flex. The tiny TARS f32 Burn graph computes
gradients, and ALLOY f64 host AdamW applies the optimizer step after
independent oracle checks. New v4 checkpoints pin backend identity;
never silently resume a Burn checkpoint as CPU or vice versa. Keep
synthetic ADA CI, exact disk restart, held-out evaluation and
governance/quarantine checks. This is not CUDA/ROCm/BF16, multi-GPU,
native Burn tensor optimizer or large-scale training.

## v0.8 CPU backend rules (supersede historical capability descriptions above)


Keep the default FP64 oracle, opt-in Burn Flex graph with host FP64 AdamW
(v4), and opt-in Burn Flex tensor FP32 AdamW (v5) distinct. Never migrate
a checkpoint implicitly. Run locked workspace tests and Clippy both with
and without `--features burn-flex`. Preserve all 15 pinned Python comparisons,
including exact route and clock checks, and the synthetic ADA interrupted
restart, quarantine and held-out checks. The coordinator owns governance
and cursor advancement. Keep device requests explicit and fail closed.
