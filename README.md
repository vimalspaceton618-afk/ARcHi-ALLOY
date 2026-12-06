# ARcHi ALLOY-RS

**Adaptive Learning, Orchestration & Yield Engine.** A Rust-first, correctness-led training runtime for [ARcHi's ADA and TARS research](https://github.com/vimalspaceton618-afk/ADA).

> **Current status: v0.7.0-alpha.1 parity-gated experimental Burn Flex CPU training implementation, not a 131B GPU training stack.**
>
> This repository contains a real, self-contained *tiny* causal language model: multi-head causal self-attention, learned position/token embeddings, RMSNorm, top-k SwiGLU experts, weighted routing, tied output embeddings, reverse-mode autodiff, next-token cross-entropy, gradient clipping, AdamW, training/evaluation, dataset checksums, topology validation and checkpoint/restart. It is deliberately tiny and FP64 on CPU to provide an independent correctness reference for a future accelerated implementation. A pinned small Python TARS configuration now has a forward/backward numerical comparison; full-source and GPU parity are not proven.

## Gate 0 correctness progress (v0.3.0-alpha.1)

The Gate-0 implementation is driven by the read-only architecture audit in
PLAN.md. It improves correctness before new GPU kernels.

- **Router objective:** full-expert router softmax and weighted selected-expert
  combine, including TARS's differentiable n-expert load-balancing auxiliary
  loss across **all** input positions. The supplied ADA loss mask affects LM
  supervision, not router auxiliary-loss inputs.
- **Sparse optimizer semantics:** experts absent from the routing graph have
  no gradient and receive **no** AdamW step, weight decay or stale momentum
  update. Per-parameter step counters support activation after idle steps.
- **Evaluation:** forward-only masked language loss, summed across supervised
  tokens rather than averaged equally by block. Packed evaluation covers the
  complete small held-out split.
- **Recovery:** disk save/load parity tests; new packed checkpoints include
  source release SHA, BPE tokenizer SHA and export-manifest SHA. The legacy v1
  CPU checkpoint reader remains available, but an unpinned v1 packed checkpoint
  cannot silently resume as a v2 packed release.
- **Independent source reference:** tools/tars_gate0_reference.py loads actual
  Python TARS source at pinned commit
  b9f5f2fdc04f9cf096c5361b758c6ab2a636f54f, maps named parameters to
  Rust, and exports loss, auxiliary loss, gradients and a clipped AdamW
  single-step reference. The command below refuses mismatches:

```bash
cargo run -p alloy-cli -- tars-parity --fixture /tmp/alloy-tars-reference.json
```

This comparison is a **tiny frozen configuration**, not complete model-family
equivalence. TARS source initialization, all supported architectures and
precision/device behavior need additional reference matrices and tests.
The runtime has a native bounded Parquet reader and opt-in Burn Flex CPU probe,
but no full Burn TARS training model, actual CUDA/ROCm training, collectives,
or 131B instantiation.

## v0.7: governed Burn Flex CPU training and recoverable checkpoints

A real, opt-in tiny TARS training path is now available on Burn Flex CPU.
The neural forward/backward graph runs in f32 using Burn; its gradients
feed the audited ALLOY f64 host AdamW optimizer. Before each optimizer
update, the training coordinator independently checks the Burn language
loss, router auxiliary loss, expert activity and gradient agreement with
the f64 TARS oracle. This deliberately slow CPU path is not a GPU trainer.

The native Parquet trainer supports --backend burn-flex when compiled
with --features burn-flex. It preserves original ADA release token IDs,
loss masks, source/tokenizer SHA pins, exact row-group cursor, optimizer
moments and a version-4 backend-bound checkpoint. Resuming the same
backend produces the same bytes as uninterrupted training. Attempted
Burn-to-CPU or CPU-to-Burn checkpoint changes are rejected.

~~~sh
cargo run --locked -p alloy-cli --features burn-flex -- train-native-packed \
  --release-dir /private/ada-release --pin ADA_RELEASE_SHA64 \
  --status /private/ada-governance.json --backend burn-flex \
  --steps 4 --out /private/alloy-burn-experiment

cargo run --locked -p alloy-cli --features burn-flex -- train-native-packed \
  --release-dir /private/ada-release --pin ADA_RELEASE_SHA64 \
  --status /private/ada-governance.json --backend burn-flex \
  --steps 8 --out /private/alloy-burn-experiment \
  --resume /private/alloy-burn-experiment/checkpoint.json
~~~

The model and vocabulary remain bounded by the tiny CPU reference.
The optimizer state remains on the host in f64. BF16, native Burn tensor
optimizer updates, CUDA, ROCm, distributed TP/PP/EP/DP and 131B-scale
training are NOT implemented.

## v0.6 experimental full tiny TARS Burn graph

The opt-in Burn Flex CPU feature now includes a separate f32 *tiny TARS*
forward/backward graph: learned token/position embeddings, causal multi-head
attention, RMSNorm, top-K sparse SwiGLU MoE, differentiable router
auxiliary load-balancing loss, tied output embeddings and masked next-token
cross-entropy. Its weights are imported using the audited Python TARS
flattened named-weight layout. Gradients are computed by Burn autodiff.

Run `cargo run --locked -p alloy-cli --features burn-flex -- burn-tars-parity`
to check against the independent ALLOY f64 CPU oracle. The reference CI also
checks frozen non-tie first-step results against pinned Python TARS traces.

The implementation is deliberately *not* a production training backend:
no Burn optimizer and checkpoint integration, no verified tie-ordering
equivalence, no GPU/BF16/multi-node work. Device requests for Burn, CUDA and
ROCm training still fail closed.

## v0.5 explicit backend foundation

This milestone introduces the `alloy-backend` crate and a `TrainBackend`
contract. The existing governed native-Parquet training path now calls the
`CpuOracle` backend rather than embedding its own optimizer update. One
backend operation commits a model and optimizer update before the coordinator
advances the data cursor or publishes a checkpoint.

The **only backend authorized to train TARS** is `cpu-oracle` (FP64).
Requests for `--backend cuda`, `rocm`, `burn-flex`, and `auto` are
rejected. No GPU fallback is permitted.

Burn 0.22.1 is pinned as an **optional** dependency. The `burn-flex` feature
runs a small CPU autodiff numerical probe against ALLOY's independent scalar
reverse-mode implementation. The probe does *not* implement TARS/MoE training
and cannot establish CUDA, ROCm, BF16, or distributed readiness.

```bash
cargo run --locked -p alloy-cli -- backend-capabilities
cargo test --locked -p alloy-backend --features burn-flex
cargo run --locked -p alloy-cli --features burn-flex -- burn-flex-probe
```

The next acceptance gate is a complete TARS neural-model port to Burn Flex,
validated against pinned Python source **before** opening CUDA and ROCm
hardware testing. [See the accelerator engineering gates](docs/ACCELERATOR.md).

## Quick start

Requires stable Rust toolchain (Rust >= 1.85). No GPU is required.

```bash
cargo test --workspace
cargo run -p alloy-cli --bin alloy -- demo --steps 3 --out alloy-run
cargo run -p alloy-cli --bin alloy -- inspect --checkpoint alloy-run/checkpoint.json
cargo run -p alloy-cli --bin alloy -- eval --checkpoint alloy-run/checkpoint.json --demo
cargo run -p alloy-cli --bin alloy -- plan --gpus 256 --tp 2 --pp 8 --dp 16 --ep 8
```

To verify a **separate, governed ADA-Datasets v0.4 export**, run [TARS's governed exporter](https://github.com/vimalspaceton618-afk/ADA/blob/feat/tars-131b-ada-release-integration/Next-gen-src/Tars/notebooks/TARS_131B_End_to_End.ipynb) on private storage. The exporter writes `export_manifest.json` and `train.jsonl`, `valid.jsonl`, `test.jsonl`; it pins each split SHA and the authoritative source release SHA. Store both the original verified release and a separately recorded 64-character manifest SHA.

**Experimental private document training only** — this is a BYTE-token CPU oracle, not 32768-ID BPE, not source parity, and not approved for production. First verify the ADA-Datasets release is active in its governance status registry. Then invoke:

```bash
cargo run -p alloy-cli -- train \
  --export /private/tars/ada_release_export \
  --pin YOUR_VERIFIED_RELEASE_SHA64 \
  --governance-reviewed --experimental-byte-adapter \
  --steps 3 --out /private/alloy-experiment
```

The flags are a required human acknowledgement, **not an independent machine verification of release revocation**; do not replace the ADA-Datasets reader's active-status checks with these flags. Inference/eval on the held-out validation split is provided by `alloy eval`. The Rust process checks the export manifest and every exported split SHA before use.

## v0.2: actual governed ADA-Datasets BPE packed blocks

The old command `alloy train` is a **byte-token experiment** retained for
backward compatibility. The new path keeps ADA-Datasets' actual **token IDs,
padding/BOS loss masks, deterministic train/validation/test splits and
tokenizer SHA**. It uses the official ADA-Datasets v0.4 Python reader for
governance and Parquet preprocessing, and the Rust runtime for validation and
CPU masked-loss training. This is an explicit boundary, **not a second curator**.

Install the producer from a reviewed ADA-Datasets commit:

```bash
python -m pip install -e '/path/to/ADA-Datasets[release]'
```

From an already-published, active and independently pinned private release:

```bash
python tools/export_ada_packed.py \
  --release-dir /private/ada-release \
  --release-sha256 ADA_RELEASE_SHA64 \
  --status /private/ada-status.json \
  --output /private/alloy-packed
```

Record the printed **export_manifest_sha256** separately. The source release SHA
and export SHA must both be provided to the Rust reader; the original release
must remain active. Example commands:

```bash
cargo run -p alloy-cli -- packed-inspect \
  --export /private/alloy-packed \
  --pin ADA_RELEASE_SHA64 --export-sha EXPORT_MANIFEST_SHA64 \
  --status /private/ada-status.json

cargo run -p alloy-cli -- train-packed \
  --export /private/alloy-packed \
  --pin ADA_RELEASE_SHA64 --export-sha EXPORT_MANIFEST_SHA64 \
  --status /private/ada-status.json \
  --steps 1 --out /private/alloy-packed-checkpoint

cargo run -p alloy-cli -- eval-packed \
  --checkpoint /private/alloy-packed-checkpoint/checkpoint.json \
  --export /private/alloy-packed \
  --pin ADA_RELEASE_SHA64 --export-sha EXPORT_MANIFEST_SHA64 \
  --status /private/ada-status.json --split validation
```

On Windows, append `--python python` to the Rust commands. Production-sized
vocabulary or sequence lengths are rejected: the FP64 scalar-graph CPU oracle
currently accepts only vocabulary <= 512 and context <= 32 and limits total
release size. A 32768-vocabulary TARS model **cannot yet train in ALLOY-RS**.
The training source architecture is TARS-*like*; Python TARS numerical parity
is still unverified. This loader does not yet stream huge Parquet releases.
For continued Codex work, read [AGENTS.md](AGENTS.md).

## Real CPU training pipeline

```mermaid
flowchart TB
    A["Synthetic fixture OR approved ADA-Datasets export"] --> B["SHA256 + split checks"]
    B --> C["Byte tokenizer: 256 IDs (CPU oracle only)"]
    C --> D["Multi-head causal attention + top-K SwiGLU MoE"]
    D --> E["Next-token CE + reverse-mode autodiff"]
    E --> F["Gradient clipping + AdamW update"]
    F --> G["SHA-protected atomic checkpoint"]
    G --> H["Resume / validation evaluation"]
```

## Native ADA Parquet reader

Use an independently verified ADA-Datasets v0.4 release manifest SHA and its
live governance registry. The native path reads packed Parquet directly and
preserves the tokenizer IDs and masks published by ADA. The official Python
governance check still runs when opening a release, before reading a new batch
and before publishing a checkpoint.

```sh
cargo run --locked -p alloy-cli --bin alloy -- native-packed-inspect \
  --release-dir /private/ada-release --pin ADA_SHA --status /private/ada-status.json
cargo run --locked -p alloy-cli --bin alloy -- train-native-packed \
  --release-dir /private/ada-release --pin ADA_SHA --status /private/ada-status.json \
  --steps 3 --out /private/alloy-native-run
cargo run --locked -p alloy-cli --bin alloy -- eval-native-packed \
  --release-dir /private/ada-release --pin ADA_SHA --status /private/ada-status.json \
  --checkpoint /private/alloy-native-run/checkpoint.json --split validation
```

`native-packed-inspect` streams all three splits and verifies their block and
supervised-target totals. Training reads only the train split in manifest
order. Add `--resume` with the native checkpoint to continue at its exact
shard, row group, row and epoch. Held-out evaluation verifies the selected
split's totals and weights the loss by supervised tokens.

Use immutable storage for the verified release. The reader hashes each packed
shard before decoding and holds its file handle through the scan. It bounds
manifest and Parquet footer size, row-group bytes and decoded batch size.
The CPU trainer still requires a vocabulary of at most 512 and context of at
most 32. The JSONL export commands continue to read their existing checkpoints.

## Architecture and code ownership

- `alloy-core::graph`: independent scalar autodiff / VJP reference.
- `alloy-core::model`: causal attention + expert routing, Python source parity **not proven**.
- `alloy-core::optim`: deterministic AdamW with optimizer state.
- `alloy-core::data`: legacy byte-level JSONL experiment and its corpus representation.
- `alloy-core::packed`: authoritative BPE-ID packed JSONL adapter with all-split hash, tokenizer and mask checks.
- `tools/export_ada_packed.py`: official ADA-Datasets v0.4 verified token-block export.
- `alloy-core::checkpoint`: optimizer, weights, cursor and corpus lineage; digest check.
- `alloy-core::mesh`: topology feasibility only; **no collectives executed**.
- `alloy-cli`: train, demo, evaluate, inspect, plan.
- `docs/ROADMAP.md`: exact engineering gates for real Burn/CubeCL, CUDA/ROCm, NCCL/RCCL, TP/PP/EP/DP and 131B.

## Security and data integrity

Private data and production checkpoints are ignored in Git. Never commit policies, credentials or raw corpus documents. Governance and rights checks stay in ADA-Datasets; the packed path verifies the original release SHA plus a separately recorded export-manifest SHA, and invokes the official governance check before training and checkpoint publication. A local SHA does not independently establish the origin or rights of exported data. SHA-256 is **integrity evidence, not a signature or authorization**. The CPU checkpoint is intended for non-adversarial single-process experiments; the distributed checkpoint format and hardening are future work. No auto-execution of arbitrary GPU jobs.

## Non-goals of v0.2

No CUDA or ROCm kernels, no collective communication, no real distributed training, no BF16, no Mamba architecture, no production-scale native Arrow/Parquet streaming, no GPU optimizer sharding, no distributed recovery, no true 131B training. We do not describe these as completed. Development must pass numerical parity and fault-injection gates before larger stages.

Licensed Apache-2.0. No claim of novel or patentable techniques is established by this implementation.
