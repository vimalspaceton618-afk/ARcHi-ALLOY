# ARcHi ALLOY-RS

**Adaptive Learning, Orchestration & Yield Engine.** A Rust-first, correctness-led training runtime for [ARcHi's ADA and TARS research](https://github.com/vimalspaceton618-afk/ADA).

## v0.11.0-alpha.1 · Two-device validation

Run the [pair validation suite](docs/MULTI_GPU.md#run-the-pair-validation-suite)
on Linux with a synthetic ADA release and pinned Python TARS reference.

```bash
bash tools/validate_pair.sh dp-flex 0,1 > /tmp/alloy-pair-cpu.json
```

For two physical GPUs, choose `dp-cuda` or `dp-rocm` explicitly. The suite
repeats four optimizer steps, swaps the optimizer owner in a fresh run and
compares interrupted recovery against uninterrupted training. It checks
one and two accumulation rounds. CPU evidence covers logical workers only.
Physical GPU results are pending for both vendors.

## Gradient accumulation and verified restart

Two ranks can process four packed rows in two rounds before a single sparse
AdamW update. Set `--accumulation-steps 2` on a `dp-*` backend. The model
uses the supervised tokens and expert selections across all four rows to
compute one objective. The host sums gradients in round and rank order.

```bash
cargo run --locked -p alloy-cli --features burn-flex -- dp-preflight \
  --backend dp-flex --devices 0,1 --accumulation-steps 2
```

The default is one round and preserves v6 checkpoints. Multiple rounds use
v7 and require the same accumulation setting on resume. Every native trainer
checks the saved row position against the pinned training shards before
resuming, even if no additional optimizer step is requested.

| Backend | Build feature | Evidence |
|---|---|---|
| `dp-cuda` | `multi-cuda` | Compiled, NVIDIA hardware tests pending |
| `dp-rocm` | `multi-rocm` | Compiled, AMD hardware tests pending |
| `dp-flex` | `burn-flex` | Concurrent CPU reference, batched Python parity and disk restart |

```bash
cargo build --locked -p alloy-cli --features multi-cuda
target/debug/alloy dp-preflight --backend dp-cuda --devices 0,1
```

For AMD use `multi-rocm` and `dp-rocm`. See the [multi-GPU guide](docs/MULTI_GPU.md)
for verification, training, restart and limitations. The executor still uses
host memory for reduction and retains the small reference model limits.

## Existing CPU training paths

ALLOY trains a small causal attention and sparse SwiGLU MoE model on governed
ADA packed data. The `burn-flex-tensor` backend runs the graph, gradient
clipping, moment updates and weight updates in Burn Flex FP32. Each step
must agree with independent FP64 checks before the coordinator advances.
This is a CPU correctness experiment. The vocabulary limit is 512 and the
context limit is 32. BF16 and multi-node training remain unavailable.

| Native training backend | Optimizer | Checkpoint | Build |
|---|---|---|---|
| `cpu-oracle` (default) | Scalar FP64 | v3 | Default |
| `burn-flex` | Host FP64 | v4 | `--features burn-flex` |
| `burn-flex-tensor` | Burn tensor FP32 | v5 | `--features burn-flex` |

Start a fresh run for a different backend. Resume preserves the original
optimizer, token IDs, target masks, release, tokenizer and exact data cursor.
The optional checkpoint interval counts completed updates. Zero or omission
saves only at the end. Every publication rechecks ADA release status.

```bash
cargo build --locked -p alloy-cli --features burn-flex
target/debug/alloy backend-capabilities

# Set RELEASE_DIR, RELEASE_SHA and STATUS to a verified ADA v0.4 fixture.
args=(--release-dir "$RELEASE_DIR" --pin "$RELEASE_SHA" --status "$STATUS")
target/debug/alloy train-native-packed "${args[@]}" --backend burn-flex-tensor \
  --steps 4 --checkpoint-every 1 --out alloy-run
target/debug/alloy train-native-packed "${args[@]}" --backend burn-flex-tensor \
  --steps 8 --resume alloy-run/checkpoint.json --out alloy-run
target/debug/alloy eval-native-packed "${args[@]}" --split validation \
  --checkpoint alloy-run/checkpoint.json
```

Held-out evaluation uses the FP64 CPU model. See the [numerical results,
reproduction steps and limitations](docs/ACCELERATOR.md) and [roadmap](docs/ROADMAP.md).

## Gate 0 correctness progress (v0.3.0-alpha.1)

The Gate-0 implementation is driven by the read-only architecture audit in the original engineering plan. It improves correctness before new GPU kernels.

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
The Burn comparison requires a freshly generated trace containing logits
and ordered routes. The original scalar comparison still accepts older traces.

## Quick start

CI uses Rust 1.100.0. No GPU is required.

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
