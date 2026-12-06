# ALLOY v0.9 single-host data parallelism

The experimental Rust executor runs one full FP32 TARS replica per selected
device. Use at least two NVIDIA GPUs **or** at least two AMD GPUs on the same
host. One process owns every rank. Each GPU needs room for the entire model.
Adding GPUs increases the number of packed rows per update.

**Evidence boundary.** The CUDA and ROCm paths compile. No physical GPU was
available for this implementation run. The numerical and recovery results
below were measured with concurrent Burn Flex CPU workers. GPU parity,
repeatability, speed, memory use and driver compatibility are open questions.
The reference limits remain 512 vocabulary entries and 32 context positions.

## Build and select the ranks

Use Rust 1.100.0 and the vendor runtime on a compatible host. The locked
Burn/CubeCL build also downloads a checksummed Tracel LLVM bundle on first
build. Choose one configuration per run.

| Hardware | Cargo feature | CLI backend |
|---|---|---|
| NVIDIA | `multi-cuda` | `dp-cuda` |
| AMD | `multi-rocm` | `dp-rocm` |
| CPU verification | `burn-flex` | `dp-flex` |

```bash
FEATURE=multi-cuda
BACKEND=dp-cuda
cargo build --release --locked -p alloy-cli --features "$FEATURE"
ALLOY=target/release/alloy
"$ALLOY" dp-preflight --backend "$BACKEND" --devices 0,1
```

Use visible device ordinals after any driver visibility filtering. The list
sets rank order. The first device runs AdamW. Preflight checks the build,
visible count, distinct physical addresses and a tensor calculation with
readback on every selected device. GPU runs require a reported PCI address
or adapter LUID. Missing hardware returns an error. CPU verification uses
logical rank numbers and must be selected explicitly.

## Verify a pair before training

Use the [pinned TARS setup](ACCELERATOR.md) and generate a fresh Python trace.
The v0.9 generator adds four updates computed by a single batched Python
graph. Install the pinned ADA-Datasets producer and use the small synthetic
release described in the [CI workflow](../.github/workflows/rust.yml).
Set RELEASE_DIR, RELEASE_SHA and STATUS to its directory, independently
verified manifest digest and active governance registry.

```bash
python tools/tars_gate0_reference.py --tars-root /tmp/tars-ref --output /tmp/trace.json
"$ALLOY" dp-parity --backend "$BACKEND" --devices 0,1 --fixture /tmp/trace.json
python tools/check_dp_restart.py --alloy "$ALLOY" --backend "$BACKEND" \
  --devices 0,1 --fixture /tmp/trace.json --release-dir "$RELEASE_DIR" \
  --pin "$RELEASE_SHA" --status "$STATUS"
```

The script uses a temporary directory. It compares uninterrupted and
resumed checkpoint bytes, rejects reversed placement and evaluates the
validation split on the FP64 host oracle. Save its JSON with the commit,
driver, exact cards and toolchain. Repeat separately for each vendor. The
four-step wall time includes startup and verification and cannot establish
scaling efficiency.

The CPU run matched every ordered route, gradient activity bit and optimizer
clock across the four updates, including unequal supervision and a rank
with zero supervised targets. Maximum absolute differences were 2.31e-7
or less for the objective, 4.53e-7 for gradients and 2.65e-7 for weights.
The native ADA reader still enforces its original per-row mask contract.

## Train and restart

```bash
data=(--release-dir "$RELEASE_DIR" --pin "$RELEASE_SHA" --status "$STATUS")
ranks=(--backend "$BACKEND" --devices 0,1)
"$ALLOY" train-native-packed "${data[@]}" "${ranks[@]}" \
  --steps 4 --checkpoint-every 1 --out alloy-run
"$ALLOY" train-native-packed "${data[@]}" "${ranks[@]}" \
  --steps 8 --resume alloy-run/checkpoint.json --out alloy-run
"$ALLOY" eval-native-packed "${data[@]}" --checkpoint alloy-run/checkpoint.json --split validation
```

Steps are cumulative optimizer updates. Two ranks consume 16 train rows
in eight updates. The CLI accepts 2 through 64 distinct ordinals. This bound
limits worker creation and makes no claim about tested hardware scale.

## What one update does

1. The coordinator reads one consecutive training row per rank. All workers
   start from identical weights. Attention stays within each packed row.
2. An FP64 reference pass counts expert selections across the logical batch.
   Each worker executes its own Burn forward and backward graph concurrently.
   Language loss divides by the total supervised targets across ranks.
   Router importance includes every input position. The load fraction counts
   all selected slots across ranks for each layer. Every worker must reproduce
   the reference routes and pass objective, activity and gradient checks.
3. The host sums gradient contributions in rank order in FP64 and takes the
   union of active parameters. Rank zero clips once and applies sparse FP32
   tensor AdamW. An expert idle everywhere retains weights, moments and clock.
4. Only a successful update advances the committed cursor. The next step
   copies the updated weights to every replica. Governance is checked before
   publishing each checkpoint.

The v6 checkpoint pins the runtime, ordered ordinals, reported hardware,
optimizer state, release, tokenizer and next row. The processed row count must
equal optimizer steps times rank count. A rank error, panic or parity failure
discards the staged update. Restart the process from the last published
checkpoint after a crash or hung driver. No automatic rank replacement,
resharding or cross-backend resume is available. Physical addresses identify
slots within a host and do not uniquely identify a machine.

Host transfers, FP64 verification and per-step replica construction are
expensive. This version has no NCCL/RCCL collectives, peer-to-peer reduction,
expert sharding, tensor or pipeline parallelism, BF16 or multi-node support.
The static `plan` command still performs topology arithmetic only.
