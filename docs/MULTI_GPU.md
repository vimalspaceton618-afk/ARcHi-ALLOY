# ALLOY v0.11 single-host data parallelism

The experimental Rust executor runs one full FP32 TARS replica per selected
device. Use at least two NVIDIA GPUs **or** at least two AMD GPUs on the same
host. One process owns every rank. Each GPU needs room for the entire model.
Adding GPUs increases the number of packed rows per update.

**Evidence boundary.** The CUDA and ROCm paths compile. No physical GPU was
available for this implementation run. The numerical and recovery results
below were measured with concurrent Burn Flex CPU workers. GPU parity,
repeatability, speed, memory use and driver compatibility are open questions.
The reference limits remain 512 vocabulary entries and 32 context positions.

## Run the pair validation suite

On Linux, use Rust 1.100.0, Python 3.12 with venv, Git, curl, coreutils and
the selected vendor runtime. Run one command from the repository root on
a host with the corresponding hardware. The script never provisions a host.

```bash
# Two visible NVIDIA devices
bash tools/validate_pair.sh dp-cuda 0,1 > /tmp/alloy-pair-cuda.json

# Two visible AMD devices
bash tools/validate_pair.sh dp-rocm 0,1 > /tmp/alloy-pair-rocm.json

# Two logical CPU workers
bash tools/validate_pair.sh dp-flex 0,1 > /tmp/alloy-pair-cpu.json
```

The script builds the locked debug binary and checks device availability
before downloading reference data. The temporary Python environment uses
CPU PyTorch 2.6.0 for the independent reference. It fetches the pinned TARS
module, checks the source SHA-256 and generates a synthetic release with the
pinned ADA-Datasets producer. No user corpus or existing checkpoint is needed.
Each ALLOY invocation has a 600-second timeout. Diagnostics go to stderr.

For each of one and two accumulation rounds the suite performs these checks.

1. Verify two distinct ordinals, including separate physical identities for
   GPUs. Workers recheck the mapping before each forward pass and AdamW update.
   Tensor checks cover logits, gradients, weights and optimizer moments.
2. Run four batched Python comparisons twice in fresh ALLOY processes. Require
   matching step digests over losses, gradients, routes, activity, weights,
   moments and clocks. A failure at any step stops the run.
3. Reverse the device order in a fresh parity run so both devices exercise
   the optimizer. Apply the same Python tolerances. The report records whether
   the reversed run is bitwise equal separately from the required same-order
   repeatability check.
4. Interrupt the governance verifier after the first publication. Resume with
   the real verifier and compare checkpoint bytes with a continuous four-step
   run. Reject reordered placement, changed accumulation and rehashed stale
   cursors. Evaluate the validation split on the CPU oracle.

Accept only a zero exit and a complete `alloy-pair-v1` JSON report. Check
`evidence`, `backend`, `source_commit`, `modified_checkout` and the hardware
list before sharing results. Use a clean checkout and save the driver version
separately if the host does not expose it. Review the device details before
publication. The output includes hashes and numerical errors without the
underlying training tensors. A pass applies only to this tiny workload,
device pair and software stack. Timings include startup and governance.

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
The generator includes independent two-row and four-row traces. Each trace
uses four updates and a single batched Python graph per update. Install the pinned ADA-Datasets producer and use the small synthetic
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

## Accumulate a larger batch

The effective batch is the number of ranks times `--accumulation-steps`.
ALLOY stages at most 64 rows per update and runs one worker per device at a
time. It holds input rows and reference routes for the full batch in host
memory. Only the current round needs worker gradient buffers. Every replica
still needs space for the full model.

For a verified synthetic release, check two ranks and two rounds together.

```bash
python tools/check_dp_restart.py --alloy "$ALLOY" --backend "$BACKEND" \
  --devices 0,1 --accumulation-steps 2 --fixture /tmp/trace.json \
  --release-dir "$RELEASE_DIR" --pin "$RELEASE_SHA" --status "$STATUS"
```

The Python parity fixtures cover one and two rounds with two ranks. The
two-round CPU run matched every route, activity bit and optimizer clock
over four updates. The maximum absolute gradient error was below 1.16e-7
and the maximum weight error below 9.83e-7. One fixture round has no
supervised targets. Its router contributions still count. The native ADA
reader continues to enforce the release mask contract.

## Train and restart

```bash
data=(--release-dir "$RELEASE_DIR" --pin "$RELEASE_SHA" --status "$STATUS")
ranks=(--backend "$BACKEND" --devices 0,1 --accumulation-steps 2)
"$ALLOY" train-native-packed "${data[@]}" "${ranks[@]}" \
  --steps 4 --checkpoint-every 1 --out alloy-run
"$ALLOY" train-native-packed "${data[@]}" "${ranks[@]}" \
  --steps 8 --resume alloy-run/checkpoint.json --out alloy-run
"$ALLOY" eval-native-packed "${data[@]}" --checkpoint alloy-run/checkpoint.json --split validation
```

Steps count completed optimizer updates. With these settings, eight updates
consume 32 train rows. The CLI accepts 2 through 64 distinct ordinals. This bound
limits worker creation and makes no claim about tested hardware scale.

## What one update does

1. The coordinator reads one consecutive training row per rank per round. All workers
   start from identical weights. Attention stays within each packed row.
2. An FP64 reference pass counts expert selections across the logical batch.
   Each worker executes its own Burn forward and backward graph concurrently.
   Language loss divides by the total supervised targets across ranks and rounds.
   Router importance includes every input position. The load fraction counts
   all selected slots across ranks for each layer. Every worker must reproduce
   the reference routes and pass objective, activity and gradient checks.
3. The host sums gradient contributions in round order, then rank order in FP64 and takes the
   union of active parameters. Rank zero clips once and applies sparse FP32
   tensor AdamW. An expert idle everywhere retains weights, moments and clock.
4. Only a successful update advances the committed cursor. The next step
   copies the updated weights to every replica. Governance is checked before
   publishing each checkpoint.

The default single round preserves the v6 format. Multiple rounds use v7
and pin the round count alongside the runtime, ordered ordinals, reported
hardware, optimizer state, release, tokenizer and next row. Resuming with
a different number of rounds requires a new run. The processed row count
must equal completed steps times ranks times rounds.

On resume the reader checks the saved position against verified Parquet
row-group lengths. At an exact epoch boundary the cursor points past the
last shard until the next read. Checking completed epochs requires hashing
all training shards once during cursor validation. Use a trusted Python
environment with the official ADA verifier. It must confirm the specific
release digest before training and publication.

A rank error, panic or parity failure
discards the staged update. Restart the process from the last published
checkpoint after a crash or hung driver. No automatic rank replacement,
resharding or cross-backend resume is available. Physical addresses identify
slots within a host and do not uniquely identify a machine.

Host transfers, FP64 verification and per-step replica construction are
expensive. This version has no NCCL/RCCL collectives, peer-to-peer reduction,
expert sharding, tensor or pipeline parallelism, BF16 or multi-node support.
The static `plan` command still performs topology arithmetic only.
