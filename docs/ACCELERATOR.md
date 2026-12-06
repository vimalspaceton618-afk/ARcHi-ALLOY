# Burn/CubeCL backend evidence gates

The public ALLOY CPU workspace owns the TARS numerical oracle, immutable ADA
packed reader, and checkpoint compatibility fixtures. A future accelerator
crate should use an opt-in Cargo feature, keep Burn/CubeCL out of the default
build and return an explicit error for an unavailable device. Any private
accelerator extension should live in a separate repository and consume a
versioned public contract. The public parity and ingestion tests must run with
synthetic inputs and open dependencies.

## v0.5 implemented interface

The public `alloy-backend` crate provides a `TrainBackend` trait and
single-step `CpuOracle` training adapter. Its tests compare objective,
model weights, optimizer moments and per-parameter activity. The native
Parquet coordinator owns governance and cursor progression, which only
occurs after a successful backend update.

An opt-in `burn-flex` feature pins Burn 0.22.1 and checks a small
f32 CPU autodiff graph against ALLOY's independent f64 tape. This is
**a tensor/autodiff probe only**, not a TARS model implementation. The
explicit capability inventory reports:
- CPU oracle: TARS training enabled
- Burn Flex: CPU probe only
- NVIDIA CUDA: no verified implementation
- AMD ROCm: no verified implementation

The next milestone must port the actual attention and MoE model to Burn
Flex and verify logits, loss, gradient presence and numerical parity
against pinned Python and Rust fixtures. Only then should CUDA/ROCm
feature-gated kernels be introduced and hardware-tested independently.

## Proposed boundary

- A device-independent training request carries model configuration, named
  tensor layout, original token IDs and loss masks, ADA release and tokenizer
  SHAs, and the split-local data cursor. Hardware code takes prevalidated batches
  and returns objective components, gradients, optimizer state, and step status.
- One coordinator owns the stream and governance checks. It advances the
  checkpoint cursor only after the optimizer commits a successful step.
  Accelerator checkpoints need their own version and migration tests. The
  public CPU reader keeps loading v1 and v2 checkpoints and stores native
  Parquet lineage in v3.
- Keep backend selection explicit. A CPU parity adapter should use the same
  interface and fixtures as the eventual hardware implementation. Pin the
  selected Burn/CubeCL versions and toolchains when that adapter can compile and
  run in CPU CI.

## Evidence required before enabling devices

1. **CPU numerical comparison.** Verify forward logits, masked language and
   routing loss, gradients, sparse optimizer activity, moments, and disk
   restart across mixed top-k, boundary ties, and packed masks. The pinned
   traces use frozen weights, dropout zero, and a defined two-expert tie case.
   Expand initialization, dropout and additional routing boundaries before
   treating the adapter as interchangeable with the source.
2. **Single device.** On explicitly authorized hardware, record exact device,
   driver, toolchain, commit, model, precision and tolerance. Run the CPU
   comparisons on each vendor independently and demonstrate failure-injected
   checkpoint recovery. Publish CUDA and ROCm results independently after those
   tests execute.
3. **Mixed precision and scale.** Demonstrate finite gradients and reliable
   loss, show the BF16/FP32 accumulation and optimizer policy, and repeat
   deterministic data-cursor recovery on actual hardware. Require explicit
   process-group ownership and tested ordering, failure and reshard behavior
   before distributed features. A projected parameter count supplies no
   measured training result.

## v0.6 tiny TARS Burn reference scope

Burn Flex executes the actual small causal attention + MoE tensor graph,
with Rust f64 oracle and pinned Python first-step parity gates. Sparse expert
selection is read from the CPU-host router output; unused experts remain
inactive in the backward graph. Identical top-k ordering at exact ties is not
proven against PyTorch. A passed f32 reference does not authorize Burn
optimizer training, checkpoint migration, GPU execution or distributed jobs.

## v0.7 parity-guarded Burn CPU training

The opt-in Burn Flex CPU f32 forward/backward implementation now drives
ALLOY's existing sparse-aware f64 host AdamW optimizer. Each update must
pass the independently calculated f64 oracle loss and gradient thresholds
before weights/moments/cursor can be committed. The governed ADA Parquet
coordinator remains the only owner of the stream and release authorization.

The version-4 checkpoint envelope protects backend identity, optimizer
moments, data cursor and source/tokenizer pins. Legacy v1-v3 CPU
checkpoints remain readable, but switching execution backend during
resume is explicitly rejected.

No production Burn tensor optimizer, BF16/mixed precision, CUDA/ROCm,
GPU kernels, or distributed execution has been implemented. Do not
describe this as GPU-accelerated training.
