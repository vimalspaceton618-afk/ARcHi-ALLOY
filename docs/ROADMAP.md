# ALLOY-RS engineering program — gates, not marketing claims

## Current Gate 0: source-based correctness in progress

- **Implemented:** Python TARS-to-Rust frozen tiny-model loss, gradient and
  multi-step AdamW comparisons across four frozen CPU configurations, checking
  gradient presence, moments, local step counts and exact Rust disk restart.
- **Implemented:** trainable top-1 router through source-style auxiliary loss,
  deterministic tie-breaking, zero-update skipped experts, per-weight AdamW
  step accounting and independent finite-difference gradient checks.
- **Implemented:** supervised-token-weighted forward-only held-out loss,
  full small split evaluation, explicit checkpoint tokenizer/export identity,
  disk save/load restart and legacy v1 read compatibility.
- **Still required to finish Gate 0:** representative source model configurations
  beyond the frozen fixtures, additional top-k tie boundaries, initialization
  and dropout equivalence, and complete failure-injected checkpoint
  lifecycle and locked, reproducible CI evidence.
- **Not in Gate 0:** full 32,768-vocabulary training, accelerated kernels,
  production-scale data streams, NVIDIA/AMD GPU execution or multi-node MoE.

## Stage 0: completed only after CI verifies it
- Cargo workspace, Rust CPU scalar autodiff, causal-attention/top-k SwiGLU forward and backward, reproducible small training and checkpoint handling.
- SHA256-checked **ADA-Datasets v0.4 document export adapter**, byte-token oracle only.
- CI unit, integration and CLI smoke steps. No GPU.

## Stage 0.2: packed BPE training bridge — CPU ONLY
- Official ADA-Datasets v0.4 TrainingRelease loader exports immutable verified packed token IDs and loss masks, no document text.
- Rust independently verifies export SHA, release SHA, tokenizer ID ranges, masks and all split checksums; current release status is checked via official Python governance API.
- Tiny FP64 Rust model trains with masked cross-entropy; production 32768-vocab data is intentionally rejected.
- End-to-end fixture CI required to mark this stage verified.

## v0.11 device validation

- [Pair validation](MULTI_GPU.md#run-the-pair-validation-suite) checks device
  placement, four-step repeatability, both optimizer owners and interrupted
  recovery for one and two rounds. CI publishes a CPU reference report.
- Physical verification remains open. Retain separate clean-checkout reports
  for two NVIDIA cards and two AMD cards with their driver versions. Confirm
  the selected hardware and repeat each run before optimizing collectives.
  A passing CPU report or successful GPU build cannot close this milestone.

## v0.10 accumulation and recovery

- The [data-parallel trainer](MULTI_GPU.md) supports multiple rounds per
  optimizer step, a shared token denominator, global router load and sparse
  activity across rounds. v7 records the number of rounds. One round keeps v6.
- CPU tests compare two rounds on two ranks to one round on four ranks,
  inject a final-round failure and check exact continued optimizer state.
  Python parity uses a separate four-row trace with unequal supervision.
- Hardware validation remains open. Run both one-round and two-round
  parity and recovery on two devices for each vendor before performance work.

## v0.9 single-host data parallelism

The [multi-GPU executor](MULTI_GPU.md) uses concurrent replicas, global
TARS normalization, host reduction and one optimizer owner. CPU tests cover
two and four ranks, worker failure and fixed-layout restart. CUDA and ROCm
are opt-in experimental builds. Run the two-device parity and recovery
suite separately on each vendor before performance work. The next scaling
step is device-resident reduction and persistent replicas, with the current
host sum retained as a numerical reference.

## Stage 1: native reader and accelerator validation
- **Implemented:** The native packed reader streams governed ADA v0.4 Parquet shards, preserving
  token IDs, packed loss masks and shard/row-group/row/epoch restart state.
- See [accelerator evidence gates](ACCELERATOR.md) for the proposed backend
  boundary. Implementation begins with an opt-in CPU parity adapter.
- **Implemented as a small probe:** a version-pinned Burn 0.22.1 Flex CPU
  tensor-autodiff check and an explicit fail-closed backend contract.
- **Not implemented:** production-size TARS on CubeCL,
  device-specific performance validation or production GPU training.
- Reproduce Python TARS's exact token IDs, learned positional embedding, RMSNorm epsilon, dropout, routing normalization, auxiliary loss, weight initialization, loss masking and optimizer update.
- Publish logits/gradients/1-step optimizer checkpoints alongside parameter-diff tolerance metrics.
- NVIDIA and AMD multi-accelerator training with BF16 compute + FP32-sensitive accumulation.
- Block progression if BF16/FP32 numerical loss is unstable or inference/training mask semantics differ.

## v0.8 Burn Flex tensor AdamW and recovery

- FP32 clipping, sparse moments and updates with an independent FP64 check.
- Backend-bound v5 checkpoints, periodic publication and recovery after
  verifier failure. Existing v1 through v4 formats keep their original paths.
- Compare ordered routes, logits, losses, gradients, weights, moments and
  clocks across all 15 pinned updates. See [results](ACCELERATOR.md).
- Next, expand source initialization, dropout and tie coverage. Keep GPU
  paths experimental until each passes its own hardware and recovery tests.

## v0.7: Burn Flex CPU training and restart — IMPLEMENTED

- Tiny TARS f32 Burn tensor gradients drive audited f64 host AdamW
  with sparse expert presence, checked against the f64 source oracle
  before each update.
- Native governed ADA Parquet streaming and exact optimizer/cursor
  continuation are integrated with backend-bound version-4 checkpoints.
- CI demonstrates uninterrupted versus resumed identical checkpoints,
  held-out evaluation, and fail-closed backend switching.
- This backend retains host FP64 optimizer state for compatibility.

## Stage 2: remaining distributed work
- Rust collective abstraction with tested NCCL and RCCL bindings, no mixed-vendor all-to-all claims.
- Deterministic process-group construction, all-gather, reduce-scatter, all-reduce, all-to-all, expert zero-token cases.
- Implement TP, EP, DP/FSDP and pipeline scheduling only after individually passing tests.
- Validate collective ordering to reject incompatible topology before GPU allocation.
- Reshard optimizer and model checkpoints; simulate node failures and demonstrate exact data cursor continuation.

## Stage 3: optimized large-model training — NOT IMPLEMENTED
- Profiling with NVIDIA Nsight and AMD TraceLens.
- TARS-131B exact *distributed instance* model counting; no assumption of Megatron count parity.
- Device HBM and interconnect modeling, token budget/data rights gate, durable checkpoint storage.
- Scale checks at 30M, 300M, 1B, 7B, then 131B; each requires finite gradients, loss and repeatable evaluation.
- 131B is not financially or technically feasible based only on a static 256-GPU mesh.

## Future VADE research (unproven)
Verified Adaptive Distributed Execution: trace a formal collective schedule, compare measured memory/traffic, reconfigure only at safe checkpoint boundaries, and test continuity. Adaptive scheduling is prior art; scientifically novel claims require comparisons and independent assessment.

## Accuracy boundaries
The FP64 CPU oracle checks small frozen cases. GPU builds still require
independent hardware validation. No large-scale training result is claimed.
