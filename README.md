# ARcHi ALLOY-RS

**Adaptive Learning, Orchestration & Yield Engine.** A Rust-first, correctness-led training runtime for [ARcHi's ADA and TARS research](https://github.com/vimalspaceton618-afk/ADA).

> **Current status: v0.1 experimental CPU research implementation, not a 131B GPU training stack.**
>
> This repository contains a real, self-contained *tiny* causal language model: multi-head causal self-attention, learned position/token embeddings, RMSNorm, top-k SwiGLU experts, weighted routing, tied output embeddings, reverse-mode autodiff, next-token cross-entropy, gradient clipping, AdamW, training/evaluation, dataset checksums, topology validation and checkpoint/restart. It is deliberately tiny and FP64 on CPU to provide an independent correctness reference for a future accelerated implementation. It has NOT been proven source-equivalent to Python TARS.

## Quick start

Requires stable Rust toolchain (Rust >= 1.85). No GPU is required.

\`\`\`bash
cargo test --workspace
cargo run -p alloy-cli --bin alloy -- demo --steps 3 --out alloy-run
cargo run -p alloy-cli --bin alloy -- inspect --checkpoint alloy-run/checkpoint.json
cargo run -p alloy-cli --bin alloy -- eval --checkpoint alloy-run/checkpoint.json --demo
cargo run -p alloy-cli --bin alloy -- plan --gpus 256 --tp 2 --pp 8 --dp 16 --ep 8
\`\`\`

To verify a **separate, governed ADA-Datasets v0.4 export**, run [TARS's governed exporter](https://github.com/vimalspaceton618-afk/ADA/blob/feat/tars-131b-ada-release-integration/Next-gen-src/Tars/notebooks/TARS_131B_End_to_End.ipynb) on private storage. The exporter writes \`export_manifest.json\` and \`train.jsonl\`, \`valid.jsonl\`, \`test.jsonl\`; it pins each split SHA and the authoritative source release SHA. Store both the original verified release and a separately recorded 64-character manifest SHA.

**Experimental private document training only** — this is a BYTE-token CPU oracle, not 32768-ID BPE, not source parity, and not approved for production. First verify the ADA-Datasets release is active in its governance status registry. Then invoke:

\`\`\`bash
cargo run -p alloy-cli -- train \
  --export /private/tars/ada_release_export \
  --pin YOUR_VERIFIED_RELEASE_SHA64 \
  --governance-reviewed --experimental-byte-adapter \
  --steps 3 --out /private/alloy-experiment
\`\`\`

The flags are a required human acknowledgement, **not an independent machine verification of release revocation**; do not replace the ADA-Datasets reader's active-status checks with these flags. Inference/eval on the held-out validation split is provided by \`alloy eval\`. The Rust process checks the export manifest and every exported split SHA before use.

## Real CPU training pipeline

\`\`\`mermaid
flowchart TB
    A["Synthetic fixture OR approved ADA-Datasets export"] --> B["SHA256 + split checks"]
    B --> C["Byte tokenizer: 256 IDs (CPU oracle only)"]
    C --> D["Multi-head causal attention + top-K SwiGLU MoE"]
    D --> E["Next-token CE + reverse-mode autodiff"]
    E --> F["Gradient clipping + AdamW update"]
    F --> G["SHA-protected atomic checkpoint"]
    G --> H["Resume / validation evaluation"]
\`\`\`

## Architecture and code ownership

- \`alloy-core::graph\`: independent scalar autodiff / VJP reference.
- \`alloy-core::model\`: causal attention + expert routing, Python source parity **not proven**.
- \`alloy-core::optim\`: deterministic AdamW with optimizer state.
- \`alloy-core::data\`: controlled, byte-level JSONL export adapter with split/hash checks.
- \`alloy-core::checkpoint\`: optimizer, weights, cursor and corpus lineage; digest check.
- \`alloy-core::mesh\`: topology feasibility only; **no collectives executed**.
- \`alloy-cli\`: train, demo, evaluate, inspect, plan.
- \`docs/ROADMAP.md\`: exact engineering gates for real Burn/CubeCL, CUDA/ROCm, NCCL/RCCL, TP/PP/EP/DP and 131B.

## Security and data integrity

Private data and production checkpoints are ignored in Git. Never commit policies, credentials or raw corpus documents. Governance and rights checks stay in ADA-Datasets; this repository validates only the signed-off exported documents and separately supplied SHA pin. SHA-256 is **integrity evidence, not a signature or authorization**. The CPU checkpoint is intended for non-adversarial single-process experiments; the distributed checkpoint format and hardening are future work. No auto-execution of arbitrary GPU jobs.

## Non-goals of v0.1

No CUDA or ROCm kernels, no collective communication, no real distributed training, no BF16, no Mamba architecture, no native BPE-ID packing, no GPU optimizer sharding, no distributed recovery, no true 131B training. We do not describe these as completed. Development must pass numerical parity and fault-injection gates before larger stages.

Licensed Apache-2.0. No claim of novel or patentable techniques is established by this implementation.
