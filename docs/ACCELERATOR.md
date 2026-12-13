# Burn/CubeCL backend evidence gates

See the [v0.9 multi-GPU guide](MULTI_GPU.md) for the experimental
single-host executor, exact commands and remaining hardware checks.
The CPU oracle remains the reference. GPU features are opt-in.

## v0.8 CPU evidence

Burn 0.22.1 Flex runs FP32 forward, backward and sparse AdamW math. The
coordinator gathers active parameters into tensors and scatters the results
back to host arrays each step. Inactive experts keep their weights, moments
and clocks. An active zero gradient still advances its clock. Bias correction
uses host-computed per-weight factors. The v5 JSON payload stores FP32 values
exactly in the shared FP64 containers and rejects missing clocks or values
that cannot round-trip through FP32. This design does host transfers and
duplicates work for verification. It provides no GPU throughput estimate.

Training compares the graph with the FP64 oracle and the tensor optimizer
with scalar AdamW on the same Burn gradients. An error discards the staged
update. The native reader owns the cursor and checks governance before each
checkpoint publication. CI interrupts the verifier after step one, resumes
from disk and compares the final file against a continuous four-step run.
Atomic replacement protects the previous file on an interrupted write.
Power-loss durability and multi-writer coordination remain untested.

### Reproduce the Python comparison

Use Python 3.12, CPU PyTorch 2.6.0, Rust 1.100.0 and the locked workspace.
Place the pinned [TARS source](https://github.com/vimalspaceton618-afk/ADA/blob/b9f5f2fdc04f9cf096c5361b758c6ab2a636f54f/Next-gen-src/Tars/tars/neural.py)
at `/tmp/tars-ref/tars/neural.py`. The CI parity job automates this setup.

```sh
python tools/tars_gate0_reference.py --tars-root /tmp/tars-ref --output /tmp/trace.json
cargo run --locked -p alloy-cli -- tars-parity --fixture /tmp/trace.json
cargo run --locked -p alloy-cli --features burn-flex -- burn-tars-parity --fixture /tmp/trace.json
```

The local v0.8 CPU run replayed 15 updates from four initial models. It
covered top-2, sparse top-1, an exact two-expert boundary tie and two layers
with all experts active. Every ordered route, gradient presence bit and
per-weight clock matched. Each row gives the maximum over all steps.

| Quantity | Observed error | Rejection threshold |
|---|---:|---:|
| Logits, absolute | 1.44e-7 | 1e-4 |
| Objective, absolute | 1.77e-7 | 3e-3 |
| Gradient, relative L2 | 5.48e-7 | 5e-3 |
| Weight, absolute | 4.06e-6 | 5e-5 |
| First moment, absolute | 1.35e-7 | 5e-5 |
| Second moment, absolute | 1.22e-9 | 5e-7 |

The table above records the historical four-case run. The current generator
checks the pinned source digest before importing Python and adds two three-step
traces. Both start from identical weights and inputs with 260 vocabulary entries.
One calls TARS with native labels, including the final position in router
statistics while ignoring byte PAD 256 and the final target. The other applies
an external mask that supervises ID 256. The initial logits and routes must
agree, and the two gradients must differ. CPU parity checks every ordered route
and logit, including positions without a supervised target. Burn reports the
full six-case, 21-step comparison in the `burn-python-parity` artifact.

The scalar oracle chooses lower expert IDs on exact ties. Its four-expert
tie test documents this policy independently of PyTorch's unspecified tie
order. Fixtures use imported initial weights and zero dropout. Matching
random initialization and nonzero dropout still needs separate evidence.

## Single-device parity

Run the same frozen Python reference on one explicitly selected card with
the matching vendor runtime installed. Use a fresh trace from the generator
above. Each command checks device availability and physical identity, then
uses that card for both the FP32 graph and sparse tensor AdamW.

```sh
cargo run --locked -p alloy-cli --features multi-cuda -- burn-tars-parity --fixture /tmp/trace.json --backend cuda --device 0
cargo run --locked -p alloy-cli --features multi-rocm -- burn-tars-parity --fixture /tmp/trace.json --backend rocm --device 0
```

Record the JSON report with the exact revision, driver and trace digest.
Require a successful exit, six cases and 21 updates, the intended hardware,
and matching routes, gradient presence and clocks. This comparison covers
tiny FP32 fixtures. BF16 and multi-device results require separate runs.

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

## Evidence required before claiming hardware support

1. **CPU numerical comparison.** Verify forward logits, masked language and
   routing loss, gradients, sparse optimizer activity, moments, and disk
   restart across mixed top-k, boundary ties, and packed masks. The pinned
   traces use frozen weights, dropout zero, and a defined two-expert tie case.
   Expand initialization, dropout and additional routing boundaries before
   treating the adapter as interchangeable with the source.
2. **Multi-device runs.** On explicitly authorized hardware, record exact device,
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
