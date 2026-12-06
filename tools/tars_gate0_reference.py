#!/usr/bin/env python3
"""Generate a fresh, pinned Python TARS CPU fixture for ALLOY Gate 0.

This script deliberately uses the ACTUAL TARS source, not an independently
rewritten formula. It exports shared tiny-model parameters and gradients in
ALLOY's flattened Rust layout for precise one-step numerical comparison.
Usage:
  python tools/tars_gate0_reference.py --tars-root /tmp/ada/Next-gen-src/Tars \
      --output /tmp/tars-reference.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tars-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import importlib.util
    import torch
    import torch.nn.functional as F
    # Load the exact pinned neural.py without package __init__ side effects.
    spec = importlib.util.spec_from_file_location(
        "alloy_pinned_tars_neural", args.tars_root / "tars" / "neural.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load pinned TARS source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    NeuralConfig = module.NeuralConfig
    TarsSparseTransformer = module.TarsSparseTransformer

    torch.manual_seed(6731)
    config = NeuralConfig(
        vocab_size=16, max_seq_len=3, d_model=8, n_layers=1, n_heads=2,
        d_ff=8, n_experts=3, top_k=2, dropout=0.0, router_aux_weight=0.01,
    )
    net = TarsSparseTransformer(config).double()
    net.train()

    # Input and next-token targets are ALREADY shifted by the official
    # ADA packed loader. The native TARS forward labels= API shifts again
    # and has a fixed ByteTokenizer.pad_id, so use its forward logits and
    # apply the supplied target mask here to compare the same objective.
    input_ids = [1, 6, 3]
    target_ids = [6, 3, 11]
    mask = [True, False, True]
    input_tensor = torch.tensor([input_ids], dtype=torch.long)
    target_tensor = torch.tensor(target_ids, dtype=torch.long)
    mask_tensor = torch.tensor(mask, dtype=torch.bool)
    forward = net(input_tensor)
    language = F.cross_entropy(
        forward["logits"].reshape(-1, config.vocab_size)[mask_tensor],
        target_tensor[mask_tensor],
    )
    auxiliary = forward["router_loss"]
    total = language + config.router_aux_weight * auxiliary
    total.backward()

    params = dict(net.named_parameters())
    weights, gradients = [], []
    layout_entries = []

    def add_parameter(name, *, part=None, transpose=False):
        layout_entries.append((name, part, transpose))
        parameter = params[name]
        tensor = parameter.detach()
        grad = parameter.grad
        if part is not None:
            a, b = part
            tensor = tensor[a:b]
            if grad is not None:
                grad = grad[a:b]
        if transpose:
            tensor = tensor.transpose(0, 1)
            if grad is not None:
                grad = grad.transpose(0, 1)
        tensor = tensor.contiguous()
        weights.extend(float(x) for x in tensor.reshape(-1).tolist())
        if grad is None:
            gradients.extend([0.0] * tensor.numel())
        else:
            gradients.extend(float(x) for x in grad.contiguous().reshape(-1).tolist())

    add_parameter("token_embedding.weight")
    add_parameter("position_embedding.weight")
    for layer in range(config.n_layers):
        prefix = f"blocks.{layer}"
        add_parameter(f"{prefix}.attention_norm.weight")
        qkv_name = f"{prefix}.attention.query_key_value.weight"
        for index in range(3):
            add_parameter(qkv_name, part=(index * config.d_model, (index + 1) * config.d_model),
                          transpose=True)
        add_parameter(f"{prefix}.attention.output.weight", transpose=True)
        add_parameter(f"{prefix}.moe_norm.weight")
        add_parameter(f"{prefix}.moe.router.weight", transpose=True)
        for expert in range(config.n_experts):
            eprefix = f"{prefix}.moe.experts.{expert}"
            add_parameter(f"{eprefix}.gate.weight", transpose=True)
            add_parameter(f"{eprefix}.value.weight", transpose=True)
            add_parameter(f"{eprefix}.output.weight", transpose=True)
    add_parameter("final_norm.weight")

    torch_model_count = sum(p.numel() for p in net.parameters())
    if len(weights) != torch_model_count or len(gradients) != torch_model_count:
        raise AssertionError(
            f"Flat Rust layout missing weights: {len(weights)} / {torch_model_count}"
        )
    # Compare a real AdamW step, including skip-on-None behavior for
    # inactive experts. This has the same clipping and optimizer policy as
    # ALLOY's CPU reference, not an inferred weight-update formula.
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=0.01)
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
    optimizer.step()
    updated_weights = []
    for name, part, transpose in layout_entries:
        tensor = params[name].detach()
        if part is not None:
            tensor = tensor[part[0]:part[1]]
        if transpose:
            tensor = tensor.transpose(0, 1)
        updated_weights.extend(float(x) for x in tensor.contiguous().reshape(-1).tolist())
    if len(updated_weights) != torch_model_count:
        raise AssertionError("Python AdamW fixture has incorrect weight count")

    fixture = {
        "reference": "Python TARS tars.neural.TarsSparseTransformer",
        "torch_version": torch.__version__,
        "config": {
            "vocab_size": config.vocab_size,
            "context": config.max_seq_len,
            "width": config.d_model,
            "heads": config.n_heads,
            "ff_width": config.d_ff,
            "layers": config.n_layers,
            "experts": config.n_experts,
            "top_k": config.top_k,
        },
        "weights": weights,
        "gradients": gradients,
        "after_adamw": updated_weights,
        "input": input_ids,
        "target": target_ids,
        "mask": mask,
        "language_loss": float(language.item()),
        "router_aux_loss": float(auxiliary.item()),
        "total_loss": float(total.item()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({
        "parameters": len(weights),
        "source": fixture["reference"],
        "language_loss": fixture["language_loss"],
        "router_aux_loss": fixture["router_aux_loss"],
        "total_loss": fixture["total_loss"],
        "reference_fixture": str(args.output),
    }))


if __name__ == "__main__":
    main()
