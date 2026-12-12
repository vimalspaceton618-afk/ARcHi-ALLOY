#!/usr/bin/env python3
"""Generate numerical traces with the pinned CPU Python TARS implementation."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def parameter_layout(config):
    yield "token_embedding.weight", None, False
    yield "position_embedding.weight", None, False
    for layer in range(config.n_layers):
        prefix = f"blocks.{layer}"
        yield f"{prefix}.attention_norm.weight", None, False
        for index in range(3):
            yield (f"{prefix}.attention.query_key_value.weight",
                   slice(index * config.d_model, (index + 1) * config.d_model), True)
        yield f"{prefix}.attention.output.weight", None, True
        yield f"{prefix}.moe_norm.weight", None, False
        yield f"{prefix}.moe.router.weight", None, True
        for expert in range(config.n_experts):
            for projection in ("gate", "value", "output"):
                yield f"{prefix}.moe.experts.{expert}.{projection}.weight", None, True
    yield "final_norm.weight", None, False


def trace(module, torch, *, name, experts, top_k, layers, samples, tie=False, batched=False):
    torch.manual_seed(6731)
    config = module.NeuralConfig(
        vocab_size=16, max_seq_len=3, d_model=8, n_layers=layers, n_heads=2,
        d_ff=8, n_experts=experts, top_k=top_k, dropout=0.0, router_aux_weight=0.01,
    )
    net = module.TarsSparseTransformer(config).double().train()
    if tie:
        # Exact two-expert boundary tie at the first step; compare the actual
        # pinned torch.topk tie choice. Subsequent updates can break the tie.
        with torch.no_grad():
            net.blocks[0].moe.router.weight.zero_()
    params = dict(net.named_parameters())
    layout = list(parameter_layout(config))

    def flatten(extract):
        values = []
        for key, part, transpose in layout:
            parameter = params[key]
            tensor = extract(parameter)
            if part is not None:
                tensor = tensor[part]
            if transpose:
                tensor = tensor.transpose(0, 1)
            values.extend(tensor.reshape(-1).tolist())
        if len(values) != sum(p.numel() for p in params.values()):
            raise AssertionError("Flat Rust layout lost parameters")
        return values

    def state_tensor(parameter, key):
        value = optimizer.state.get(parameter, {}).get(key)
        return torch.zeros_like(parameter) if value is None else value

    weights = flatten(lambda p: p.detach())
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=0.01, foreach=False)
    # Reproduce the pinned SparseMoE selection from each actual router output.
    # Detach the hook input so recording a route cannot change the graph.
    routes = []

    def record_routes(_module, _inputs, logits):
        probabilities = torch.softmax(logits.detach(), dim=-1)
        routes.append(torch.topk(probabilities, top_k, dim=-1).indices.tolist())

    hooks = [block.moe.router.register_forward_hook(record_routes) for block in net.blocks]
    steps = []
    for tokens, targets, mask in samples:
        optimizer.zero_grad(set_to_none=True)
        # ADA targets are already shifted and use ADA token roles. The
        # source labels API shifts targets and assumes ByteTokenizer IDs.
        routes.clear()
        forward = net(torch.tensor(tokens if batched else [tokens], dtype=torch.long))
        active = torch.tensor(mask, dtype=torch.bool)
        language = torch.nn.functional.cross_entropy(
            (forward["logits"] if batched else forward["logits"][0])[active],
            torch.tensor(targets)[active])
        auxiliary = forward["router_loss"]
        total = language + config.router_aux_weight * auxiliary
        total.backward()
        gradients = flatten(lambda p: torch.zeros_like(p) if p.grad is None else p.grad)
        present = flatten(lambda p: torch.full_like(p, p.grad is not None, dtype=torch.bool))
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimizer.step()

        def counter(parameter):
            return torch.full_like(parameter, int(optimizer.state.get(parameter, {}).get("step", 0)),
                                   dtype=torch.long)

        steps.append({
            "input": tokens, "target": targets, "mask": mask,
            "routes": list(routes),
            "logits": forward["logits"].detach().reshape(-1).tolist(),
            "language_loss": language.item(), "router_aux_loss": auxiliary.item(),
            "total_loss": total.item(), "gradient_norm": norm.item(),
            "gradients": gradients, "present": present,
            "after_adamw": flatten(lambda p: p.detach()),
            "first": flatten(lambda p: state_tensor(p, "exp_avg")),
            "second": flatten(lambda p: state_tensor(p, "exp_avg_sq")),
            "individual_steps": flatten(counter),
        })
    for hook in hooks:
        hook.remove()
    if name == "top1_sparse":
        patterns = {tuple(step["present"]) for step in steps}
        if len(patterns) < 2 or not any(not flag for flag in steps[0]["present"]):
            raise AssertionError("Sparse trace must change expert optimizer activity")
    return {
        "name": name,
        "config": {
            "vocab_size": config.vocab_size, "context": config.max_seq_len,
            "width": config.d_model, "heads": config.n_heads, "ff_width": config.d_ff,
            "layers": config.n_layers, "experts": config.n_experts, "top_k": config.top_k,
        },
        "weights": weights, "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tars-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location(
        "alloy_pinned_tars_neural", args.tars_root / "tars" / "neural.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load pinned TARS source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    mixed = ([1, 6, 3], [6, 3, 11], [True, False, True])
    prefix = ([5, 4, 7], [4, 7, 15], [True, False, False])
    suffix = ([7, 9, 12], [9, 12, 8], [False, False, True])
    full = ([6, 5], [5, 11], [True, True])
    cases = [
        trace(module, torch, name="gate0_top2", experts=3, top_k=2, layers=1,
              samples=[mixed, prefix, suffix, full]),
        trace(module, torch, name="top1_sparse", experts=4, top_k=1, layers=1,
              samples=[([i], [(i + 1) % 16], [True]) for i in (1, 6, 3, 10, 2)]),
        trace(module, torch, name="two_expert_boundary_tie", experts=2, top_k=1,
              layers=1, samples=[mixed, prefix, suffix], tie=True),
        trace(module, torch, name="all_experts_two_layers", experts=3, top_k=3,
              layers=2, samples=[full, suffix, mixed]),
    ]
    # A single Python graph sees all ranks together. This independently checks
    # both global denominators and sparse activity across unequal target masks.
    empty = ([2, 3, 4], [3, 4, 5], [False, False, False])
    batches = [tuple(zip(a, b)) for a, b in
               [(mixed, prefix), (empty, suffix), (prefix, mixed), (suffix, empty)]]
    parallel = trace(module, torch, name="two_rank_global", experts=4, top_k=2,
                     layers=2, samples=batches, batched=True)
    # Each four-row batch is one Python forward/backward and one optimizer
    # update. Rust processes rows 0–1 and 2–3 in separate rounds. The second
    # step has no supervised targets in round one, but its routes still count.
    dense = ([8, 11, 6], [11, 6, 2], [True, True, True])
    masked = ([13, 2, 7], [2, 7, 4], [False, False, False])
    accumulated = [
        tuple(zip(mixed, prefix, empty, suffix)),
        tuple(zip(empty, masked, dense, mixed)),
        tuple(zip(suffix, masked, prefix, dense)),
        tuple(zip(dense, mixed, suffix, prefix)),
    ]
    parallel_accumulated = trace(
        module, torch, name="two_rank_two_round_global", experts=4, top_k=2,
        layers=2, samples=accumulated, batched=True)
    fixture = {
        "parallel": parallel,
        "parallel_accumulated": parallel_accumulated,
        "reference": "Python TARS tars.neural.TarsSparseTransformer",
        "torch_version": torch.__version__,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    for case in cases:
        print(f'{case["name"]}: {len(case["weights"])} parameters, {len(case["steps"])} updates')


if __name__ == "__main__":
    main()
