#!/usr/bin/env python3
"""Generate numerical traces with the pinned CPU Python TARS implementation."""
from __future__ import annotations

import argparse
import hashlib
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


def trace(module, torch, *, name, experts, top_k, layers, samples, tie=False, batched=False,
          native_labels=False, vocab_size=16, context=3):
    torch.manual_seed(6731)
    config = module.NeuralConfig(
        vocab_size=vocab_size, max_seq_len=context, d_model=8, n_layers=layers, n_heads=2,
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
        routes.clear()
        inputs = torch.tensor(tokens if batched else [tokens], dtype=torch.long)
        if native_labels:
            # Preserve the final input in attention and MoE statistics. Only
            # its target is absent. Python performs the shift inside forward.
            forward = net(inputs, labels=inputs)
            pad = module.ByteTokenizer.pad_id
            targets = tokens[1:] + [pad]
            mask = [target != pad for target in targets]
            language = forward["language_loss"]
            total = forward["loss"]
        else:
            # The ADA release already provides shifted targets and their mask.
            forward = net(inputs)
            active = torch.tensor(mask, dtype=torch.bool)
            language = torch.nn.functional.cross_entropy(
                (forward["logits"] if batched else forward["logits"][0])[active],
                torch.tensor(targets)[active])
            total = language + config.router_aux_weight * forward["router_loss"]
        auxiliary = forward["router_loss"]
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
    source = args.tars_root / "tars" / "neural.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != "b67e694b40072ee3707545e4cb8df7f2580e416dbc7ce4c66ea8d984e599913a":
        raise ValueError("Expected the pinned TARS neural.py from b9f5f2fdc04f")
    spec = importlib.util.spec_from_file_location("alloy_pinned_tars_neural", source)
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
    # Use identical weights and inputs in both cases. Native byte labels
    # ignore 256, while the ADA row deliberately supervises that same ID.
    rows = [[257, 67, 258, 256], [257, 98, 256, 256], [257, 2, 3, 258]]
    common = dict(experts=3, top_k=2, layers=2, vocab_size=260, context=4)
    native = trace(module, torch, name="tars_native_labels", native_labels=True,
                   samples=[(row, None, None) for row in rows], **common)
    packed = trace(module, torch, name="ada_token_256",
                   samples=[(row, row[1:] + [9], [True, True, True, False])
                            for row in rows], **common)
    if (native["weights"] != packed["weights"]
            or native["steps"][0]["routes"] != packed["steps"][0]["routes"]
            or native["steps"][0]["logits"] != packed["steps"][0]["logits"]
            or native["steps"][0]["gradients"] == packed["steps"][0]["gradients"]):
        raise AssertionError("Expected identical initial forward passes and distinct objectives")
    cases.extend([native, packed])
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
        "source_sha256": digest,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    for case in cases:
        print(f'{case["name"]}: {len(case["weights"])} parameters, {len(case["steps"])} updates')


if __name__ == "__main__":
    main()
