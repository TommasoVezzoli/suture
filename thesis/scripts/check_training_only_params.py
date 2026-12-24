"""
===============================================================================
File:               check_training_only_params.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Which of RF-DETR-Large's parameters inference never uses. The network
                    trains with 13 groups of 300 queries and runs one group at inference.

                    On the evaluated model, with one random input on the CPU:
                      1. forward hooks list every parameter-owning module that is never
                         called;
                      2. the suspected parameters (the encoder-output heads of groups 1 to
                         12 and the query-embedding rows from 300 on) get large noise, and
                         both outputs must stay bit-identical;
                      3. as a control, a used parameter is changed and the outputs must
                         change.
                    The count is in results_final/RESULTS.md. Takes about two minutes.

Usage (from thesis/):
    python scripts/check_training_only_params.py
===============================================================================
"""
import sys
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from networks.rfdetr_large.adapter import build, INPUT_PX  # noqa: E402

torch.manual_seed(0)
model = build(device="cpu")
x = torch.randn(1, 3, INPUT_PX, INPUT_PX, generator=torch.Generator().manual_seed(1))

called = set()
owners = {n: m for n, m in model.named_modules() if any(True for _ in m.parameters(recurse=False))}
hooks = [m.register_forward_hook(lambda mod, i, o, n=n: called.add(n)) for n, m in owners.items()]


def run():
    with torch.no_grad():
        out = model(x)
    return {k: v.clone() for k, v in out.items() if torch.is_tensor(v)}


ref = run()
for h in hooks:
    h.remove()
total = sum(p.numel() for p in model.parameters())
never = {n: sum(p.numel() for p in m.parameters(recurse=False)) for n, m in owners.items() if n not in called}
print(f"total parameters {total:,}; parameter-owning modules {len(owners)}; never called {len(never)}, "
      f"{sum(never.values()):,} parameters")
for n, p in sorted(never.items()):
    print(f"   never called: {n:<55} {p:>9,}")

# 2. perturb the suspected parameters
nq = 300
suspect = 0
with torch.no_grad():
    for n, m in model.named_modules():
        parts = n.split(".")
        if (len(parts) >= 3 and parts[0] == "transformer"
                and parts[1] in ("enc_output", "enc_output_norm", "enc_out_class_embed", "enc_out_bbox_embed")
                and parts[2].isdigit() and int(parts[2]) >= 1):
            for p in m.parameters(recurse=False):
                p.add_(torch.randn_like(p) * 10.0); suspect += p.numel()
    for name in ("refpoint_embed", "query_feat"):
        w = getattr(model, name).weight
        w[nq:].add_(torch.randn_like(w[nq:]) * 10.0); suspect += w[nq:].numel()
pert = run()
same = all(torch.equal(ref[k], pert[k]) for k in ref)
print(f"perturbed {suspect:,} suspected parameters; outputs bit-identical: {same}; "
      f"max |diff| {max((ref[k] - pert[k]).abs().max().item() for k in ref):.3g}")

# 3. control: a parameter that is used
with torch.no_grad():
    model.query_feat.weight[0].add_(1.0)
ctrl = run()
print(f"control (query_feat row 0 +1): outputs changed: {not all(torch.equal(pert[k], ctrl[k]) for k in ref)}; "
      f"max |diff| {max((pert[k] - ctrl[k]).abs().max().item() for k in ref):.3g}")
print("output keys:", sorted(ref))
