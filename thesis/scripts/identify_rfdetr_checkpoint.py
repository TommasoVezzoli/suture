"""
===============================================================================
File:               identify_rfdetr_checkpoint.py
Project:            suture / thesis
Author:             Tommaso Vezzoli
Description:        Identify which RF-DETR configuration a checkpoint is from its tensor
                    shapes: two different architectures are both published as "large". No
                    image is read and nothing is evaluated.

Usage (from thesis/):
    python scripts/identify_rfdetr_checkpoint.py <path.pth>
    python scripts/identify_rfdetr_checkpoint.py --self-test RFDETRLargeConfig
===============================================================================
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_EXTRAS = __import__("networks.vendored", fromlist=["x"]).extras_dir(required=False)
if _EXTRAS.is_dir() and str(_EXTRAS) not in sys.path:
    sys.path.append(str(_EXTRAS))


def P(*a):
    print(*a, file=sys.stderr, flush=True)


# Every public variant the answer could be. The segmentation configurations are told
# apart by the positional grid alone. Two detectors are called "Large",
# `RFDETRLargeConfig` (2026) and `RFDETRLargeDeprecatedConfig`, and differ in encoder
# family, decoder width and patch size as well, so the match uses all four.
VARIANTS = [
    # plain detectors — no segmentation head
    "RFDETRNanoConfig", "RFDETRSmallConfig", "RFDETRMediumConfig",
    "RFDETRBaseConfig", "RFDETRLargeConfig", "RFDETRLargeDeprecatedConfig",
    # segmentation variants
    "RFDETRSegNanoConfig", "RFDETRSegSmallConfig", "RFDETRSegMediumConfig",
    "RFDETRSegLargeConfig", "RFDETRSegXLargeConfig", "RFDETRSeg2XLargeConfig",
]


def _shim():
    """`rfdetr`'s entry point imports a `deprecate` API the venv lacks."""
    import types
    if "deprecate" not in sys.modules or not hasattr(
            sys.modules["deprecate"], "deprecated_class"):
        m = types.ModuleType("deprecate")
        n = lambda *a, **k: (lambda c: c)  # noqa: E731
        m.deprecated_class = n
        m.deprecated = n
        m.void = lambda *a, **k: None
        sys.modules["deprecate"] = m


def reference_table():
    """Every candidate variant's identity-bearing fields, from the package itself.

    `enc_width` is the DINOv2 encoder's width and `hidden_dim` the decoder's;
    they are different numbers and both are readable from a checkpoint. The map from
    encoder name to width is imported from `rfdetr`, never restated here, so this
    table cannot drift from the package it claims to describe.
    """
    _shim()
    import rfdetr.config as C
    from rfdetr.models.backbone.dinov2 import size_to_width
    out = {}
    for nm in VARIANTS:
        c = getattr(C, nm)(pretrain_weights=None, num_classes=90).model_dump()
        enc = c.get("encoder") or ""
        out[nm.replace("RFDETR", "").replace("Config", "")] = {
            "resolution": c.get("resolution"),
            "pos_grid": c.get("positional_encoding_size"),
            "pos_tokens": (c.get("positional_encoding_size") or 0) ** 2,
            "dec_layers": c.get("dec_layers"),
            "num_queries": c.get("num_queries"),
            "group_detr": c.get("group_detr"),
            "patch_size": c.get("patch_size"),
            "encoder": enc,
            "enc_width": size_to_width.get(enc.rsplit("_", 1)[-1]),
            "hidden_dim": c.get("hidden_dim"),
            "seg_head": bool(c.get("segmentation_head")),
            "projector": ",".join(c.get("projector_scale") or []),
        }
    return out


def probe(state: dict):
    """Read the identity-bearing shapes out of a state dict."""
    facts = {}

    # --- positional embedding: THE discriminator between Medium and Large ----
    for k, v in state.items():
        if "position_embeddings" in k or re.search(r"pos_embed$", k):
            if hasattr(v, "shape") and len(v.shape) >= 2:
                tokens = int(v.shape[-2])
                facts["pos_embed_key"] = k
                facts["pos_embed_shape"] = tuple(v.shape)
                facts["pos_tokens"] = tokens
                g = round(tokens ** 0.5)
                if g * g == tokens:
                    facts["pos_grid"] = g
                elif (g := round((tokens - 1) ** 0.5)) * g == tokens - 1:
                    facts["pos_grid"] = g       # a cls token rides along
                break

    # --- decoder depth ------------------------------------------------------
    layers = set()
    for k in state:
        m = re.search(r"decoder\.layers\.(\d+)\.", k)
        if m:
            layers.add(int(m.group(1)))
    if layers:
        facts["dec_layers"] = max(layers) + 1

    # --- queries: rows are num_queries x group_detr during training ---------
    for k, v in state.items():
        if re.search(r"^(query_feat|refpoint_embed|tgt_embed)\.weight$", k) and hasattr(v, "shape"):
            facts.setdefault("query_tensors", []).append((k, tuple(v.shape)))

    # --- class head: its columns ARE the decoder width -----------------------
    # `hidden_dim` (decoder) and the encoder width are different numbers and
    # both are identity-bearing. `dinov2_windowed_small` is a 384-wide ViT-S
    # feeding a 256-wide decoder; `dinov2_windowed_base` is 768 feeding 384.
    for k, v in state.items():
        if re.search(r"class_embed.*weight$", k) and hasattr(v, "shape") and v.dim() == 2:
            facts.setdefault("class_head_out", int(v.shape[0]))
            facts.setdefault("hidden_dim", int(v.shape[1]))

    # --- segmentation head: present as tensors, or absent --------------------
    # Read from the state dict: a plain detector carries no `segmentation_head.*`.
    seg = [k for k in state if k.startswith("segmentation_head.")
           or ".segmentation_head." in k]
    facts["seg_head"] = bool(seg)
    facts["seg_head_tensors"] = len(seg)

    # --- encoder width ------------------------------------------------------
    for k, v in state.items():
        if "patch_embeddings.projection.weight" in k and hasattr(v, "shape"):
            facts["encoder_hidden"] = int(v.shape[0])
            facts["patch_size"] = int(v.shape[-1])
            break
    return facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", help="path to the .pth to identify")
    ap.add_argument("--self-test", default=None,
                    help="identify a freshly built PUBLIC config instead of a "
                         "file, to prove the probe itself works")
    args = ap.parse_args()

    ref = reference_table()
    P(f"{'variant':17s} {'res':>5s} {'grid':>5s} {'patch':>5s} {'encW':>5s} "
      f"{'hdim':>5s} {'dec':>4s} {'queries':>8s} {'grp':>4s} {'rows':>6s} "
      f"{'seg':>4s} {'proj':>7s}")
    for nm, r in ref.items():
        rows = (r["num_queries"] or 0) * (r["group_detr"] or 1)
        P(f"{nm:17s} {str(r['resolution']):>5s} {str(r['pos_grid']):>5s} "
          f"{str(r['patch_size']):>5s} {str(r['enc_width']):>5s} "
          f"{str(r['hidden_dim']):>5s} {str(r['dec_layers']):>4s} "
          f"{str(r['num_queries']):>8s} {str(r['group_detr']):>4s} {rows:>6d} "
          f"{('Y' if r['seg_head'] else 'n'):>4s} {r['projector']:>7s}")
    P("")

    if args.self_test:
        _shim()
        from networks.rfdetr_large.boxes import build_rfdetr
        P(f"--- SELF-TEST on a freshly built {args.self_test} (random weights) ---")
        state = build_rfdetr(args.self_test).state_dict()
    else:
        if not args.ckpt:
            raise SystemExit("give a checkpoint path, or --self-test <Config>")
        import torch
        P(f"--- reading {args.ckpt} (shapes only; weights are never used) ---")
        obj = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        state = obj
        for key in ("model", "state_dict", "ema", "model_ema"):
            if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                P(f"    unwrapping checkpoint['{key}']")
                state = state[key]
                break
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]

    state = {k: v for k, v in state.items() if hasattr(v, "shape")}
    P(f"    {len(state)} tensors")
    facts = probe(state)
    P("")
    for k, v in facts.items():
        if k == "query_tensors":
            for kk, ss in v:
                P(f"  {'query tensor':22s} {kk}  {ss}")
        else:
            P(f"  {k:22s} {v}")

    # --- the verdict --------------------------------------------------------
    P("")
    # Match on every shape fact that was read, not on `pos_grid` alone.
    #: probed fact -> reference column. `None` on either side abstains.
    KEYS = [("pos_grid", "pos_grid"), ("dec_layers", "dec_layers"),
            ("patch_size", "patch_size"), ("encoder_hidden", "enc_width"),
            ("hidden_dim", "hidden_dim"), ("seg_head", "seg_head")]
    used = [(f, c) for f, c in KEYS if facts.get(f) is not None]
    hits = []
    for nm, r in ref.items():
        if all(r[c] == facts[f] for f, c in used):
            hits.append(nm)
    P("VERDICT — matched on " + ", ".join(
        f"{f}={facts[f]}" for f, _ in used))
    P(f"  consistent public variant(s): {hits or 'NONE — a custom config'}")
    if len(hits) == 1:
        r = ref[hits[0]]
        P(f"  => RFDETR{hits[0]}  (resolution {r['resolution']}, "
          f"{r['num_queries']} queries, encoder {r['encoder']}, "
          f"projector {r['projector']})")
    elif len(hits) > 1:
        P("  AMBIGUOUS — the shapes read do not separate these; the file is")
        P("    NOT identified and nothing may be built from it yet.")
    P("")
    P("Shapes only. This says which ARCHITECTURE the checkpoint is, which is")
    P("  what decides the public target. It is not a measurement of the model.")


if __name__ == "__main__":
    main()
