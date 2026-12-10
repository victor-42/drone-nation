"""Export the search-v2 scorer actor to ONNX (the critic / value head is not exported).

Graph: (map (1,C,M,M) f32, tokens (1,K,F) f32, mask (1,K) bool, global (1,G) f32) -> logits (1,K).
The schema fingerprint is stored as ONNX metadata (`dn_schema_fingerprint`, `dn_schema`) so the runtime
(`dn_core.search.runtime.OnnxScorerRuntime`) refuses a model built for other observation semantics.

    python -m dn_learning.export_search --checkpoint <run>/ckpt/best.pt --out best.onnx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


class _Actor(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, map_planes, tokens, mask, glob):
        return self.m(map_planes, tokens, mask, glob)


def export_scorer_onnx(model, path: str | Path, opset: int = 17) -> Path:
    import copy
    model = copy.deepcopy(model).cpu().eval()
    model.eval()
    s = model.schema
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    args = (torch.zeros(1, s.map_channels, s.map_size, s.map_size), torch.zeros(1, s.max_candidates, s.token_dim),
            torch.ones(1, s.max_candidates, dtype=torch.bool), torch.zeros(1, s.global_dim))
    fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)      # the fused MHA kernel has no ONNX export
    try:
        torch.onnx.export(_Actor(model), args, str(path), input_names=["map", "tokens", "mask", "global"],
                          output_names=["logits"], opset_version=opset, dynamo=False)
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
    try:
        import onnx
        m = onnx.load(str(path))
        for k, v in (("dn_schema_fingerprint", s.fingerprint()), ("dn_schema", json.dumps(s.as_dict()))):
            meta = m.metadata_props.add()
            meta.key, meta.value = k, v
        onnx.save(m, str(path))
    except ImportError:
        pass
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from dn_learning.train_search import load_scorer
    model, _, _ = load_scorer(args.checkpoint)
    print(export_scorer_onnx(model, args.out))


if __name__ == "__main__":
    main()
