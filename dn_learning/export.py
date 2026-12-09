"""Export the local-nav actor for deployment (ONNX -> TensorRT on the companion computer).

The exported graph is one control step:  (obs (1, D), h (1, 1, H)) -> (action (1, 3) in [-1, 1], h')
with the schema fingerprint stored as ONNX metadata so the runtime node can
refuse a mismatched model (same rule as checkpoints).

    python -m dn_learning.export --checkpoint runs/.../final.pt --out actor.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dn_learning.infra import load_checkpoint
from dn_learning.models import LocalNavActorCritic


class _ActorStep(torch.nn.Module):
    def __init__(self, policy: LocalNavActorCritic):
        super().__init__()
        self.p = policy

    def forward(self, obs, h):
        f = self.p._features(obs)[None]
        out, h2 = self.p.gru(f, h)
        return torch.tanh(self.p.mu(out[0])), h2


def export_onnx(policy: LocalNavActorCritic, path: str | Path, opset: int = 17) -> Path:
    policy.eval()
    step = _ActorStep(policy)
    obs = torch.zeros(1, policy.schema.obs_dim)
    h = torch.zeros(1, 1, policy.hidden)
    path = Path(path)
    torch.onnx.export(step, (obs, h), str(path), input_names=["obs", "h"], output_names=["action", "h_out"],
                      opset_version=opset, dynamo=False)
    try:
        import onnx
        model = onnx.load(str(path))
        meta = model.metadata_props.add()
        meta.key, meta.value = "dn_schema_fingerprint", policy.schema.fingerprint()
        onnx.save(model, str(path))
    except ImportError:
        pass
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from dn_core.schemas import local_nav_schema_from_dict
    from dn_sim.tasks.local_nav import PRIVILEGED_DIM
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    schema = local_nav_schema_from_dict(blob["schema"])
    hidden = (blob.get("config") or {}).get("hidden", 128)
    policy = LocalNavActorCritic(schema, schema.obs_dim + PRIVILEGED_DIM, hidden=hidden)
    load_checkpoint(args.checkpoint, policy, schema)
    print(export_onnx(policy, args.out))


if __name__ == "__main__":
    main()
