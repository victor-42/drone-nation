"""Deployable search-v2 runtime (ADR 0012 §6): onboard observation builder + ONNX scorer.

    builder = SearchObsBuilder(schema, nav, time_budget)            # dn_core.search.observation
    belief  = BeliefGrid(wm.coverage.spec, BeliefGridConfig(...))    # updated with every detector frame
    cands, _ = CandidateGenerator(cfg).generate(wm, pos, yaw, rng)
    obs = builder.build(cands, wm, belief, pos, yaw, mission_time)
    k = runtime.select(obs, len(cands))                              # index into cands

`find_search_policy("<run dir>:best")` resolves an export in the run registry (like local-nav policies).
Pure numpy + onnxruntime.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dn_core.search.observation import SearchV2Schema, schema_from_dict


class OnnxScorerRuntime:
    def __init__(self, path: str | Path, schema: SearchV2Schema | None = None):
        import onnxruntime as ort
        self.path = Path(path)
        self.sess = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        stored = schema_from_dict(json.loads(meta["dn_schema"])) if "dn_schema" in meta else None
        self.schema = schema or stored or SearchV2Schema()
        fp = meta.get("dn_schema_fingerprint")
        if fp is not None and fp != self.schema.fingerprint():
            raise ValueError(f"ONNX scorer schema {fp} != expected {self.schema.fingerprint()} ({self.schema})")

    def scores(self, obs: dict) -> np.ndarray:
        feed = {"map": obs["map"][None].astype(np.float32), "tokens": obs["tokens"][None].astype(np.float32),
                "mask": obs["mask"][None].astype(bool), "global": obs["global"][None].astype(np.float32)}
        return self.sess.run(["logits"], feed)[0][0]

    def select(self, obs: dict, n_candidates: int) -> int:
        return int(np.argmax(self.scores(obs)[:n_candidates]))


def find_search_policy(spec: str) -> Path:
    """'<run dir or id>:best|final|bc_final' -> exports/<tag>.onnx inside the run registry."""
    from dn_learning.registry import runs_root
    run, _, tag = spec.partition(":")
    tag = tag or "best"
    p = Path(run)
    if not p.exists():
        cands = sorted((runs_root() / "search_v2").glob(f"*{run}*"))
        if not cands:
            raise FileNotFoundError(f"no search_v2 run matching {run!r}")
        p = cands[-1]
    out = p / "exports" / f"{tag}.onnx"
    if not out.exists():
        raise FileNotFoundError(out)
    return out
