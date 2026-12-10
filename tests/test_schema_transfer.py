"""Warm start across a schema version bump (v2 policy -> v3 sim-v2 env), strict otherwise."""
from __future__ import annotations

import pytest
import torch

from dn_core.schemas import LocalNavSchema, RangeMapSpec
from dn_learning.infra import SchemaMismatch, load_checkpoint, load_weights_across_versions, save_checkpoint
from dn_learning.models import LocalNavActorCritic


def test_weights_transfer_only_across_version(tmp_path):
    v2, v3 = LocalNavSchema(version=2), LocalNavSchema(version=3)
    src = LocalNavActorCritic(v2, v2.obs_dim + 23, hidden=32)
    p = tmp_path / "v2.pt"
    save_checkpoint(p, src, v2)
    dst = LocalNavActorCritic(v3, v3.obs_dim + 23, hidden=32)
    with pytest.raises(SchemaMismatch):
        load_checkpoint(p, dst, v3)                       # strict path still refuses
    load_weights_across_versions(p, dst, v3)
    for a, b in zip(src.state_dict().values(), dst.state_dict().values()):
        assert torch.equal(a, b)
    other = LocalNavSchema(version=3, range_map=RangeMapSpec(n_az=18))
    with pytest.raises(SchemaMismatch):
        load_weights_across_versions(p, LocalNavActorCritic(other, other.obs_dim + 23, hidden=32), other)
