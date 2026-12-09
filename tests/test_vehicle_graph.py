"""CUDA-graph replay of the PX4-like vehicle == eager stepping (skipped without a GPU)."""
import pytest
import torch

from dn_sim.vehicle.airframe import VehicleConfig, pegasus_x500
from dn_sim.vehicle.px4_like import PX4LikeQuad


def test_cuda_graph_matches_eager():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    cfg = VehicleConfig(airframe=pegasus_x500())
    cfg.randomization.enabled = True
    n = 64
    a = PX4LikeQuad(cfg, n, device="cuda", seed=3)
    b = PX4LikeQuad(cfg, n, device="cuda", seed=3)
    assert b.enable_cuda_graph()
    g = torch.Generator(device="cpu").manual_seed(0)
    ids = torch.arange(0, n, 7, device="cuda")
    for k in range(40):
        v = (torch.rand(n, 3, generator=g) * 2 - 1).cuda()
        yaw = (torch.rand(n, generator=g) * 6 - 3).cuda()
        yaw[::3] = float("nan")
        rate = (torch.rand(n, generator=g) - 0.5).cuda()
        a.step(v, yaw, rate, 0.05)
        b.step(v, yaw, rate, 0.05)
        if k in (10, 25):            # resets in between (in-place writes into the graph's state buffers)
            pos = torch.rand(len(ids), 3, device="cuda") + 1
            a.reset(ids, pos=pos)
            b.reset(ids, pos=pos)
    for name in ("pos", "vel", "quat", "omega", "motor_f"):
        assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-4), name
