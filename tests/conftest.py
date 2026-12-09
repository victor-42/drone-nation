"""Shared fixtures: small, fast scenes so the whole suite runs on a CPU in a few minutes."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dn_core.planning.envelope import FlightEnvelope  # noqa: E402
from dn_sim.scenes.indoor import IndoorSceneGenerator, SceneConfig  # noqa: E402


def small_scene_config(**kw) -> SceneConfig:
    base = dict(size_x=(8.0, 9.0), size_y=(7.0, 8.0), max_rooms=3, furniture_per_room=(1, 3), num_objects=(2, 3))
    base.update(kw)
    return SceneConfig(**base)


@pytest.fixture(scope="session")
def envelope() -> FlightEnvelope:
    return FlightEnvelope()


@pytest.fixture(scope="session")
def small_scene():
    return IndoorSceneGenerator(small_scene_config()).generate(3)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
