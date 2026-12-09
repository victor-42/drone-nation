"""Config handling: YAML files -> nested dataclasses, with dotted CLI overrides.

Ground rule (lesson #10, §8): one config object per run, saved next to the
checkpoints, and a resume restores *everything* from it. Plain YAML +
dataclasses, no Hydra dependency (can be added later without changing callers).

Usage:
    cfg = load_config(SearchEnvConfig, "configs/tasks/search_abstract.yaml",
                      overrides=["scene.num_objects=4", "sensor.max_range=6"])
    save_config(cfg, run_dir / "config.yaml")
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(*parts: str) -> Path:
    """Resolve a path relative to the repo root (no machine-specific paths, lesson #10)."""
    return REPO_ROOT.joinpath(*parts)


def env_path(var: str, default: str | None = None) -> Path:
    """Resolve an external asset location from an environment variable (e.g. DN_ISAAC_ASSETS)."""
    value = os.environ.get(var, default)
    if value is None:
        raise KeyError(f"environment variable {var} is not set (see docs/SETUP.md)")
    return Path(value).expanduser()


def _is_dataclass_type(tp) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


class ConfigTypeError(TypeError):
    pass


def _coerce(tp, value):
    """Convert a YAML value to the annotated field type (nested dataclasses, tuples, Optional) and
    validate scalars. YAML 1.1 parses '1e-3' as a string, so numeric strings are converted."""
    if value is None:
        return None
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce(non_none[0], value)
        return value
    if _is_dataclass_type(tp):
        if isinstance(value, tp):
            return value
        return from_dict(tp, value)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(args[0], v) for v in value)
        if len(value) != len(args):
            raise ConfigTypeError(f"expected {len(args)} values for {tp}, got {value!r}")
        return tuple(_coerce(a, v) for a, v in zip(args, value))
    if origin is list:
        return [_coerce(args[0], v) for v in value] if args else list(value)
    if origin is dict:
        return dict(value)
    if tp is float:
        if isinstance(value, bool):
            raise ConfigTypeError(f"expected float, got bool {value!r}")
        try:
            return float(value)
        except (TypeError, ValueError) as err:
            raise ConfigTypeError(f"expected float, got {value!r}") from err
    if tp is int:
        if isinstance(value, bool):
            raise ConfigTypeError(f"expected int, got bool {value!r}")
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError as err:
                raise ConfigTypeError(f"expected int, got {value!r}") from err
        if isinstance(value, float):
            if not value.is_integer():
                raise ConfigTypeError(f"expected int, got non-integer {value!r}")
            return int(value)
        return value
    if tp is bool and not isinstance(value, bool):
        raise ConfigTypeError(f"expected bool, got {value!r}")
    if tp is str and not isinstance(value, str):
        return str(value)
    return value


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    if data is None:
        return cls()
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {k: _coerce(hints[k], v) for k, v in data.items()}
    return cls(**kwargs)


def to_dict(cfg) -> dict[str, Any]:
    def convert(v):
        if dataclasses.is_dataclass(v):
            return {f.name: convert(getattr(v, f.name)) for f in dataclasses.fields(v)}
        if isinstance(v, (list, tuple)):
            return [convert(x) for x in v]
        if isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        return v
    return convert(cfg)


def _set_dotted(d: dict, dotted: str, value):
    """a.b.c=value; integer segments index into lists (stages.0.iterations=3)."""
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        if isinstance(cur, list):
            cur = cur[int(k)]
        else:
            cur = cur.setdefault(k, {})
    last = keys[-1]
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def apply_overrides(data: dict, overrides: list[str] | None) -> dict:
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must look like a.b.c=value, got {ov!r}")
        key, raw = ov.split("=", 1)
        _set_dotted(data, key.strip(), yaml.safe_load(raw))
    return data


def _deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path: str | Path) -> dict:
    """Load YAML with a tiny `_include:` mechanism (paths relative to the file)."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    includes = data.pop("_include", [])
    if isinstance(includes, str):
        includes = [includes]
    merged: dict = {}
    for inc in includes:
        sub_key = None
        if ":" in inc:
            sub_key, inc = inc.split(":", 1)
        sub = load_yaml(path.parent / inc)
        merged = _deep_merge(merged, {sub_key: sub} if sub_key else sub)
    return _deep_merge(merged, data)


def load_config(cls: type[T], path: str | Path | None = None, overrides: list[str] | None = None) -> T:
    data = to_dict(cls()) if path is None else _deep_merge(to_dict(cls()), load_yaml(path))
    data = apply_overrides(data, overrides)
    return from_dict(cls, data)


def save_config(cfg, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False))


def config_hash(cfg) -> str:
    blob = json.dumps(to_dict(cfg), sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12]
