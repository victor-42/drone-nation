"""Evaluate local-nav policies and classical baselines on held-out scenes.

Every evaluation runs a fixed *episode plan* (scene, start, goal, yaw schedule, initial velocity drawn once
from the env's episode pool with a fixed seed), so a policy and the baselines fly exactly the same episodes
and differences can be tested pairwise (dn_core.stats.paired_difference_ci). Each planned episode is
counted exactly once (no bias towards short episodes).

    # held-out test suite: policy + baselines, static and dynamic, written into the run's eval/ dir
    python -m dn_learning.eval_local_nav --policy <run id | ckpt path> --baselines vfh straight_shield \\
        --split test --episodes 256 --device cuda
    # one baseline on the val split
    python -m dn_learning.eval_local_nav --baselines vfh --split val --episodes 64

The env config of the suite is explicit (EvalSuiteConfig, overridable) and NOT taken from the checkpoint,
so all policies are compared on identical conditions. Learned policies act deterministically (mean action)
through the same env step as in training.
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from dn_core.config import apply_overrides, from_dict, load_config, to_dict
from dn_core.interfaces import RangeMap
from dn_core.planning.local_baselines import VFHConfig, straight_with_shield, vfh_plus
from dn_core.schemas import local_nav_schema_from_dict
from dn_core.stats import bootstrap_ci, paired_difference_ci
from dn_learning.infra import SchemaMismatch, load_checkpoint
from dn_learning.models import LocalNavActorCritic
from dn_sim.scenes.indoor import SceneConfig
from dn_sim.tasks.local_nav import LocalNavConfig, LocalNavEnv
from dn_sim.vehicle.airframe import VehicleConfig, aos7_gains, pegasus_aos7

EPISODE_KEYS = ("success", "collision", "timeout", "return", "length_s", "min_clearance", "path_m", "avg_speed",
                "ctg0")


# ----------------------------------------------------------------------------- actors
class PolicyActor:
    """Deterministic recurrent policy (mean action), hidden state reset at episode ends."""

    def __init__(self, policy: LocalNavActorCritic, name: str = "policy"):
        self.policy, self.name = policy.eval(), name
        self.h = None

    def reset(self, env: LocalNavEnv):
        dev = env.device
        self.policy.to(dev)
        self.h = self.policy.initial_state(env.n, device=dev)

    @torch.no_grad()
    def act(self, env: LocalNavEnv, obs: dict) -> torch.Tensor:
        dist, self.h, _ = self.policy.act_step(obs["policy"], self.h)
        return torch.tanh(dist.mean)

    def done(self, done: torch.Tensor):
        self.h = self.h * (1.0 - done.float())[None, :, None]


class ShieldedActor:
    """Wraps an actor: its velocity command goes through the CBF shield on the same range map (deployed
    safety layer). Records the intervention rate."""

    def __init__(self, inner, name: str | None = None):
        self.inner, self.name = inner, name or f"{inner.name}+shield"
        self.steps = self.interventions = 0

    def reset(self, env: LocalNavEnv):
        self.inner.reset(env)
        self.steps = self.interventions = 0

    def act(self, env: LocalNavEnv, obs: dict) -> torch.Tensor:
        from dn_core.planning.shield import shield_velocity
        a = self.inner.act(env, obs).cpu().numpy()
        dec = env.decode_policy_obs(obs["policy"])
        sch, rmspec = env.schema, env.schema.range_map
        ranges = dec["ranges"].cpu().numpy()
        az, el = np.array(rmspec.az_edges()), np.array(rmspec.el_edges())
        scale = np.array([sch.v_max_xy, sch.v_max_xy, sch.v_max_z])
        out = np.zeros_like(a)
        for i in range(env.n):
            rm = RangeMap(0.0, ranges[i], ranges[i] < rmspec.max_range - 1e-4, az, el, rmspec.max_range)
            res = shield_velocity(a[i] * scale, rm)
            out[i] = res.velocity / scale
            self.interventions += int(res.intervened)
        self.steps += env.n
        return torch.tensor(out, dtype=torch.float32, device=env.device).clamp(-1, 1)

    def done(self, done: torch.Tensor):
        self.inner.done(done)


class BaselineActor:
    """VFH+ / straight-line, both behind the CBF shield, on the same decoded actor observation.
    `vfh` overrides the VFH+ parameters (tuning sweeps: several VFH actors on the same plan)."""

    def __init__(self, kind: str, vfh: VFHConfig | None = None, name: str | None = None):
        assert kind in ("vfh", "straight_shield")
        self.kind, self.vfh = kind, vfh
        self.name = name or kind

    def reset(self, env: LocalNavEnv):
        pass

    def act(self, env: LocalNavEnv, obs: dict) -> torch.Tensor:
        return baseline_action(env, obs["policy"], self.kind, self.vfh).to(env.device)

    def done(self, done: torch.Tensor):
        pass


def vfh_variant(spec: str) -> BaselineActor:
    """'0.7' or '0.7:0' (clearance[:widen]) -> VFH+ actor named vfh_c0.7_w1."""
    c, _, w = spec.partition(":")
    cfg = VFHConfig(clearance=float(c), widen=int(w) if w else VFHConfig().widen)
    return BaselineActor("vfh", cfg, name=f"vfh_c{cfg.clearance:g}_w{cfg.widen}")


def baseline_action(env: LocalNavEnv, obs: torch.Tensor, kind: str, vfh: VFHConfig | None = None) -> torch.Tensor:
    dec = env.decode_policy_obs(obs)
    sch, rmspec = env.schema, env.schema.range_map
    ranges = dec["ranges"].cpu().numpy()
    p = {k: v.cpu().numpy() for k, v in dec["proprio"].items()}
    az = np.array(rmspec.az_edges())
    el = np.array(rmspec.el_edges())
    out = np.zeros((env.n, 3), dtype=np.float32)
    for i in range(env.n):
        rm = RangeMap(0.0, ranges[i], ranges[i] < rmspec.max_range - 1e-4, az, el, rmspec.max_range)
        goal = np.array([p["subgoal_heading_x"][i] * sch.subgoal_clip, p["subgoal_heading_y"][i] * sch.subgoal_clip,
                         p["subgoal_dz"][i]])
        v = straight_with_shield(rm, goal) if kind == "straight_shield" else vfh_plus(rm, goal, vfh)
        out[i] = v / np.array([sch.v_max_xy, sch.v_max_xy, sch.v_max_z])
    return torch.tensor(out).clamp(-1, 1)


# ----------------------------------------------------------------------------- plan runner
def run_plan(env: LocalNavEnv, plan: dict, actor, max_steps: int | None = None) -> dict[str, np.ndarray]:
    """Fly every planned episode exactly once. Returns per-episode arrays ordered by episode id."""
    n_ep = plan["n"]
    obs = env.set_episode_plan(plan)
    actor.reset(env)
    got = {k: np.full(n_ep, np.nan) for k in EPISODE_KEYS}
    seen = np.zeros(n_ep, dtype=bool)
    max_steps = max_steps or (math.ceil(n_ep / env.n) + 1) * env.max_steps + 10
    for _ in range(max_steps):
        obs, _, done, extras = env.step(actor.act(env, obs))
        actor.done(done)
        if "episode" in extras:
            ep = extras["episode"]
            ids = ep["episode_id"].cpu().numpy()
            keep = ids >= 0
            for k in EPISODE_KEYS:
                got[k][ids[keep]] = ep[k].float().cpu().numpy()[keep]
            seen[ids[keep]] = True
            if seen.all():
                break
    env.set_episode_plan(None)
    if not seen.all():
        raise RuntimeError(f"only {seen.sum()}/{n_ep} planned episodes finished")
    return got


def summarize(eps: dict[str, np.ndarray]) -> dict:
    """Means with 95% bootstrap CIs; speed and time are also reported over successful episodes."""
    out = {k: bootstrap_ci(eps[k]) for k in EPISODE_KEYS}
    ok = eps["success"] > 0.5
    out["avg_speed_success"] = bootstrap_ci(eps["avg_speed"][ok])
    out["time_success_s"] = bootstrap_ci(eps["length_s"][ok])
    # progress speed: initial cost-to-go (path length to the goal) / flight time, successful episodes
    out["progress_speed_success"] = bootstrap_ci((eps["ctg0"] / np.maximum(eps["length_s"], 1e-6))[ok])
    out["episodes"] = int(len(eps["success"]))
    return out


def paired(a: dict, b: dict, mask: np.ndarray | None = None) -> dict:
    """a - b over the same planned episodes (optionally only the episodes in `mask`)."""
    m = slice(None) if mask is None else mask
    return {k: paired_difference_ci(a[k][m], b[k][m]) for k in ("success", "collision", "timeout")}


NARROW_WIDTH = 1.0        # m: a route whose widest option is narrower than this needs a door or furniture gap


def episode_tags(env: LocalNavEnv, plan: dict, step: float = 0.05) -> dict[str, np.ndarray]:
    """Per planned episode (evaluation metadata only, never seen by a policy):
    door     - start and goal lie in different rooms, the route must pass a door (0.8-1.0 m wide);
    width_m  - widest passage width of the best route = 2 x (max over paths of the min clearance along the
               path), from connectivity of {clearance >= t} for t on a `step` grid (lower bound, grid-quantised);
    narrow   - width_m < NARROW_WIDTH (the route needs a 0.8-1.0 m door or a 0.7-0.9 m furniture gap)."""
    from scipy.ndimage import label
    n = plan["n"]
    door = np.zeros(n, dtype=bool)
    width = np.zeros(n)
    clear = env.clear2d.cpu().numpy()
    r = env.cfg.envelope.robot_radius
    ts = np.arange(math.floor(r / step) * step, 2.0 + 1e-9, step)
    cell = lambda xy: np.clip(np.floor(np.asarray(xy)[:2] / env.res).astype(int), 0,  # noqa: E731
                              np.array(env.grid_shape) - 1)
    for s in np.unique(plan["scene"]):
        labels = [label(clear[s] >= t)[0] for t in ts]
        sc = env.scenes[int(s)]
        for e in np.flatnonzero(plan["scene"] == s):
            a, b = cell(plan["start"][e]), cell(plan["goal"][e])
            ra, rb = sc.room_at(plan["start"][e][:2]), sc.room_at(plan["goal"][e][:2])
            door[e] = ra >= 0 and rb >= 0 and ra != rb
            best = 0.0
            for t, lab in zip(ts, labels):
                la = lab[a[0], a[1]]
                if la == 0 or la != lab[b[0], b[1]]:
                    break
                best = t
            width[e] = 2 * best
    return {"door": door, "width_m": width, "narrow": width < NARROW_WIDTH}


def subset_report(raw: dict[str, dict], tags: dict[str, np.ndarray]) -> dict:
    """Success / collision with CIs and pairwise differences on the door / narrow / wide episode subsets."""
    subsets = {"door": tags["door"], "narrow": tags["narrow"], "wide": ~tags["narrow"]}
    out = {}
    names = list(raw)
    for sname, m in subsets.items():
        if not m.any():
            continue
        d = {"episodes": int(m.sum()),
             "actors": {a: {k: bootstrap_ci(raw[a][k][m]) for k in ("success", "collision", "timeout")}
                        for a in names},
             "paired": {f"{a} - {b}": paired(raw[a], raw[b], m) for i, a in enumerate(names)
                        for b in names[i + 1:]}}
        out[sname] = d
    return out


# ----------------------------------------------------------------------------- suite
@dataclass
class EvalCondition:
    name: str = "static"
    env_overrides: dict = field(default_factory=dict)


def default_conditions() -> list[EvalCondition]:
    """Validation during training: static / dynamic, with the training mix of yaw schedules."""
    return [EvalCondition("static", {"scene.num_dynamic_actors": [0, 0]}),
            EvalCondition("dynamic", {"scene.num_dynamic_actors": [1, 3]})]


def test_conditions() -> list[EvalCondition]:
    """Held-out suite: static / dynamic, each with the yaw facing the sub-goal (tools/tier2_smoke), facing
    the commanded velocity (camera looks where the drone flies) and with the training mix of yaw schedules
    (50% face goal, 30% fixed, 20% spinning: the camera looks elsewhere, the policy relies on its memory)."""
    face = {"yaw_mode_probs": [1.0, 0.0, 0.0]}
    face_v = {"yaw_mode_probs": [1.0, 0.0, 0.0], "yaw_face_velocity_prob": 1.0}
    return [EvalCondition("static_face", {"scene.num_dynamic_actors": [0, 0], **face}),
            EvalCondition("dynamic_face", {"scene.num_dynamic_actors": [1, 3], **face}),
            EvalCondition("static_facevel", {"scene.num_dynamic_actors": [0, 0], **face_v}),
            EvalCondition("dynamic_facevel", {"scene.num_dynamic_actors": [1, 3], **face_v}),
            EvalCondition("static_mixyaw", {"scene.num_dynamic_actors": [0, 0]}),
            EvalCondition("dynamic_mixyaw", {"scene.num_dynamic_actors": [1, 3]})]


def default_eval_env() -> LocalNavConfig:
    """Target task: the Tier-2 vehicle (Pegasus AOS 7 EVO + PX4 airframe 22002_dn_aos7, ADR 0009, nominal
    parameters, no randomisation) with the PX4-like controller, furnished rooms, hard collisions. (Phase-3
    results were evaluated on the X500: VehicleConfig(airframe=pegasus_x500(), gains=PX4Gains()).)"""
    return LocalNavConfig(num_envs=256, split="test", n_scenes=32, vehicle_model="px4_like", collision_mode="hard",
                          scene=SceneConfig(num_dynamic_actors=(0, 2)),
                          vehicle=VehicleConfig(airframe=pegasus_aos7(), gains=aos7_gains()))


@dataclass
class EvalSuiteConfig:
    env: LocalNavConfig = field(default_factory=default_eval_env)
    episodes: int = 256
    plan_seed: int = 0
    conditions: list[EvalCondition] = field(default_factory=test_conditions)


def translate_overrides(base: LocalNavConfig, overrides: dict) -> dict:
    """Condition overrides are written for the v1 scene config (`scene.*`); on flat_v2 scenes (sim-v2) the same
    knobs live under `flat.*` (people: num_dynamic_actors)."""
    if base.scene_generator != "flat_v2":
        return dict(overrides)
    return {("flat." + k[len("scene."):] if k == "scene.num_dynamic_actors" else k): v for k, v in overrides.items()}


def condition_env_config(base: LocalNavConfig, cond: EvalCondition) -> LocalNavConfig:
    d = to_dict(base)
    ovs = [f"{k}={json.dumps(v)}" for k, v in translate_overrides(base, cond.env_overrides).items()]
    return from_dict(LocalNavConfig, apply_overrides(d, ovs))


def check_actor_schema(actor, env: LocalNavEnv):
    """A learned policy must have been trained on the env's observation schema (e.g. v2 checkpoints are refused
    on the sim-v2 env, schema v3)."""
    inner = getattr(actor, "inner", actor)
    pol = getattr(inner, "policy", None)
    sch = getattr(pol, "schema", None)
    if sch is not None and sch.fingerprint() != env.schema.fingerprint():
        raise SchemaMismatch(f"{actor.name}: policy schema v{sch.version} ({sch.fingerprint()}) != env schema "
                             f"v{env.schema.version} ({env.schema.fingerprint()})")


def evaluate_suite(suite: EvalSuiteConfig, actors: list, log=print) -> dict:
    """Run every actor on every condition (same plans), with summaries and paired differences
    (each actor vs every other)."""
    report = {"created": _dt.datetime.now().isoformat(timespec="seconds"), "suite": to_dict(suite),
              "conditions": {}}
    for cond in suite.conditions:
        env = LocalNavEnv(condition_env_config(suite.env, cond))
        for actor in actors:
            check_actor_schema(actor, env)
        plan = env.make_episode_plan(suite.episodes, suite.plan_seed)
        per_actor, raw = {}, {}
        for actor in actors:
            t0 = _dt.datetime.now()
            eps = run_plan(env, plan, actor)
            raw[actor.name] = eps
            per_actor[actor.name] = summarize(eps)
            per_actor[actor.name]["wall_s"] = (_dt.datetime.now() - t0).total_seconds()
            if isinstance(actor, ShieldedActor):
                per_actor[actor.name]["shield_intervention_rate"] = actor.interventions / max(1, actor.steps)
            s = per_actor[actor.name]
            log(f"[eval] {cond.name:8s} {actor.name:20s} success {s['success'][0]:.3f} "
                f"[{s['success'][1]:.3f}, {s['success'][2]:.3f}] collision {s['collision'][0]:.3f} "
                f"speed(succ) {s['avg_speed_success'][0]}")
        pairs = {}
        names = [a.name for a in actors]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pairs[f"{a} - {b}"] = paired(raw[a], raw[b])
        tags = episode_tags(env, plan)
        subsets = subset_report(raw, tags)
        for sname, d in subsets.items():
            log(f"[eval] {cond.name:8s} subset {sname:6s} n={d['episodes']:4d} " + "  ".join(
                f"{a} {v['success'][0]:.3f}" for a, v in d["actors"].items()))
        report["conditions"][cond.name] = {"summary": per_actor, "paired": pairs, "subsets": subsets,
                                           "tags": {k: v.tolist() for k, v in tags.items()},
                                           "episodes_raw": {k: {m: v.tolist() for m, v in e.items()}
                                                            for k, e in raw.items()}}
        del env
    return report


# ----------------------------------------------------------------------------- loading
def load_policy(path: str | Path, env: LocalNavEnv | None = None) -> LocalNavActorCritic:
    """Rebuild the policy with the hidden size / schema stored in the checkpoint."""
    from dn_sim.tasks.local_nav import PRIVILEGED_DIM
    blob = torch.load(path, map_location="cpu", weights_only=False)
    schema = local_nav_schema_from_dict(blob["schema"])
    if env is not None and schema.fingerprint() != env.schema.fingerprint():
        raise SchemaMismatch("checkpoint schema differs from the env schema")
    hidden = (blob.get("config") or {}).get("hidden", 128)
    policy = LocalNavActorCritic(schema, schema.obs_dim + PRIVILEGED_DIM, hidden=hidden)
    load_checkpoint(path, policy, schema)
    return policy.eval()


def resolve_checkpoint(spec: str) -> tuple[Path, Path | None]:
    """(checkpoint path, run dir or None) from a .pt path or a run id/name[:best|:latest]."""
    p = Path(spec).expanduser()
    if p.suffix == ".pt" and p.exists():
        run = p.parent.parent if p.parent.name == "ckpt" else None
        return p, run
    from dn_learning.registry import list_runs
    name, _, which = spec.partition(":")
    for r in list_runs("local_nav"):
        if name in (r.id, r.name) or name == "latest":
            ck = r.latest_checkpoint() if which == "latest" else r.best_checkpoint()
            if ck:
                return ck, r.dir
    raise FileNotFoundError(spec)


# ----------------------------------------------------------------------------- legacy helpers
def evaluate_policy(env: LocalNavEnv, policy: LocalNavActorCritic, episodes: int, seed: int = 0) -> dict:
    return summarize(run_plan(env, env.make_episode_plan(episodes, seed), PolicyActor(policy)))


def evaluate_baseline(env: LocalNavEnv, kind: str, episodes: int, seed: int = 0) -> dict:
    return summarize(run_plan(env, env.make_episode_plan(episodes, seed), BaselineActor(kind)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", default=[], help="run id/name[:best|:latest] or ckpt path")
    ap.add_argument("--baselines", nargs="*", default=[], choices=["vfh", "straight_shield"])
    ap.add_argument("--vfh_variants", nargs="*", default=[],
                    help="extra VFH+ actors 'clearance[:widen]' on the same plan, e.g. 1.5:1 0.7:1 0.6:0")
    ap.add_argument("--shielded", action="store_true", help="also evaluate every policy behind the CBF shield")
    ap.add_argument("--split", default="test")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--conditions", nargs="*", default=None, help="subset of condition names")
    ap.add_argument("--config", default=None, help="EvalSuiteConfig yaml")
    ap.add_argument("--out", default=None, help="report path (default: <run>/eval/<split>_<time>.json)")
    ap.add_argument("--tag", default="")
    ap.add_argument("overrides", nargs="*", help="EvalSuiteConfig overrides, e.g. env.n_scenes=64")
    args = ap.parse_args(argv)
    suite = load_config(EvalSuiteConfig, args.config, args.overrides)
    suite.env.split = args.split
    if args.episodes:
        suite.episodes = args.episodes
    if args.device:
        suite.env.device = args.device
    if args.conditions:
        suite.conditions = [c for c in suite.conditions if c.name in args.conditions]
    actors, run_dirs, ckpts = [], [], []
    for spec in args.policy:
        ck, run = resolve_checkpoint(spec)
        pol = load_policy(ck)
        label = f"{run.name if run else ck.stem}:{ck.stem}"
        actors.append(PolicyActor(pol, label))
        if args.shielded:
            actors.append(ShieldedActor(PolicyActor(pol, label)))
        run_dirs.append(run)
        ckpts.append(str(ck))
    actors += [BaselineActor(b) for b in args.baselines]
    actors += [vfh_variant(v) for v in args.vfh_variants]
    if not actors:
        ap.error("nothing to evaluate")
    rep = evaluate_suite(copy.deepcopy(suite), actors, log=lambda m: print(m, flush=True))
    rep["checkpoints"] = ckpts
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.out:
        out = Path(args.out)
    elif run_dirs and run_dirs[0] is not None:
        out = run_dirs[0] / "eval" / f"{args.split}_{stamp}{('_' + args.tag) if args.tag else ''}.json"
    else:
        from dn_learning.registry import runs_root
        out = runs_root() / "local_nav_eval" / f"{args.split}_{stamp}{('_' + args.tag) if args.tag else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=float))
    print(f"[eval] report: {out}", flush=True)
    return rep


if __name__ == "__main__":
    main()
