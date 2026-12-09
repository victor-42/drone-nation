"""Tier-2 evaluation aggregation (no Isaac needed)."""
from tools.tier2_eval_local_nav import aggregate


def _rep(seed, legs, n_planned=3):
    return {"seed": seed, "legs_planned": [{}] * n_planned, "abort": "collision" if any(c for _, c in legs) else None,
            "legs": [{"success": s, "collision": c, "timeout": not s and not c, "time_s": 2.0, "avg_speed": 1.5,
                      "min_clearance": 0.3, "max_speed_xy": 1.9} for s, c in legs]}


def test_aggregate_counts_unflown_legs_and_pairs_first_leg():
    pol = [_rep(1, [(True, False)] * 3), _rep(2, [(True, False), (False, True)])]
    vfh = [_rep(1, [(False, True)]), _rep(2, [(True, False)] * 3)]
    agg = aggregate({"policy": pol, "vfh": vfh}, 3)
    p, v = agg["policy"], agg["vfh"]
    assert p["legs_flown"] == 5 and p["legs_not_flown_after_collision"] == 1
    assert abs(p["success"][0] - 0.8) < 1e-9 and abs(p["success_all_planned"][0] - 4 / 6) < 1e-9
    assert v["legs_flown"] == 4 and v["legs_not_flown_after_collision"] == 2
    assert abs(p["scene_collision_free"][0] - 0.5) < 1e-9
    pr = agg["paired"]["policy - vfh"]
    assert pr["scenes"] == 2 and abs(pr["first_leg_success"][0] - 0.5) < 1e-9
