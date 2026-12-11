# ADR 0014: Avoidance on sim v2 - baselines, refused checkpoints, training status

*Status: baselines measured; a first v2 policy (fine-tune) is trained and evaluated but does not yet beat
VFH+ with a resolved CI (see below), 2026-12-11. Report: `docs/results/sim_v2/eval/baselines_v2_test.json`,
`~/dn_runs/sim_v2/eval/policy_v2_test_20261211-012904.json`.*

## Setup
- Suite `configs/eval/local_nav_v2.yaml`: 32 test-split flats (flat_v2, held-out furniture kinds), voxel world,
  ToF realism + VIO drift (ADR 0013), nominal AOS 7 EVO + PX4-like controller (ADR 0009), hard collisions,
  1.5-5 m sub-goals, 20 s, 256 planned episodes per condition flown by every controller (paired), 95 %
  bootstrap CIs. Conditions run: `static_face` and `dynamic_face` (1-3 walking people), yaw faces the sub-goal
  (the Phase-3 gate conditions). The face-velocity and mixed-yaw conditions were not run (CPU-starved PC,
  ~10 min per controller and condition).
- Episode tags (evaluation only): `door` = start and goal in different rooms, `narrow` = widest route < 1 m.

## Checkpoints refused (schema)
`eval_local_nav` now checks each learned actor's schema against the env (`check_actor_schema`):
- phase-3 main best (`20261209-190747_p3_main_r2_307a0306af2b`, X500 + camera): refused, fingerprint
  da2ccf16ffed vs env v3 957a3aeb948c;
- AOS 7 smoke policy (`20261210-114933_hwv_aos7_smoke_dc08beeb8860`): refused, same reason.
No AOS 7 v3 policy exists yet, so only the classical baselines were evaluated.

## Results (test flats, 256 episodes per condition)

| condition | VFH+ (+shield) | straight + shield | VFH - straight (paired) |
|---|---|---|---|
| static, success | 0.855 [0.809, 0.895] | 0.727 [0.672, 0.781] | +0.129 [0.082, 0.180] |
| static, collision | 0.102 [0.066, 0.141] | 0.160 [0.117, 0.207] | -0.059 [-0.105, -0.012] |
| dynamic, success | 0.758 [0.699, 0.809] | 0.633 [0.574, 0.691] | +0.125 [0.078, 0.176] |
| dynamic, collision | 0.184 [0.137, 0.234] | 0.262 [0.211, 0.316] | -0.078 [-0.129, -0.027] |

- Speed of successful episodes ~1.02-1.03 m/s for both (time-outs 4-11 %).
- Door routes (109/256): VFH+ 0.688 [0.596, 0.771] static, 0.642 [0.550, 0.734] dynamic; straight+shield
  0.431 / 0.376. Wide routes (53/256): VFH+ 0.981 static. As on hw-sensors (ADR 0010), doors dominate the
  failures - now with door leaves, lintels and 3D clutter.
- Not comparable one-to-one with the hw-sensors numbers (different scenes, vehicle and sensing); VFH+ static
  0.855 here vs 0.836 there (X500 model, 2.5D scenes).

## Gate (PLAN §5 phase 3) on v2: NOT evaluated for a policy
Targets: >= 95 % static, >= 90 % with people at 1.5-2 m/s, beats VFH with a paired CI. Best controller on
v2 today is VFH+: 0.855 static / 0.758 dynamic at 1.0 m/s - below all three targets, as expected for a
classical baseline. A learned policy has not been trained on v2:
- The from-scratch run `20261210-141147_v2_main_f0d6c2a89d88` (`configs/train/local_nav_v2.yaml`, 6-stage
  curriculum: empty flats soft/hard -> half / full clutter -> PX4-like -> people) was started at 14:11 and
  **paused by Victor's manager agent (SIGSTOP) before its first iteration** as a duplicate of the
  phase3-aos7 run; per `~/dn_work/PAUSED_BY_MANAGER.txt` it must not be killed or restarted, a resume job
  decides later.
- Instead, the manager asked to fine-tune from the phase3-aos7 policy once that run is finished. Prepared:
  `configs/train/local_nav_v2_ft.yaml` (init from `20261210-134340_p3a_main_a4139e3b4fa1:best`,
  `init_from_schema_transfer: true` = weights-only warm start across the v2 -> v3 version bump with an
  identical obs/action layout, unit-tested; stages full clutter -> PX4-like -> people, 750 iterations).
  Then `bash tools/pc/simv2_eval.sh policy <ft run>:best --conditions static_face dynamic_face`.

## Decisions
- Avoidance policies on v2 are judged on the same suite and episode plans; door routes are reported.
- A schema-version warm start is allowed for fine-tuning only (layout must match exactly); deployable
  checks (ONNX runtime, eval) stay strict.

## Training-sim crash physics re-verified (2026-12-10)
Before fine-tuning, re-checked that the hard-collision training env (not the Pegasus/Isaac-GUI demo
renderer, which is a separate code path fixed in `f192d92`/`eb57c6f`) still ends an episode on contact
instead of letting the drone slide/bounce through: `dn_sim/tasks/local_nav.py::step` sets
`terminated = coll | reached` in `collision_mode="hard"` and applies `r.collision` once, no push-back.
Confirmed by the existing suite, unchanged: `test_env_hover_is_safe_and_wall_ram_collides`,
`test_voxel_collision_allows_flying_under_a_table`, `test_diverged_vehicle_is_a_crash_and_state_stays_finite`
(80 tests, all green). No code change was needed here - the earlier "stop bouncing" fix was about the
Pegasus demo's PhysX contact handling, a different path from the RL env's height/voxel collision rule.

## Avoidance v2 fine-tune: first result - gate NOT passed (2026-12-11)
Ran the prepared fine-tune (`configs/train/local_nav_v2_ft.yaml`, init from
`20261210-134340_p3a_main_a4139e3b4fa1:best`, 750 iterations: clutter-reduced -> PX4-like -> people).
Run `20261210-232920_v2_ft_crashfix_6911e01243e1` on the GPU workstation, finished (`best.pt` it 625,
val/success 0.719; `final.onnx`/`best.onnx` exported). The job hit the GPU three times during training
(`RuntimeError: CUDA error: unspecified launch failure`, `NVRM: Xid 32` in the kernel log each time -
a GPU-channel fault, not a crash-physics / code bug) and was resumed from its last checkpoint each time
via `--resume`; final iteration 750/750 completed cleanly. The host had a live Isaac-Sim demo session
(`px4_bridge_node`/`sim_depth_node`) running on the same GPU for at least the first fault - worth avoiding
that combination, or expecting occasional Xid 32 faults and resuming, on future long runs here.

Gate eval (`tools/pc/simv2_eval.sh policy <run>:best --conditions static_face dynamic_face --episodes 256`,
same suite/plans as the baselines above, paired):

| condition | policy | policy + shield | VFH+ | policy - VFH+ (paired) | policy+shield - VFH+ (paired) |
|---|---|---|---|---|---|
| static, success | 0.805 [0.758, 0.852] | 0.820 [0.770, 0.863] | 0.871 [0.828, 0.910] | -0.066 [-0.117, -0.016] | -0.051 [-0.094, -0.012] |
| dynamic, success | 0.727 [0.672, 0.777] | 0.742 [0.688, 0.793] | 0.762 [0.707, 0.812] | -0.035 [-0.086, +0.016] | -0.020 [-0.070, +0.031] |

- Speed (successful episodes): policy 1.44 m/s static / 1.43 dynamic, policy+shield 1.18 / 1.15, VFH+ 1.03 /
  1.02 - the policy still flies markedly faster than VFH+, it just doesn't reach the same success rate yet.
- Door routes (109/256, static): policy 0.606, +shield 0.661, VFH+ 0.716 - doors remain the hardest routes
  and the biggest gap to VFH+.
- Report: `~/dn_runs/sim_v2/eval/policy_v2_test_20261211-012904.json`.

**Gate (beats VFH+ with a resolved paired CI): NOT passed.** VFH+ is *ahead* of the policy on static with a
resolved margin (CI entirely negative, i.e. in VFH's favour); dynamic is a statistical tie (CI straddles 0)
in both the shielded and unshielded case. As anticipated when this fine-tune was prepared ("the env is now
much harder with the new crash physics - this is going to take some work"), 750 iterations of fine-tuning
from a 2.5D/old-physics checkpoint onto the fully-3D voxel world + real wall/prop destruction was not
enough to beat the classical baseline; it is a usable checkpoint (not worse than the from-scratch v2 run,
which has no policy yet at all) but not a finish line. Next step: either a longer fine-tune (the curriculum
budget here, 750 it, is much shorter than phase3-aos7's 1220 it main run) or resuming the paused
from-scratch `v2_main` run once the manager agent's hold is lifted.
