# ADR 0004 – Default airframe: Holybro X500 v2 (provisional)

**Decision.** `AirframeParams` defaults to the X500 v2 as modelled in PX4's Gazebo `x500`
(2.0 kg, inertia 0.0217/0.0217/0.040 kg·m², motor constant 8.55e-6, max 1000 rad/s → T/W ≈ 1.74).
PX4 v1.14 default multicopter gains are used in the PX4-like controller.

**Why.** It matches Pegasus' default vehicle, so Tier 1 and Tier 2 model the *same* vehicle
(v0 never did: 1 kg hand-tuned body vs 1.22 kg ProjectAirSim model).

**Open (PLAN §8, decision 1).** The X500 is large for indoor flight: radius incl. props ≈ 0.38 m, so
doors must be ≥ ~1.3 m wide for planning with a 10 cm margin (`SceneConfig.door_width` = 1.3–1.7 m).
A 250–500 g indoor frame would allow normal doors and is likely the better hardware target; switching
means a new `AirframeParams` + re-running the physics sanity suite and the sysID gate.
Drag coefficients are placeholders until fitted from SITL step responses.
