# Handover: STRIKE behaviour-family backups for the obstacle-only online filter (2026-12-11)

For whoever continues this work. Read first: `docker_batch/README_cyl_online.md` (the whole track; §6b is this step),
then `docker_batch/RUNBOOK_cyl_online.md` (what to run on the Pi and in which order), then
`results/cyl_online/family/README.md`.

## Where things stand

- **Hardware 2026-11-21** (Tarot 650, Pi 4B, PX4 v1.17, outdoors): four flights with the filter as it was (learned
  w128 backup alone, λ {1, 0}, 40 ms) all reached the goal. With the straight nominal near two cylinders the vehicle
  held its hover for long stretches (log_39: 33 % of steps).
- **This step:** STRIKE's behaviour family as the backup, behind one switch, `backup_family` (`flown` default = the
  11/21 filter, unchanged; `strike` = the family). User's requirements (2026-12-11): straight nominal only ("a nominal
  that does not consider safety at all, combined with our filter"); STRIKE-faithful first; decision budget 12 ms on the
  Pi; disturbance studies left out (an option); repeat the 11/21 flights before trying the family.
- **Status:** implemented, checked, simulated, benchmarked in the sandbox. **Not yet run on the Pi or flown.**

## Branches

| repo | branch | base |
|---|---|---|
| `kimjw624/ps2-rl` | `feat/strike-online-family` | `feat/strike-online` f750c72 |
| `saluv1/dual_stage_rl` | `feat/cyl-online-family` | `feat/cyl-online-bridge` 0513b8a |

## What the family is (`ps2rl/online/escape.py`)

- Margin h = clearance − s·0.2 − s²/(2·2) (s: approach speed): STRIKE's h_c with the chasers at rest.
- Reflex: weight 0 above h = 2.0 m, 1 below 0.5 m; a velocity loop away from the most critical cylinder at 1.0 m/s
  (tilt ≤ 25°), deflected by cylinders near the hover point, climbing to ≥ 1 m above the floor.
- Variants: learned w128 + reflex, hover LQR + reflex (STRIKE's defaults). Options: `escape_variants` (speed, angle),
  `learned_alone`. Every blend × every variant is a candidate; the committed plan keeps its variant.
- A rollout (1 s) certifies when it ends in the base set with the reflex off, or where it can brake clear (the braking
  segment and the hover room at the stop point clear; h ≥ 0.2 m for a new plan, ≥ 0 for the committed one). As in
  STRIKE, the braking end is **not an invariant set**: the certificate covers 1 s plus a braking check, not forever.
- No training: it reuses the exported w128 backup and the hover LQR.

## Settings chosen and why

| setting | value | why |
|---|---|---|
| `backup_family` | `strike` for the family flights | 100 % success in simulation on all courses (flown: 15 % on the 11/21 two-cylinder course, 56 % random) |
| `blends` | 2 (λ 1, 0) | λ {1, ½, 0} gave nothing and costs more |
| `escape_variants` | none | ±60° variants exceeded 12 ms on the Pi (est. 14.9 / 19.9 ms) and were chosen in ≤ 1.5 % of decisions |
| `escape_speed` | 1.0 m/s | a target speed for the reflex's share, not extra speed: the vehicle's peak stayed at the 1 m/s cruise for 0.5–1.0. 0.5 gave more clearance (0.24 vs 0.16 m) but was 2–5 s slower in simulation and held 20 s in front of the first cylinder in a bridge test |
| `margin` | 0.1 | user's decision (virtual cylinders); 0.27 would keep 0.1 m beyond the Tarot 650's 0.52 m radius (random scenes 74 %) |

## Verification done (agent sandbox, 2 x86 cores, Python 3.12/3.13, numba)

- `scripts/check_cyl_escape.py`: the numba family rollouts and commands vs an independent numpy implementation:
  0 mismatches (thousands of rows: 6 variants, 3 blends, fresh and committed).
- Flown path unchanged: replay of the 11/21 onboard decisions (logs 37, 39) 100 %; `check_cyl_online_fast.py` OK;
  `eval_cyl_final.py --hold 2` reproduces `results/cyl_online/control_period/final_40ms/summary.json` exactly.
- Bridge with a stand-in PX4 over real ROS 2 (`tools/bench_fake.py`, `cyl_online_tarot650.yaml`): flown 339/339
  steps (O3); family 305/305 (O3, 0.5 m/s), two-cylinder course 429/429, goal 16.3 s (1.0 m/s); also on an emulated
  slow core. Found and fixed: the family's command
  kernel compiled at the first control step (1.3 s, offboard lost); the runtime's warm-up now compiles it.
- `cyl_online_tarot650.yaml` reproduces the 11/21 `bridge_params.json` (only the new keys differ).

## Results (details: `results/cyl_online/family/`)

| course (episodes) | flown: success / time | family 1.0 m/s: success / time / min clearance |
|---|---|---|
| O3-Tarot (20) | 100 % / 12.7 s | 100 % / 9.2 s / 0.16 m |
| 11/21 two-cylinder (20) | 15 % / 35.3 s | 100 % / 15.3 s / 0.16 m |
| S1 (20) | 100 % / 13.4 s | 100 % / 8.1 s / 0.19 m |
| random (100) | 56 % / 20.7 s | 100 % / 16.2 s / 0.18 m |

No contact. Estimated Pi decision time (worst ×1.5): flown 6.8 ms, family about 7.5–8 ms; whole step on 11/21 was
10.3–11.8 ms median, 16.3 max, so about +1–2 ms.

**Laptop SITL (Gazebo x500, 2026-12-11), straight nominal:** one cylinder: flown 13.5 s, family 9.45 / 9.29 s (sim
12.7 / 9.2 s); two cylinders: flown never left the start (held 99 %, time-out at 45 s), family 17.8 s round the right
side, below the second cylinder (y −2.2 m), where the simulation went round the left: the first cylinder is on the
straight line to the goal, so either side can happen. Keep y −2.8..+1.6 m clear for that flight. Every control step on
time (decision ≤ 6.4 ms, step ≤ 14 ms).

## How estimates were made (so they can be redone)

- Simulation: `ps2rl.online.sim.run_episodes`, `PlantConfig()` defaults (0–2 step delay, rate lag 0.03–0.08 s,
  noise), no wind, `hold 2`, the courses in `results/cyl_online/family/README.md`, seed 0 (plant seed 11).
- Pi time: replay the 11/21 flight states through `OnlineFilter` (as `scripts/pi_compute_bench/run_grid.py`), split
  each decision into Python time and rollout-kernel time, Pi ≈ 15.7 × Python + 10.0 × kernel (fitted to the 11/21
  onboard decision times), × 1.5 for the observed jitter. The Pi measures directly with `family_bench.sh`.

## Open items

1. Run the runbook's part B on the Pi (decision time, bridge with the stand-in PX4). If it fails, the family is not
   flown as it stands.
2. Hardware: repeat flights (part C), then the family (part D). Compare flights with simulations
   (`scripts/compare_cyl_flight_sim.py`, `scripts/plot_cyl_online_flight.py`).
3. The braking end is not invariant (STRIKE's known gap). Disturbance (push) studies with the family are left out.
4. Earlier items still open: the source of the 0.6–0.8 m/s² push estimate (level calibration / motor alignment);
   a fitted Tarot thrust map (the linear map tops out at 1.37 g); end-to-end latency logging; real obstacles.
5. If more margin is wanted on hardware: `margin:=0.27`, or `escape:='{"escape_speed": 0.5}'` (0.24 m clearance in
   simulation; watch for holds in front of the first cylinder).

## People and conventions

User: Jungwon Kim (SNU Aerospace). The Pi and the vehicle are run by the user's side (the Pi's account is `/home/jay`).
Training, if ever needed, goes on the user's laptop GPU (`docker_batch/run_cyl_online_phase1.sh`). Bridge changes need
`colcon build --packages-select ps2rl_px4_bridge` and a new shell.
