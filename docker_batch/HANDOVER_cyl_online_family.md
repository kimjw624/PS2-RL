# Handover: STRIKE behaviour-family backups for the obstacle-only online filter (updated 2026-12-12)

For whoever continues this work. The step-by-step commands are in `docker_batch/RUNBOOK_cyl_online.md`; the method and
all results in `docker_batch/README_cyl_online.md` §6b; the data in `results/cyl_online/family/`.

## Start here: the day the Raspberry Pi is available

Goal: confirm on the Pi that the final family fits the 40 ms control period before it is flown. About 15 min, no
vehicle, nothing else running on the Pi (no bridge, Agent or PX4 SITL).

1. **Update** (runbook A): `git pull` both branches (PS2-RL `feat/strike-online-family`, dual_stage_rl
   `feat/cyl-online-family`), `colcon build --packages-select ps2rl_px4_bridge` in `~/ros2_px4_ws`, source it.
2. **numba for the node's Python** (runbook A): the controller runs with the Python on the first line of the node's
   launcher (`$(ros2 pkg prefix ps2rl_px4_bridge)/lib/ps2rl_px4_bridge/ps2rl_cyl_online`); it must import numba.
   The family refuses to start without it ("the escape family needs numba; importing it failed in <python>: ...").
3. **B1, correct code** (2 min): `python3 scripts/check_cyl_escape.py --states 100` and
   `python3 scripts/check_cyl_smoothing.py` in `~/PS2-RL`; every line ends in `mismatches 0`.
4. **B2, decision time** (5–10 min): `bash ~/PS2-RL/scripts/pi_compute_bench/family_bench.sh`. The `family final`
   line must say `PASS` (worst case p99 ≤ 20 ms, max ≤ 30 ms). It also fills the numba cache the flight uses.
5. **B3, the whole control step through the real bridge** (1 min): `tools/bench_fake.py` with
   `config/cyl_online_tarot650_family.yaml` on the two-cylinder layout (exact line in runbook B3). Pass: goal reached,
   steps ≥ 99 %, **whole step max < 40 ms**, p95 ≤ 30 ms, PX4 command gap p95 ≤ 50 ms, no failsafe.
6. **Send back** the archive from runbook B4 (`~/pi_compute_<time>.tar.gz`).
7. **Decide**: fly the final family (runbook D) only if B1–B3 pass. If only the ramp-only fallback passes, flying it
   is the user's call (it crawls along the first cylinder). If neither passes, the family is not flown on this Pi.

Expected (sandbox, scaled to the Pi with the 11/21 calibration): final family about 10 ms median, 16 ms p99 per
decision (worst case); the 11/21 filter onboard had median 2.9–4.0 ms, max 7.3 ms, whole step max 16.3 ms.

## Flight-day plan (user, 2026-12-12)

1. Pi compute check (above).
2. Repeat the two 11/21 flights exactly as flown then, with the original filter (`cyl_online_tarot650.yaml`,
   `backup_family` unset): the single-cylinder case (11/21 G1 planner or G2 straight) and the two-cylinder layout
   with the planner nominal + filter (11/21 S). Runbook C.
3. Then, only if the compute check passed, one flight of the final family on the two-cylinder layout with the straight
   nominal (`cyl_online_tarot650_family.yaml`). Runbook D.

## Where things stand

- **Hardware 2026-11-21** (Tarot 650, Pi 4B, PX4 v1.17, outdoors): four flights with the filter as it was (learned
  w128 backup alone, λ {1, 0}, 40 ms) all reached the goal. With the straight nominal near two cylinders the vehicle
  held its hover for long stretches (log_39: 33 % of steps).
- **This work:** STRIKE's behaviour family as the backup, behind one switch, `backup_family` (`flown` default = the
  11/21 filter, unchanged; `strike` = the family). User's requirements: straight nominal only for the family ("a
  nominal that does not consider safety at all, combined with our filter"); STRIKE-faithful; about 0.5 m/s and
  attitude never over 10°; less oscillation; the original version kept for the flight-day repeats.
- **Status:** implemented, checked, simulated, run through the real bridge with a stand-in PX4, and flown in the laptop
  SITL (Gazebo x500, 12/12: two cylinders, 22.06 s). **Not yet run on the Pi or flown on hardware.**

## Branches

| repo | branch | base |
|---|---|---|
| `kimjw624/ps2-rl` | `feat/strike-online-family` | `feat/strike-online` f750c72 |
| `saluv1/dual_stage_rl` | `feat/cyl-online-family` | `feat/cyl-online-bridge` 0513b8a |

## The final family (`ps2rl/online/escape.py`, `ps2rl/online/filter.py`)

- Margin h = clearance − s·0.2 − s²/(2·a_evade) (s: approach speed): STRIKE's h_c with the chasers at rest.
- Reflex: weight σ 0 above h = 2.0 m, 1 below 0.5 m; a velocity loop away from the most critical cylinder, turned by
  the variant's angle, deflected by cylinders near the hover point, climbing to ≥ 1 m above the floor.
- Variants (final): learned w128 + reflex straight away, learned + reflex at +90°, learned + reflex at −90°. Every
  blend (λ 1, 0) × every variant is a candidate; a rollout (1 s) certifies when it ends in the base set with the reflex
  off, or where it can brake clear. As in STRIKE, the braking end is **not an invariant set**.
- Selection (final): STRIKE's `select_by: deviation` — the certified candidate whose first command is closest to the
  nominal's, within the blend ramp's allowance (λ may rise 0.15 per decision, may always fall; if only larger blends
  are certified, the smallest of those); equal choices keep the committed variant. The selection only chooses among
  certified candidates: no certificate is lost.
- No training: it reuses the exported w128 backup.

## Settings chosen and why

| setting | value | why |
|---|---|---|
| `backup_family` | `strike` for the family flight | 100 % success in simulation on all courses (flown: 15 % on the 11/21 two-cylinder course with the straight nominal, 56 % random) |
| `margin` | 0.1 | user's decision (virtual cylinders) |
| cruise, escape speed | 0.5 m/s | user: about 0.5 m/s. At 1 m/s the family tilted 22–27° in SITL and simulation |
| `k_att`, `tilt_max_deg`, `a_evade` | 3, 8°, 1.0 m/s² | user: attitude never over 10°. Final family tilt ≤ 7.2° in simulation, 5.4–5.6° in the rehearsal and bridge test |
| `select_by` + `escape_variants` | deviation, ±90° at 0.5 m/s | removes the crawl along the first cylinder: two cylinders 21.8 s vs 36.0 s, creep 0.20 vs 0.60 (README §6b) |
| `lqr_alternative` | false | the hover-LQR variant added nothing with deviation; one variant fewer to compute |
| `prefer_committed_variant` | true | keeps the side once chosen (STRIKE option) |
| `lam_rise_max` | 0.15 | blend ramp, with deviation + ±90° on two cylinders: 1.8 switches/s (ramp 0: 7.9; 0.25: 2.6; 0.10: 1.4 but worst case 27.2 s vs 24.2 s) |
| `blends` | 2 (λ 1, 0) | three blends switch more and cost more |

Versions kept: the original flown filter (`cyl_online_tarot650.yaml`, unchanged, replays the 11/21 decisions 100 %);
the ramp-only family (12/12 morning) and the 12/11 gentle family, each a one-line `escape:=` override (YAML header).
Every new option is off by default in the code.

## Verification done (agent sandbox, 2 x86 cores, Python 3.12, numba 0.60)

- `scripts/check_cyl_escape.py`: numba family rollouts and commands vs an independent numpy implementation, 0
  mismatches. `scripts/check_cyl_smoothing.py`: the ramp / latch / deviation selection vs a plain version of STRIKE's
  rule, 0 mismatches in 6000 cases.
- Flown path unchanged: replay of the 11/21 onboard decisions (logs 37, 39) 100 %; `check_cyl_online_fast.py` OK.
- Bridge with a stand-in PX4 over real ROS 2 (`tools/bench_fake.py`), Tarot family YAML, two cylinders: goal 22.0 s,
  550/550 steps, decision max 2.4 ms, whole step max 6.8 ms (x86), tilt 5.6°, clearance 0.31 m.
- Offline rehearsal (`scripts/rehearse_cyl_online_flight.py`) on the agent's machine and on the user's laptop:
  identical, goal 21.64 s, 42 switches, clearance 0.31 m.
- Laptop SITL (Gazebo x500, 12/12): goal 22.06 s (ramp-only 30.65 s), no crawl, clearance about 0.35 m.
- `scripts/pi_compute_bench/family_bench.py` runs end to end on the 11/21 records (sandbox: all PASS).

## Results (details: README §6b, `results/cyl_online/family/`)

| course (episodes) | flown filter, 1 m/s | family ramp 0.25, 0.5 m/s | final family, 0.5 m/s |
|---|---|---|---|
| O3-Tarot (20) | 100 % / 12.7 s | 100 % / 19.1 s | 100 % / 14.1 s |
| 11/21 two-cylinder, straight (20) | 15 % / 35.3 s | 100 % / 36.0 s | 100 % / 21.8 s |
| S1 (20) | 100 % / 13.4 s | 100 % / 16.2 s | 100 % / 13.1 s |
| random (100) | 56 % / 20.7 s | 100 % / 31.9 s | 100 % / 30.4 s |

No contact in any family run. Remaining: λ still dips to the backup about every half second while the vehicle slides
round a cylinder (each time λ returns to 1 the straight nominal points into the cylinder again); left for later
(user, 12/12). A faster escape (0.7 m/s) cuts the dips by a quarter to a third but reaches 10° tilt.

## How estimates were made (so they can be redone)

- Simulation: `ps2rl.online.sim.run_episodes`, `PlantConfig()` defaults (0–2 step delay, rate lag 0.03–0.08 s,
  noise), no wind, `hold 2` (40 ms), the courses in `results/cyl_online/family/README.md`, seed 0 (plant seed 11),
  120 s episodes.
- Pi time: decide() timed in the sandbox with every rollout running the whole horizon (worst case), split into
  rollout-kernel and Python time, Pi ≈ 15.7 × Python + 10.0 × kernel (fitted to the 11/21 onboard decision times),
  × 1.5 for the observed jitter, scaled so the flown filter gives its 6.8 ms. The Pi measures directly (B2, B3).

## Open items

1. The Pi compute check (above) and then the flight day (runbook C, D).
2. The λ dips along a cylinder (see Results). Ideas not tried: a nominal that leans to the side already being passed;
   ramping toward the deviation-chosen variant's blend.
3. The braking end is not invariant (STRIKE's known gap). Disturbance (push) studies with the family are left out.
4. Earlier items still open: the source of the 0.6–0.8 m/s² push estimate (level calibration / motor alignment);
   a fitted Tarot thrust map (the linear map tops out at 1.37 g); end-to-end latency logging; real obstacles.

## People and conventions

User: Jungwon Kim (SNU Aerospace). The Pi and the vehicle are run by the user's side (the Pi's account is `/home/jay`).
Training, if ever needed, goes on the user's laptop GPU (`docker_batch/run_cyl_online_phase1.sh`). Bridge changes need
`colcon build --packages-select ps2rl_px4_bridge` and a new shell. Laptop SITL: container `px4sitl`, `~/ws_shared`,
three terminals (Agent `MicroXRCEAgent udp4 -p 8888`, `make px4_sitl gz_x500`, the launch), records in
`~/ws_shared/experiments/cyl_online/`.
