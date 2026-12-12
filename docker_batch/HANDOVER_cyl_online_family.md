# Handover: STRIKE behaviour-family backups for the obstacle-only online filter (updated 2026-12-12 evening)

For whoever continues this work. The step-by-step commands are in `docker_batch/RUNBOOK_cyl_online.md`; the method and
all results in `docker_batch/README_cyl_online.md` §6b; the data in `results/cyl_online/family/`.

**What changed on 12/12 evening:** the **blend fade** removes the pulsing along the cylinders. The family flight is
now chosen on the Pi from **three tiers** (user, 21:51: "test the three policies' computation times on the Raspberry
Pi, then use the one that passes and has the most variants"): **most** = fade, 5 blends × 3 variants (15 candidates),
cruise 1.0; **middle** = fade, 3 blends × 3 (9), cruise 1.0; **least** = the 12/12 afternoon final, 2 blends × 3 (6),
ramp 0.15, cruise 0.5. One command (`scripts/pi_compute_bench/choose_family.sh`) runs the checks for all three and
names the tier to fly.

## Start here: the day the Raspberry Pi is available

Goal: find on the Pi which family tier fits the 40 ms control period before one is flown. About 25–35 min, no vehicle,
nothing else running on the Pi (no bridge, Agent or PX4 SITL).

1. **Update** (runbook A): `git pull` both branches (PS2-RL `feat/strike-online-family`, dual_stage_rl
   `feat/cyl-online-family`), `colcon build --packages-select ps2rl_px4_bridge` in `~/ros2_px4_ws`, source it.
2. **numba for the node's Python** (runbook A): the controller runs with the Python on the first line of the node's
   launcher (`$(ros2 pkg prefix ps2rl_px4_bridge)/lib/ps2rl_px4_bridge/ps2rl_cyl_online`); it must import numba.
   The family refuses to start without it ("the escape family needs numba; importing it failed in <python>: ...").
3. **Runbook B, one command** (with ROS 2 and `~/ros2_px4_ws` sourced):
   `bash ~/PS2-RL/scripts/pi_compute_bench/choose_family.sh`. For each tier (most, middle, least) it checks the tier's
   YAML holds the settings it times, then B1 correct code (`check_cyl_escape`, `check_cyl_smoothing`: `mismatches
   0`), B2 decision time on CPU 3 (worst case **p99 ≤ 20 ms, max ≤ 30 ms**), B3 the whole control step through the
   real bridge with a stand-in PX4 (goal reached, steps ≥ 99 %, **whole step max < 40 ms**, p95 ≤ 30 ms, PX4 command
   gap p95 ≤ 50 ms, no failsafe). It fills the numba cache the flight uses.
4. **Read the decision** it prints (also `~/cyl_family_choice_<time>/choice.txt`): `FLY tier "<tier>"` = the tier
   with the most candidates that passed B1–B3, with its runbook-D launch line; or `NO family tier passes` (then the
   family is not flown on this Pi).
5. **Send back** the archive it prints (`~/cyl_family_choice_<time>.tar.gz`).

Expected on the Pi by the rule fitted on 12/11 (worst case ≈ 3 ms + 0.77 ms per w128 rollout, × 1.5 for jitter; rollouts
= candidates + the committed plan): most ~23 ms (likely over the 20 ms line), middle ~16 ms, least ~13 ms. The 11/21
filter onboard: decision median 2.9–4.0 ms, max 7.3 ms, whole step max 16.3 ms. Sandbox timings scatter by about 2×
in absolute terms: the Pi measurement decides.

## Flight-day plan (user, 2026-12-12)

1. Pi compute check (above).
2. Repeat the two 11/21 flights exactly as flown then, with the original filter (`cyl_online_tarot650.yaml`,
   `backup_family` unset): the single-cylinder case (11/21 G1 planner or G2 straight) and the two-cylinder layout
   with the planner nominal + filter (11/21 S). Runbook C.
3. Then, only if a tier passed the compute check, one flight of that tier on the two-cylinder layout with the straight
   nominal (its YAML; runbook D has the line for each tier).

## Where things stand

- **Hardware 2026-11-21** (Tarot 650, Pi 4B, PX4 v1.17, outdoors): four flights with the filter as it was (learned
  w128 backup alone, λ {1, 0}, 40 ms) all reached the goal. With the straight nominal near two cylinders the vehicle
  held its hover for long stretches (log_39: 33 % of steps).
- **This work:** STRIKE's behaviour family as the backup, behind one switch, `backup_family` (`flown` default = the
  11/21 filter, unchanged; `strike` = the family). User's requirements: straight nominal only for the family ("a
  nominal that does not consider safety at all, combined with our filter"); STRIKE-faithful; attitude never over
  10°; less oscillation (12/12: "what makes the drone stop pulsing so bad", computation and tilt set aside); the
  original version kept for the flight-day repeats; fewer candidates if the compute is too long ("for the sake of the
  hardware experiment").
- **Status:** implemented, checked, simulated, run through the real bridge with a stand-in PX4, and flown in the laptop
  SITL (Gazebo x500, 12/12 evening). **Not yet run on the Pi or flown on hardware.**

## Branches

| repo | branch | base |
|---|---|---|
| `kimjw624/ps2-rl` | `feat/strike-online-family` | `feat/strike-online` f750c72 |
| `saluv1/dual_stage_rl` | `feat/cyl-online-family` | `feat/cyl-online-bridge` 0513b8a |

## The family tiers (`ps2rl/online/escape.py`, `ps2rl/online/filter.py`)

- Margin h = clearance − s·0.2 − s²/(2·a_evade) (s: approach speed): STRIKE's h_c with the chasers at rest.
- Reflex: weight σ 0 above h = 2.0 m, 1 below 0.5 m; a velocity loop away from the most critical cylinder, turned by
  the variant's angle, deflected by cylinders near the hover point, climbing to ≥ 1 m above the floor.
- Variants: learned w128 + reflex straight away, learned + reflex at +90°, learned + reflex at −90°. Every blend
  (most: λ 1, 0.75, 0.5, 0.25, 0; middle: 1, 0.5, 0; least: 1, 0) × every variant is a candidate (15 / 9 / 6); a
  rollout (1 s) certifies when it ends in the base set with the
  reflex off, or where it can brake clear. As in STRIKE, the braking end is **not an invariant set**.
- Selection: STRIKE's `select_by: deviation` — the certified candidate whose first command is closest to the
  nominal's — within an allowance; equal choices keep the committed variant. **Blend fade** (new, not in STRIKE;
  `escape` keys `blend_h_on` 0, `blend_h_off` 1.0): the allowance is at most (h − 0)/(1.0 − 0), so the nominal's
  share falls smoothly as a cylinder nears instead of being cut at the certificate's edge; if only larger blends are
  certified, the smallest of those (most, middle). The least tier has no fade but the blend ramp (λ may rise 0.15 per
  decision). The selection only chooses among certified candidates: no certificate is lost.
- No training: it reuses the exported w128 backup.

## Settings chosen and why

| setting | value | why |
|---|---|---|
| `backup_family` | `strike` for the family flight | 100 % success in simulation on all courses (flown: 15 % on the 11/21 two-cylinder course with the straight nominal, 56 % random) |
| `margin` | 0.1 | user's decision (virtual cylinders) |
| escape speed | 0.5 m/s | gentle reflex; escapes at 1.0 m/s were slower in the bridge (17.6 vs 15.9 s with 5 blends) |
| `k_att`, `tilt_max_deg`, `a_evade` | 3, 8°, 1.0 m/s² | user: attitude never over 10° (final: sim ≤ 7.3°, bridge 6.6°, SITL 5.0° with 5 blends) |
| `select_by` + `escape_variants` | deviation, ±90° at 0.5 m/s | slides round a cylinder instead of crawling; without the side escapes (1 variant) the fade backtracks 22–24 % of the time and takes 32–35 s on two cylinders |
| `lqr_alternative` | false | the hover-LQR variant added nothing with deviation; one variant fewer to compute |
| `prefer_committed_variant` | true | keeps the side once chosen (STRIKE option) |
| `blend_h_on` / `blend_h_off` | 0 / 1.0 m (most, middle) | removes the pulsing: λ changes per second on two cylinders 1.80 (least) → 0.91 (most) / 1.24 (middle) at cruise 1.0; 0.50 at 0.5 |
| `blends` | most 5, middle 3, least 2 | the user's three tiers; the Pi picks (most ~23 ms estimated, middle ~16, least ~13); the fade with 2 blends tilts to 11°, so least keeps the ramp instead |
| `lam_rise_max` | 0 (most, middle), 0.15 (least) | with the fade a ramp changes nothing |
| cruise | 1.0 m/s (most, middle), 0.5 (least) | user's choice after SITL (17:21): 16–17 s on two cylinders; least as flown in SITL 12/12 afternoon |

Versions kept: the original flown filter (`cyl_online_tarot650.yaml`, unchanged, replays the 11/21 decisions 100 %);
the three tier YAMLs (most / middle = `cyl_online_tarot650_family.yaml` / least), identical except blends, cruise and
the escape keys; the ramp-only family (12/12 morning) and the 12/11 gentle family as one-line `escape:=` overrides
(YAML header). Every option is off by default in the code.

## Verification done (agent sandbox, 2 x86 cores, Python 3.12, numba 0.60)

- `scripts/check_cyl_escape.py`: numba family rollouts and commands vs an independent numpy implementation, 0
  mismatches. `scripts/check_cyl_smoothing.py`: ramp / latch / deviation / fade selection vs a plain version of
  STRIKE's rule (plus the fade), 0 mismatches in 8000 cases; the choice is always certified when anything is.
- Flown path unchanged: replay of the 11/21 onboard decisions (logs 37, 39) 100 %; `check_cyl_online_fast.py` OK.
- Bridge with a stand-in PX4 over real ROS 2 (`tools/bench_fake.py`), the tier YAMLs, two cylinders: most 15.86 s
  (tilt 4.9°, clearance 0.39 m), middle 16.94 s (6.6°, 0.47 m), least 21–22 s; no failsafe.
- Laptop SITL (Gazebo x500, 12/12, the user): most at cruise 1.0 15.58 s (5 cuts, tilt 5.0°, clearance 0.41 m; at cruise
  0.5: 23.2 / 23.7 s, 1 cut, tilt 2.4°); middle 17.49 s (6 cuts, tilt 6.6°, clearance 0.45 m); least 22.06 s (12/12
  afternoon); the ramp-only family 30.65 s.
- `scripts/pi_compute_bench/choose_family.py` (B1–B3 for the three tiers) runs end to end in the sandbox (2 x86 cores,
  CPUs remapped); `family_bench.py` alone too.

## Results (details: README §6b, `results/cyl_online/family/`)

Simulation, success / mean time (no contact in any family run):

| course (episodes) | flown filter, 1 m/s | least, 0.5 m/s | middle, 1.0 m/s | most, 1.0 m/s |
|---|---|---|---|---|
| O3-Tarot (20) | 100 % / 12.7 s | 100 % / 14.1 s | 100 % / 11.1 s | 100 % / 10.2 s |
| 11/21 two-cylinder, straight (20) | 15 % / 35.3 s | 100 % / 21.8 s | 100 % / 17.3 s | 100 % / 15.9 s |
| S1 (20) | 100 % / 13.4 s | 100 % / 13.1 s | 100 % / 10.5 s | 100 % / 9.8 s |
| random (100) | 56 % / 20.7 s | 100 % / 30.4 s | 100 % / 18.9 s | 100 % / 18.2 s |

Two cylinders, pulsing (λ changes per second / acceleration RMS / tilt max / clearance): least 1.80 / 0.43 / 7.0° /
0.28 m; middle 1.24 / 0.49 / 7.3° / 0.44 m; most 0.91 / 0.34 / 5.7° / 0.39 m. The fade at cruise 0.5 (3 blends): 0.50 /
0.10 / 2.7° / 0.53 m, 24.0 s.

## How estimates were made (so they can be redone)

- Simulation: `ps2rl.online.sim.run_episodes`, `PlantConfig()` defaults (0–2 step delay, rate lag 0.03–0.08 s,
  noise), no wind, `hold 2` (40 ms), the courses in `results/cyl_online/family/README.md`, seed 0 (plant seed 11),
  120 s episodes. Pulsing metrics: λ changes per second (sum of |Δλ| over the flight time), cuts (λ falling from ≥ 0.5
  to < 0.5), acceleration RMS, share of time moving away from the goal.
- Pi time: the rule fitted on 12/11 to the 11/21 onboard decisions (worst case ≈ 3 ms + 0.77 ms per w128 rollout,
  × 1.5); sandbox timing (decide() split into Python and rollout kernel, Pi ≈ 15.7 × Python + 10.0 × kernel) for
  ratios between configurations only, since its absolute values scatter by about 2× from run to run. B2 measures.

## Open items

1. The Pi compute check (above, picks the tier) and then the flight day (runbook C, D).
2. At cruise 1.0 some swinging remains near the cylinders (about 1.2 blend changes per second in simulation); cruise
   0.5 removes most of it. The blend fade is a new option, not in STRIKE.
3. The braking end is not invariant (STRIKE's known gap). Disturbance (push) studies with the family are left out.
4. Earlier items still open: the source of the 0.6–0.8 m/s² push estimate (level calibration / motor alignment);
   a fitted Tarot thrust map (the linear map tops out at 1.37 g); end-to-end latency logging; real obstacles.

## People and conventions

User: Jungwon Kim (SNU Aerospace). The Pi and the vehicle are run by the user's side (the Pi's account is `/home/jay`).
Training, if ever needed, goes on the user's laptop GPU (`docker_batch/run_cyl_online_phase1.sh`). Bridge changes need
`colcon build --packages-select ps2rl_px4_bridge` and a new shell. Laptop SITL: container `px4sitl`, `~/ws_shared`,
three terminals (Agent `MicroXRCEAgent udp4 -p 8888`, `make px4_sitl gz_x500`, the launch), records in
`~/ws_shared/experiments/cyl_online/`; compare runs with `python3 ~/ws_shared/PS2-RL/scripts/plot_cyl_runs.py -n 3`.
