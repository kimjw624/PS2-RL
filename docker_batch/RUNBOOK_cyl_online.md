# Runbook: obstacle-only online filter on the Tarot 650 (repeat flights, then the final STRIKE family)

Updated 2026-12-12 (evening: three family tiers, the Pi check picks the one with the most candidates that passes) for the next hardware day. Branches: PS2-RL `feat/strike-online-family`, dual_stage_rl
`feat/cyl-online-family`. Machines: the Raspberry Pi 4B on the Tarot 650 (`~/PS2-RL`, `~/dual_stage_rl`,
`~/ros2_px4_ws`, records in `~/ps2rl_flights/cyl_online_650`), Pixhawk 6C with PX4 v1.17.

Flight-day plan (user, 2026-12-12):

1. **A** update the Pi.
2. **B** measure on the Pi which family tier fits the 40 ms control period (no vehicle needed): one command times the
   three tiers and picks the one with the most candidates that passes. This decides whether, and which, D is flown.
3. **C** repeat the two 11/21 flights exactly as flown then: the single-cylinder case and the two-cylinder layout with
   the planner nominal + filter (the original flown filter, `cyl_online_tarot650.yaml`, unchanged).
4. **D** only if a tier passed B: one flight of the chosen tier on the two-cylinder layout. Tiers (all flown in the
   laptop SITL on 12/12): **most** = 5 blends × 3 variants with the blend fade, cruise 1.0 (15.58 s); **middle** = 3
   blends × 3 with the fade, cruise 1.0 (17.49 s); **least** = 2 blends × 3 with ramp 0.15, cruise 0.5 (22.06 s; the
   12/12 afternoon final, pulses along the cylinders).

## A. Update the Pi (and the laptop)

```bash
cd ~/PS2-RL
git status --short                 # must print nothing tracked as modified; if it does: git stash
git fetch origin
git switch feat/strike-online-family && git pull --ff-only
git log --oneline -3

cd ~/dual_stage_rl
git status --short
git fetch origin
git switch feat/cyl-online-family && git pull --ff-only
git log --oneline -3

cd ~/ros2_px4_ws
colcon build --packages-select ps2rl_px4_bridge
source install/setup.bash          # and in every new terminal
ls $(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650*.yaml
```

The bridge's controller runs with the Python named on the first line of the node's launcher; it must have numba (the
family refuses to start without it; on 12/12 the laptop's launcher pointed at a Python without numba):

```bash
S=$(ros2 pkg prefix ps2rl_px4_bridge)/lib/ps2rl_px4_bridge/ps2rl_cyl_online
$(head -1 $S | cut -c3-) -c "import sys, numba, numpy; print(sys.executable, 'numba', numba.__version__, 'numpy', numpy.__version__)"
```

If that fails, install numba for that Python (`<that python> -m pip install --user --break-system-packages
numba==0.60.0`, which keeps numpy 1.26), or rebuild the bridge from a shell whose `python3` has numba.

`cyl_online_tarot650.yaml` holds exactly the settings flown on 11/21 (taken from the Pi's records: linear thrust
map 0.731, gates 0.4 m / 0.4 m/s / 5°, settle 2 s, bridge CPU 2, worker CPU 3, `io: poll`, 40 ms, records in
`~/ps2rl_flights/cyl_online_650`). With `backup_family` unset it flies the 11/21 filter, unchanged.
The family tiers are the same plus the family: `cyl_online_tarot650_family_most.yaml`,
`cyl_online_tarot650_family.yaml` (middle) and `cyl_online_tarot650_family_least.yaml` (section D); the `ls` above
must list all four YAMLs.

## B. Which family tier fits the 40 ms control period? (on the Pi, no vehicle, nothing else running)

User, 12/12: "test the three policies' computation times on the Raspberry Pi, then use the one that passes and has the
most variants." The tiers, in the order they are preferred (candidates = blends × the 3 escape variants; all with the
gentle reflex, deviation selection and the ±90° escapes):

| tier | YAML | blends | candidates | selection | cruise | laptop SITL (two cylinders) | Pi estimate, worst case |
|---|---|---|---|---|---|---|---|
| most | `cyl_online_tarot650_family_most.yaml` | 5 | 15 | blend fade 0–1 m | 1.0 m/s | 15.58 s, 5 cuts, tilt 5.0° | ~23 ms |
| middle | `cyl_online_tarot650_family.yaml` | 3 | 9 | blend fade 0–1 m | 1.0 m/s | 17.49 s, 6 cuts, tilt 6.6° | ~16 ms |
| least | `cyl_online_tarot650_family_least.yaml` | 2 | 6 | ramp 0.15, no fade | 0.5 m/s | 22.06 s, ~20 cuts (pulses) | ~13 ms |

(Estimates by the rule fitted to the 11/21 onboard decisions: worst case ≈ 3 ms + 0.77 ms per rollout, × 1.5. The
measurement below decides.)

Stop any bridge, Agent or PX4 SITL first (`pkill -f ps2rl_cyl_online; pkill -f MicroXRCEAgent`). One command, about
20–30 min (it also fills the numba cache the flight uses):

```bash
source /opt/ros/<distro>/setup.bash && source ~/ros2_px4_ws/install/setup.bash
bash ~/PS2-RL/scripts/pi_compute_bench/choose_family.sh
```

It checks that each tier's YAML (in `~/dual_stage_rl` and as installed) holds the settings it times, then for every
tier:

- **B1, correct code** (once): `check_cyl_escape.py --states 100` and `check_cyl_smoothing.py`, every line
  `mismatches 0`;
- **B2, decision time** (`family_bench.py` on CPU 3, the 11/21 flight states, worst case = every rollout runs the whole
  1 s): **p99 ≤ 20 ms and max ≤ 30 ms**;
- **B3, the whole control step through the real bridge** against a stand-in PX4 over real ROS 2 (`tools/bench_fake.py`,
  the tier's YAML, the two-cylinder layout of D, worker on CPU 3 and bridge on CPU 2 as in flight): goal reached, steps
  ≥ 99 % of expected, **whole step max < 40 ms** and p95 ≤ 30 ms, PX4 command gap p95 ≤ 50 ms, no failsafe. (The 11/21
  filter on the O3 course runs too, as a reference.)

It ends with a table and the decision, also in `~/cyl_family_choice_<time>/choice.txt`:

```
tier    cand  B1    B2 worst p99 / max [ms]   B3 step p95 / max [ms], goal [s]   result
most      15  PASS  ...
middle     9  PASS  ...
least      6  PASS  ...

FLY tier "<tier>" (<n> candidates, <yaml>): the tier with the most candidates that passed B1-B3. Runbook D:
CFGF=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/<yaml>
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFGF obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 label:=D1_S_650_family_<tier>
```

**Decision.** Fly the tier it names (the one with the most candidates that passed all three), and only that one. If it
prints `NO family tier passes`, the family is not flown on this Pi as it stands. Send back the archive it prints
(`~/cyl_family_choice_<time>.tar.gz`) either way.

By hand, if needed: `python3 scripts/check_cyl_escape.py --states 100` and `python3 scripts/check_cyl_smoothing.py`
in `~/PS2-RL` (B1); `bash ~/PS2-RL/scripts/pi_compute_bench/family_bench.sh` (B2, all tiers; one line per tier ending
in PASS or FAIL); for B3, in `~/dual_stage_rl/SITL_src/ps2rl_px4_bridge`, per tier:
`python3 tools/bench_fake.py --ps2rl_path ~/PS2-RL --config config/<tier yaml> --fake_cpu 1 --timeout 200 --label pi_<tier> -- 'obstacles:=1.5,-0.3,0.3;3.0,-1.0,0.3' goal:=4.6,-1.0`
(sandbox: most 15.9 s, middle 16.9 s, least 21–22 s).

## C. Repeat the 11/21 flights (the original flown filter, exactly as on 11/21)

Each terminal on the Pi:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_px4_ws/install/setup.bash
```

Terminal 1, the Agent for the Pixhawk (TELEM2, 921600 baud, as on 11/21; use your device path if it differs):

```bash
MicroXRCEAgent serial --dev /dev/serial0 -b 921600
```

Terminal 2, one flight per line (each ends by landing; check its summary before the next). The parameters are those
in the 11/21 records (`bridge_params.json`): cruise 1 m/s, λ {1, 0}, horizon 1 s, 40 ms.

```bash
CFG=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650.yaml
# C0 props off (chain check, as PROPSOFF_test on 11/21)
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=planner policy_timeout:=30 label:=C0_PROPSOFF_test
# C1 the single-cylinder case. 11/21 flew it twice: G1 with the planner nominal, G2 straight. Fly the one meant:
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=planner policy_timeout:=30 label:=C1_G1_650_planner
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=straight policy_timeout:=30 label:=C1_G2_650_straight
# C2 the two-cylinder layout with the planner nominal + filter (11/21 S)
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 nominal:=planner policy_timeout:=45 label:=C2_S_650_planner
```

11/21 results to compare with (goal time, control steps): G1 7.6 s 190/191; G2 12.3 s 308/309; S 13.3 s 333/334.
Each flight's log ends with the goal time, control steps, λ, modes and compute. The log's first lines must say
`backup family flown` (the original filter).

## D. The family tier chosen in B (only if one passed)

Same terminals; the Agent keeps running. One flight, the two-cylinder layout with the straight nominal, using the YAML
of the tier that `choose_family.sh` named (B). Every tier: the 11/21 settings plus STRIKE's behaviour family with a
gentle escape reflex (0.5 m/s, attitude gain 3, tilt limit 8°), STRIKE's deviation selection with escape variants at
±90° and the committed variant kept; timeout 90 s; tilt abort 15°. The tiers differ in blends, the blend fade (the blend
at most h / 1 m, h = STRIKE's margin to the nearest cylinder) and cruise (table in B). The first cylinder sits on the
straight line to the goal, so the vehicle may go round either side (the bridge tests and the laptop SITL went right,
below the second cylinder, to y −2.3 m). Needs room x −0.6..5.2 m, y −2.8..+1.6 m.

```bash
# exactly ONE of these: the tier B chose (choose_family.sh prints the same line)

# most: 5 blends, fade, cruise 1.0. Expected about 16 s (sim 15.9 s; bridge 15.86 s; laptop SITL 15.58 s), tilt under 10°
#   (sim max 5.7°, SITL 5.0°), clearance about 0.4 m
CFGF=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650_family_most.yaml
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFGF obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 label:=D1_S_650_family_most

# middle: 3 blends, fade, cruise 1.0. Expected about 17 s (sim 17.3 s; bridge 16.94 s; laptop SITL 17.49 s), tilt under
#   10° (sim max 7.3°, SITL 6.6°), clearance about 0.45 m
CFGF=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650_family.yaml
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFGF obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 label:=D1_S_650_family_middle

# least: 2 blends, ramp 0.15, cruise 0.5. Expected about 22 s (sim 21.8 s; bridge 21-22 s; laptop SITL 22.06 s), tilt
#   under 10° (sim max 7.0°), clearance about 0.3 m; the blend cuts to the backup ~20 times along the cylinders
CFGF=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650_family_least.yaml
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFGF obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 label:=D1_S_650_family_least
```

The log's first lines must name the tier: `5 blends` / `3 blends` / `2 blends`, and `backup family strike
(learned+reflex, learned+reflex(0.5 m/s, +90 deg), learned+reflex(0.5 m/s, -90 deg); escape 0.5 m/s; ...; select by
deviation; ...)` ending in `blend fades over h 0-1 m)` for most and middle, with `blend ramp 0.15/decision` for least.
The flight CSV has three more columns: `variant` (0 straight-away escape, 1 escape +90°, 2 escape −90°), `sigma` (reflex
weight), `brake_end`.

## Every flight

- Before: battery voltage (log_36 on 11/21 flew on a critical battery); RC in hand with the kill switch; the area
  clear (x −0.6..5.2 m, y −2.8..+1.6 m east / north of the take-off point, 1.5 m up; the airframe's 0.52 m radius
  included).
- Abort (the node hovers in place, then lands): contact with a virtual cylinder, tilt > 35° (family YAML: 15°),
  speed > 2 m/s, height < 0.3 m, odometry older than 0.5 s. PX4's offboard-loss action and RC take over stay as on
  11/21.
- After: the summary lines at the end of the log, and `~/ps2rl_flights/cyl_online_650/<time>-<label>/` (flight.csv,
  summary.json, bridge_params.json). Send the folders and the ULogs for the comparison with the simulations
  (`scripts/compare_cyl_flight_sim.py`, `scripts/plot_cyl_online_flight.py`). To compare the day's flights:
  `python3 ~/PS2-RL/scripts/plot_cyl_runs.py --root ~/ps2rl_flights/cyl_online_650 -n 3`.
