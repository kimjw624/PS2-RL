# Runbook: obstacle-only online filter on the Tarot 650 (repeat flights, then the final STRIKE family)

Updated 2026-12-12 for the next hardware day. Branches: PS2-RL `feat/strike-online-family`, dual_stage_rl
`feat/cyl-online-family`. Machines: the Raspberry Pi 4B on the Tarot 650 (`~/PS2-RL`, `~/dual_stage_rl`,
`~/ros2_px4_ws`, records in `~/ps2rl_flights/cyl_online_650`), Pixhawk 6C with PX4 v1.17.

Flight-day plan (user, 2026-12-12):

1. **A** update the Pi.
2. **B** measure on the Pi whether the final family fits the 40 ms control period (no vehicle needed). This decides
   whether D is flown.
3. **C** repeat the two 11/21 flights exactly as flown then: the single-cylinder case and the two-cylinder layout with
   the planner nominal + filter (the original flown filter, `cyl_online_tarot650.yaml`, unchanged).
4. **D** only if B passed: one flight of the final family on the two-cylinder layout (the version flown in the laptop
   SITL on 12/12).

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
`cyl_online_tarot650_family.yaml` is the same plus the final family (section D).

## B. Does the final family fit the 40 ms control period? (on the Pi, no vehicle, nothing else running)

Stop any bridge, Agent or PX4 SITL first (`pkill -f ps2rl_cyl_online; pkill -f MicroXRCEAgent`). About 15 min in all.

**B1. Correct code (about 2 min).**

```bash
cd ~/PS2-RL
python3 scripts/check_cyl_escape.py --states 100
python3 scripts/check_cyl_smoothing.py
```

Pass: every line ends in `mismatches 0`.

**B2. Decision time, offline (5–10 min; also fills the numba cache the flight uses).**

```bash
bash ~/PS2-RL/scripts/pi_compute_bench/family_bench.sh
```

It replays the 11/21 flight states through three filters on the worker's core (CPU 3) and prints one line each, then
a `.tar.gz` to send back:

| line | what | pass |
|---|---|---|
| `flown l2` | the 11/21 filter (reference; onboard 11/21: median 2.9–4.0 ms, max 7.3 ms) | — |
| `family ramp 0.25` | fallback: gentle family, ramp only (2 variants) | worst p99 ≤ 20 ms, max ≤ 30 ms |
| `family final` | **the final family** (deviation, ±90° escapes, ramp 0.15; 3 variants) | **worst p99 ≤ 20 ms, max ≤ 30 ms** |

Each family line ends in `PASS` or `FAIL`. Expected from the sandbox, scaled to the Pi by the 11/21 calibration:
final about 10 ms median, 16 ms p99 (ramp-only about 6 / 11 ms); the ratio final / flown on the sandbox was 1.5–2.

**B3. The whole control step, through the real bridge against a stand-in PX4 over real ROS 2 (about 1 min).**
This is the test of the 40 ms period: it runs the bridge exactly as in flight (worker on CPU 3, bridge on CPU 2) on
the D course.

```bash
cd ~/dual_stage_rl/SITL_src/ps2rl_px4_bridge
python3 tools/bench_fake.py --ps2rl_path ~/PS2-RL --config config/cyl_online_tarot650_family.yaml --fake_cpu 1 --timeout 200 --label pi_final -- 'obstacles:=1.5,-0.3,0.3;3.0,-1.0,0.3' goal:=4.6,-1.0
python3 tools/bench_fake.py --ps2rl_path ~/PS2-RL --config config/cyl_online_tarot650.yaml --fake_cpu 1 --label pi_flown -- obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=planner
```

Each prints a short JSON report (also `/tmp/bench_fake/<label>/bench.json`). Pass for `pi_final`:

- `outcome` "goal reached" (sandbox: 22.0 s);
- `steps` at least 99 % of expected;
- `compute`: **whole step max < 40 ms** and p95 ≤ 30 ms (11/21 onboard, flown filter: median 10.3–11.8 ms, max 16.3);
- `px4_rate_gap_ms` p95 ≤ 50 ms, `px4_failsafe` false.

`pi_flown` is the reference for the same numbers with the 11/21 filter.

**B4. Send back.**

```bash
tar czf ~/pi_compute_$(date +%Y%m%d_%H%M).tar.gz ~/cyl_family_bench_*.tar.gz /tmp/bench_fake/pi_final /tmp/bench_fake/pi_flown
```

**Decision.** Fly D only if B1, B2 (`family final` PASS) and B3 (`pi_final` passes) all pass. If the final family fails
but `family ramp 0.25` passes, the ramp-only fallback is available (launch line in D), but it is slower and crawls
along the first cylinder (laptop SITL 12/12: 30.65 s); whether to fly it is the user's call. If both fail, the family
is not flown on this Pi as it stands; send the `.tar.gz` and the bench lines.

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

## D. The final STRIKE family (only if B passed)

Same terminals; the Agent keeps running. One flight, the two-cylinder layout with the straight nominal, using
`cyl_online_tarot650_family.yaml`: the 11/21 settings plus STRIKE's behaviour family, cruise 0.5 m/s, a gentle escape
reflex (0.5 m/s, attitude gain 3, tilt limit 8°), STRIKE's deviation selection with escape variants at ±90°, the
committed variant kept, blend ramp 0.15; timeout 90 s; tilt abort 15°.

```bash
CFGF=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650_family.yaml
# D1 the two-cylinder layout with the final family. Expected about 22 s (sim 21.8 s, at most 24.2 s; bridge test 22.0 s;
#    laptop SITL 22.06 s), tilt under 10°. The first cylinder sits on the straight line to the goal, so the vehicle
#    may go round either side (the bridge test and the laptop SITL went right, below the second cylinder, to y -2.0 m).
#    Needs room x -0.6..5.2 m, y -2.8..+1.6 m.
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFGF obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 label:=D1_S_650_family_final
```

The log's first lines must name the final family: `backup family strike (learned+reflex, learned+reflex(0.5 m/s, +90
deg), learned+reflex(0.5 m/s, -90 deg); escape 0.5 m/s; blend ramp 0.15/decision; keeps the committed variant; select
by deviation)`. The flight CSV has three more columns: `variant` (0 straight-away escape, 1 escape +90°, 2 escape
−90°), `sigma` (reflex weight), `brake_end`.

Fallback, only if B2/B3 failed for the final family but passed for `family ramp 0.25` (user's call):

```bash
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFGF obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 \
  escape:='{"escape_speed": 0.5, "k_att": 3.0, "tilt_max_deg": 8.0, "a_evade": 1.0, "lam_rise_max": 0.25}' label:=D1_S_650_family_ramp
```

## Every flight

- Before: battery voltage (log_36 on 11/21 flew on a critical battery); RC in hand with the kill switch; the area
  clear (x −0.6..5.2 m, y −2.8..+1.6 m east / north of the take-off point, 1.5 m up; the airframe's 0.52 m radius
  included).
- Abort (the node hovers in place, then lands): contact with a virtual cylinder, tilt > 35° (family YAML: 15°),
  speed > 2 m/s, height < 0.3 m, odometry older than 0.5 s. PX4's offboard-loss action and RC take over stay as on
  11/21.
- After: the summary lines at the end of the log, and `~/ps2rl_flights/cyl_online_650/<time>-<label>/` (flight.csv,
  summary.json, bridge_params.json). Send the folders and the ULogs for the comparison with the simulations
  (`scripts/compare_cyl_flight_sim.py`, `scripts/plot_cyl_online_flight.py`).
