# Runbook: obstacle-only online filter on the Tarot 650 (repeat flights, then the STRIKE family)

Written 2026-12-11 for the hardware week after. Branches: PS2-RL `feat/strike-online-family`, dual_stage_rl
`feat/cyl-online-family`. Machines: the Raspberry Pi 4B on the Tarot 650 (`~/PS2-RL`, `~/dual_stage_rl`,
`~/ros2_px4_ws`, records in `~/ps2rl_flights/cyl_online_650`), Pixhawk 6C with PX4 v1.17.

Order: **A** update the Pi → **B** check on the Pi that the family can be deployed → **C** repeat the 11/21 flights
with the flown filter → **D** fly the family. B can be done any time before D; C does not depend on B.

## A. Update the Pi (and the laptop)

```bash
cd ~/PS2-RL
git status --short                 # must print nothing tracked as modified; if it does: git stash
git fetch origin
git switch feat/strike-online-family
git log --oneline -3

cd ~/dual_stage_rl
git status --short
git fetch origin
git switch feat/cyl-online-family
git log --oneline -3

cd ~/ros2_px4_ws
colcon build --packages-select ps2rl_px4_bridge
source install/setup.bash          # and in every new terminal
ls $(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650.yaml
```

`cyl_online_tarot650.yaml` holds exactly the settings flown on 11/21 (taken from the Pi's records: linear thrust
map 0.731, gates 0.4 m / 0.4 m/s / 5°, settle 2 s, bridge CPU 2, worker CPU 3, `io: poll`, 40 ms, records in
`~/ps2rl_flights/cyl_online_650`). With `backup_family` unset it flies the 11/21 filter, unchanged.

## B. Can the family be deployed? (on the Pi, no vehicle, nothing else running)

Stop any bridge, Agent or PX4 SITL first (`pkill -f ps2rl_cyl_online; pkill -f MicroXRCEAgent`).

**B1. Correct code (about 2 min).**

```bash
cd ~/PS2-RL
python3 scripts/check_cyl_escape.py --states 100
```

Pass: both lines end in `mismatches 0`.

**B2. Decision time (5–10 min; also fills the numba cache the flight uses).**

```bash
bash ~/PS2-RL/scripts/pi_compute_bench/family_bench.sh
```

It prints one line per configuration and a `.tar.gz` to send back. Pass, on the `strike 0v l2` line (the chosen
family): worst-case **p99 ≤ 12 ms** and **max ≤ 20 ms**. The `flown l2` line is today's filter on the same core
(11/21 onboard: median 2.9–4.0 ms, max 7.3 ms); expected family / flown about 1.1–1.2.

**B3. The whole bridge against a stand-in PX4 over real ROS 2 (about 1 min each).**

```bash
cd ~/dual_stage_rl/SITL_src/ps2rl_px4_bridge
python3 tools/bench_fake.py --ps2rl_path ~/PS2-RL --config config/cyl_online_tarot650.yaml --fake_cpu 1 --label pi_flown -- obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=straight
python3 tools/bench_fake.py --ps2rl_path ~/PS2-RL --config config/cyl_online_tarot650.yaml --fake_cpu 1 --label pi_family -- obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=straight backup_family:=strike
```

Each prints a short JSON report. Pass for `pi_family`: `outcome` "goal reached"; `steps` at least 99 % of
expected; in `compute`, whole step p95 ≤ 25 ms and max < 40 ms; `px4_rate_gap_ms` p95 ≤ 50 ms; `px4_failsafe` false.
In the sandbox (x86, this course, escape 0.5 m/s at the time): goal 11.3 s, steps 305/305, whole step 2.1 / 3.2 /
5.8 ms (median / p95 / max), command gap 40.1 / 42.5 / 48.0 ms; the two-cylinder course at 1.0 m/s: goal 16.3 s,
429/429 steps. Records go to `/tmp/bench_fake/<label>/`.

**B4 (optional). The Pi's own PX4 SIH SITL**, with the harness used for the 11/20 compute tests, adding
`backup_family:=strike` to the straight run. Same pass rule as B3.

**Decision.** Fly the family (D) only if B1–B3 all pass. If B2 or B3 fails, do not fly it: send the `.tar.gz` and
the bench lines. The family then is refuted for this Pi as it stands (the remedies, such as fewer rollouts or
compiling the decision's Python setup, change the method and are a new round).

## C. Repeat the 11/21 flights (flown filter)

Each terminal on the Pi:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_px4_ws/install/setup.bash
```

Terminal 1, the Agent for the Pixhawk (TELEM2, 921600 baud, as on 11/21; use your device path if it differs):

```bash
MicroXRCEAgent serial --dev /dev/serial0 -b 921600
```

Terminal 2, one flight per line, in this order (each ends by landing; check its summary before the next):

```bash
CFG=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650.yaml
# C0 props off (chain check, as PROPSOFF_test on 11/21)
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=planner policy_timeout:=30 label:=C0_PROPSOFF_test
# C1 = 11/21 G1: one cylinder, planner
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=planner policy_timeout:=30 label:=C1_G1_650_planner
# C2 = 11/21 G2: one cylinder, straight
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=straight policy_timeout:=30 label:=C2_G2_650_straight
# C3 = 11/21 S1: slalom (r 0.1), straight
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG course:=S1 nominal:=straight policy_timeout:=45 label:=C3_S1_650_straight
# C4 = 11/21 S: the two-cylinder layout, planner
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 nominal:=planner policy_timeout:=45 label:=C4_S_650_planner
```

11/21 results to compare with (goal time, steps): G1 7.6 s 190/191; G2 12.3 s 308/309; S1 8.7 s 218/219;
S 13.3 s 333/334. Each flight's log ends with the goal time, control steps, λ, modes and compute.

## D. The STRIKE family (straight nominal only)

Same terminals; the Agent keeps running.

```bash
CFG=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/cyl_online_tarot650.yaml
# D1 one cylinder (sim: 9.2 s, clearance 0.16 m beyond the 0.35 m model radius, sideways up to +1.1 m)
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:=1.7,-0.1,0.27 goal:=3.7,0 nominal:=straight backup_family:=strike policy_timeout:=30 label:=D1_G_650_family
# D2 (optional baseline) the two-cylinder layout with the flown filter, straight: expected to stall in front of the
#    cylinders until the 45 s timeout (sim: 85 % of episodes), then hover and land
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 nominal:=straight policy_timeout:=45 label:=D2_S_650_flown_straight
# D3 the two-cylinder layout with the family, straight: the sideways demo. The first cylinder sits on the straight
#    line to the goal, so the vehicle may go round either side: left of both (sim, 15.3 s, up to y +0.9 m) or right,
#    below the second (laptop SITL 2026-12-11: 17.8 s, down to y -2.2 m). Needs room x -0.6..5.2 m, y -2.8..+1.6 m
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG obstacles:="1.5,-0.3,0.3;3.0,-1.0,0.3" goal:=4.6,-1.0 nominal:=straight backup_family:=strike policy_timeout:=45 label:=D3_S_650_family
# D4 (optional) S1 with the family, straight (sim: 8.1 s)
ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFG course:=S1 nominal:=straight backup_family:=strike policy_timeout:=45 label:=D4_S1_650_family
```

With the family the log's first lines name it (`backup family strike (learned+reflex, lqr+reflex)`) and the flight
CSV has three more columns: `variant` (0 learned + reflex, 1 hover LQR + reflex), `sigma` (reflex weight), `brake_end`.

## Every flight

- Before: battery voltage (log_36 on 11/21 flew on a critical battery); RC in hand with the kill switch; the area
  clear (x −0.6..5.2 m, y −2.8..+1.6 m east / north of the take-off point, 1.5 m up; the airframe's 0.52 m radius
  included).
- Abort (the node hovers in place, then lands): contact with a virtual cylinder, tilt > 35°, speed > 2 m/s, height
  < 0.3 m, odometry older than 0.5 s. PX4's offboard-loss action and RC take over stay as on 11/21.
- After: the summary lines at the end of the log, and `~/ps2rl_flights/cyl_online_650/<time>-<label>/` (flight.csv,
  summary.json, bridge_params.json). Send the folders and the ULogs for the comparison with the simulations.
