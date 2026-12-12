#!/usr/bin/env bash
# Runbook B in one command on the Raspberry Pi: which family tier fits the 40 ms control period?
#   most   = 5 blends x 3 variants (15 candidates), blend fade, cruise 1.0   (cyl_online_tarot650_family_most.yaml)
#   middle = 3 blends x 3 variants (9),  blend fade, cruise 1.0              (cyl_online_tarot650_family.yaml)
#   least  = 2 blends x 3 variants (6),  ramp 0.15, cruise 0.5               (cyl_online_tarot650_family_least.yaml)
# Runs B1 (code checks), B2 (decision time on CPU 3) and B3 (the real bridge with a stand-in PX4) for every tier and
# prints the tier with the most candidates that passes all three, with its runbook-D launch line, or that none passes.
# About 20-30 min. Also fills the numba cache the flight uses.
#
#   source /opt/ros/<distro>/setup.bash && source ~/ros2_px4_ws/install/setup.bash
#   bash ~/PS2-RL/scripts/pi_compute_bench/choose_family.sh                    # send back the .tar.gz it prints
#
# Paths: PS2RL (default: this checkout), DSRL (default ~/dual_stage_rl), PI_RECORDS (default ~/ps2rl_flights/cyl_online_650).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
export PS2RL=${PS2RL:-$(cd "$HERE/../.." && pwd)} DSRL=${DSRL:-$HOME/dual_stage_rl}
export PI_RECORDS=${PI_RECORDS:-$HOME/ps2rl_flights/cyl_online_650}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
CFG=$DSRL/SITL_src/ps2rl_px4_bridge/config
grep -q blend_h_off "$PS2RL/ps2rl/online/escape.py" 2> /dev/null || { echo "$PS2RL has no blend fade: git pull PS2-RL (feat/strike-online-family) first"; exit 1; }
for y in cyl_online_tarot650_family_most.yaml cyl_online_tarot650_family.yaml cyl_online_tarot650_family_least.yaml; do
  [ -f "$CFG/$y" ] || { echo "$CFG/$y missing: git pull dual_stage_rl (feat/cyl-online-family) first"; exit 1; }
done
[ -d "$PI_RECORDS/20261121_114756-G2_650_straight" ] || { echo "11/21 flight records not found at $PI_RECORDS"; exit 1; }
command -v ros2 > /dev/null || { echo "source ROS 2 and ~/ros2_px4_ws/install/setup.bash first (B3 runs the real bridge)"; exit 1; }
ros2 pkg prefix ps2rl_px4_bridge > /dev/null 2>&1 || { echo "ps2rl_px4_bridge is not built/sourced: colcon build --packages-select ps2rl_px4_bridge, then source"; exit 1; }
SHARE=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config
for y in cyl_online_tarot650_family_most.yaml cyl_online_tarot650_family.yaml cyl_online_tarot650_family_least.yaml; do
  cmp -s "$CFG/$y" "$SHARE/$y" || { echo "the installed $y differs from $CFG/$y: colcon build --packages-select ps2rl_px4_bridge in ~/ros2_px4_ws, then source again"; exit 1; }
done
if pgrep -f "ps2rl_cyl_online|MicroXRCEAgent|bin/px4" > /dev/null; then
  echo "A bridge, an Agent or a PX4 SITL is running; stop it first so the timings are not shared with it."; exit 1
fi
OUT=$HOME/cyl_family_choice_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"
info() {
  echo "== $1 $(date +%T)"; uname -a; (cd "$PS2RL" && git log --oneline -1) || true; (cd "$DSRL" && git log --oneline -1) || true
  python3 -c "import numba, numpy, sys; print('python', sys.version.split()[0], 'numba', numba.__version__, 'numpy', numpy.__version__)"
  command -v vcgencmd > /dev/null && { vcgencmd measure_temp; vcgencmd measure_clock arm; vcgencmd get_throttled; } || cat /sys/class/thermal/thermal_zone0/temp 2> /dev/null || true
  cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_governor 2> /dev/null || true
}
{ info start; } | tee "$OUT/system.txt"
python3 "$HERE/choose_family.py" --out "$OUT" "$@" 2>&1 | tee "$OUT/choose.log"
{ info end; } | tee -a "$OUT/system.txt"
for d in /tmp/bench_fake/pi_most /tmp/bench_fake/pi_middle /tmp/bench_fake/pi_least /tmp/bench_fake/pi_flown; do
  [ -d "$d" ] && cp -r "$d" "$OUT/"
done
tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo; echo "Done. The choice is in $OUT/choice.txt. Send back: $OUT.tar.gz"
