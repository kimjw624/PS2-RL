#!/usr/bin/env bash
# Decision time of the behaviour-family filter (backup_family strike) on the Raspberry Pi, offline (no PX4, no ROS).
#
# Needs PS2-RL on branch feat/strike-online-family (ps2rl/online/escape.py). Replays the controller steps of the
# 2026-11-21 flights (log 37 straight, log 39 planner) from the Pi's own records through the flown filter and four
# family configurations, and times every decision, typical and worst case, on the worker's core (CPU 3, as flown).
# The first run also compiles the family's numba kernels into the same cache the flight uses, so run it once before
# flying the family.
#
#   bash ~/PS2-RL/scripts/pi_compute_bench/family_bench.sh          # about 5-10 min; send back the .tar.gz it prints
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
export PS2RL=${PS2RL:-$(cd "$HERE/../.." && pwd)} PI_RECORDS=${PI_RECORDS:-$HOME/ps2rl_flights/cyl_online_650}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
[ -f "$PS2RL/ps2rl/online/escape.py" ] || { echo "$PS2RL is not on feat/strike-online-family (no ps2rl/online/escape.py)"; exit 1; }
[ -d "$PI_RECORDS/20261121_114756-G2_650_straight" ] || { echo "flight records not found at $PI_RECORDS"; exit 1; }
if pgrep -f "ps2rl_cyl_online|MicroXRCEAgent|bin/px4" > /dev/null; then
  echo "A bridge, an Agent or a PX4 SITL is running; stop it first so the timings are not shared with it."; exit 1
fi
OUT=$HOME/cyl_family_bench_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"
info() {
  echo "== $1 $(date +%T)"; uname -a; (cd "$PS2RL" && git log --oneline -1) || true
  python3 -c "import numba, numpy, sys; print('python', sys.version.split()[0], 'numba', numba.__version__, 'numpy', numpy.__version__)"
  command -v vcgencmd > /dev/null && { vcgencmd measure_temp; vcgencmd measure_clock arm; vcgencmd get_throttled; } || cat /sys/class/thermal/thermal_zone0/temp
  cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_governor 2> /dev/null || true
}
{ info start; } | tee "$OUT/system.txt"
taskset -c 3 python3 "$HERE/family_bench.py" --passes 1 --out "$OUT/family.json" 2>&1 | tee "$OUT/family.log"
{ info end; } | tee -a "$OUT/system.txt"
tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo; echo "Done. Send back: $OUT.tar.gz"
