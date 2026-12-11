#!/usr/bin/env bash
# Decision-time benchmark of the PS2-RL online filter on the Raspberry Pi, offline (no PX4, no ROS, no vehicle link).
#
# Replays the controller steps of the 2026-11-21 flights (log 37 straight, log 39 planner) from the Pi's own flight
# records through the filter, with more lambda values (2, 3, 5, 9, 17) and more backup policies (the flown w128;
# + hover LQR; w128 + w64 + w32 + LQR; 2 / 4 / 8 copies of w128), and times every decision: the typical case and the
# worst case (every rollout runs the full 1 s horizon). Serial on the worker's core (CPU 3, as flown), then the same
# rollouts spread over 3 cores (0, 1, 3; the bridge's core 2 left out).
#
#   bash ~/PS2-RL/scripts/pi_compute_bench/pi_compute_bench.sh
#   QUICK=1 bash ~/PS2-RL/scripts/pi_compute_bench/pi_compute_bench.sh        # lambda 2, 5, 9 only (about a third of the time)
#
# Full run: roughly 25-30 min (serial ~15, 3 threads ~10). Send back the .tar.gz it prints at the end.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
export PS2RL=${PS2RL:-$(cd "$HERE/../.." && pwd)} PI_RECORDS=${PI_RECORDS:-$HOME/ps2rl_flights/cyl_online_650}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -d "$PS2RL/ps2rl/online" ] || { echo "PS2-RL not found at $PS2RL (set PS2RL=...)"; exit 1; }
[ -d "$PI_RECORDS/20261121_114756-G2_650_straight" ] || { echo "flight records not found at $PI_RECORDS"; exit 1; }
if pgrep -f "ps2rl_cyl_online|MicroXRCEAgent|bin/px4" > /dev/null; then
  echo "A bridge, an Agent or a PX4 SITL is running; stop it first so the timings are not shared with it."; exit 1
fi
OUT=$HOME/cyl_compute_bench_$(date +%Y%m%d_%H%M%S); mkdir -p "$OUT"
Q=${QUICK:+--quick}
info() {
  echo "== $1 $(date +%T)"; uname -a; python3 -c "import numba, numpy, sys; print('python', sys.version.split()[0], 'numba', numba.__version__, 'numpy', numpy.__version__)"
  command -v vcgencmd > /dev/null && { vcgencmd measure_temp; vcgencmd measure_clock arm; vcgencmd get_throttled; } || cat /sys/class/thermal/thermal_zone0/temp
  cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_governor 2> /dev/null || true
}
{ info start; } | tee "$OUT/system.txt"
echo "serial, CPU 3 ..."
NUMBA_NUM_THREADS=1 taskset -c 3 python3 "$HERE/run_grid.py" $Q --passes 1 --out "$OUT/serial.json" 2>&1 | tee "$OUT/serial.log"
{ info "after serial"; } | tee -a "$OUT/system.txt"
echo "3 threads, CPUs 0,1,3 ..."
NUMBA_NUM_THREADS=3 taskset -c 0,1,3 python3 "$HERE/run_grid.py" $Q --passes 1 --parallel --out "$OUT/par3.json" 2>&1 | tee "$OUT/par3.log"
{ info end; } | tee -a "$OUT/system.txt"
tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo; echo "Done. Send back: $OUT.tar.gz"
