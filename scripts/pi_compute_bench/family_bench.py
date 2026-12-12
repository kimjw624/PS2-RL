"""Decision time of the behaviour-family filter (backup_family strike, PS2-RL branch feat/strike-online-family) on the
states of the 2026-11-21 flights (log 37 straight, log 39 planner), replayed in order, one vehicle, as onboard.

  python3 family_bench.py [--out family.json] [--passes 1]

For each configuration below, every controller step of both flights is decided with OnlineFilter.decide and timed:
the typical case (rollouts stop at a verdict) and the worst case (early_exit off: every rollout runs the whole 1 s
horizon). The flown configuration (learned w128 alone, lambda {1, 0}) is included as the reference, so the ratio
family / flown is measured on this machine directly.

Configurations (2026-12-12): the flown filter (reference), the Tarot family as flown in the laptop SITL on 12/12
(cyl_online_tarot650_family.yaml: deviation selection, escapes at +/-90 deg, ramp 0.15) and its fallback (the same
gentle family with ramp 0.25 only, 2 variants). Limits for flying the final family (worst case, per decision):
p99 <= 20 ms and max <= 30 ms; the whole control step (decision + observer + nominal + command) must stay inside the
40 ms control period, which the bridge test with the stand-in PX4 (runbook B3) measures.
"""
import argparse, json, os, sys, time
import numpy as np

os.environ.setdefault("PS2RL", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # this checkout
sys.path.insert(0, os.path.expanduser(os.environ["PS2RL"])); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_grid import load_flight, stats   # noqa: E402  (the flight records as the runtime saw them)
from ps2rl.online.filter import FilterConfig, OnlineFilter  # noqa: E402

GENTLE = {"escape_speed": 0.5, "k_att": 3.0, "tilt_max_deg": 8.0, "a_evade": 1.0}
FINAL = {**GENTLE, "lam_rise_max": 0.15, "select_by": "deviation", "prefer_committed_variant": True,
         "escape_variants": [[0.5, 90], [0.5, -90]], "lqr_alternative": False}      # cyl_online_tarot650_family.yaml
CONFIGS = {
    "flown l2": dict(lambdas=(1.0, 0.0)),                                          # the 11/21 filter (reference)
    "family ramp 0.25": dict(lambdas=(1.0, 0.0), escape={**GENTLE, "lam_rise_max": 0.25}),       # fallback
    "family final": dict(lambdas=(1.0, 0.0), escape=FINAL),                        # flown in the laptop SITL 12/12
}
LIMIT_P99, LIMIT_MAX = 20.0, 30.0                 # [ms] worst case per decision, for flying a family configuration


def replay(m, actor, kw, F, early_exit, passes):
    fc = FilterConfig(backups=("learned",), horizon=1.0, period=1, hold=2, early_exit=early_exit, **kw)
    best = None
    for _ in range(passes):
        f = OnlineFilter(m, actor, fc)
        X, U, D, O, goal = F["X"], F["U"], F["D"], F["O"], F["goal"]
        f.reset(X[0:1], O[0:1], goal)
        ms = []
        for i in range(len(X)):
            t0 = time.perf_counter()
            f.decide(X[i:i + 1], O[i:i + 1], goal, U[i:i + 1], D[i:i + 1])
            ms.append(1e3 * (time.perf_counter() - t0))
        ms = np.array(ms)
        best = ms if best is None else np.minimum(best, ms)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="family.json")
    ap.add_argument("--passes", type=int, default=1)
    a = ap.parse_args()
    flights = {k: load_flight(k) for k in ("37", "39")}
    rt = flights["37"]["rt"]
    m, actor = rt.m, rt.actor
    t0 = time.perf_counter()
    for kw in CONFIGS.values():                   # compile (or load from the numba cache) every kernel once
        replay(m, actor, kw, {k: (v[:3] if isinstance(v, np.ndarray) and v.ndim and k != "goal" else v)
                              for k, v in flights["37"].items()}, True, 1)
    print(f"compile / cache load {time.perf_counter() - t0:.1f} s", flush=True)
    res = {"machine": os.uname().nodename, "configs": []}
    for name, kw in CONFIGS.items():
        out = {"config": name, "filter": kw}
        for mode, ee in (("typical", True), ("worst", False)):
            ms = np.concatenate([replay(m, actor, kw, F, ee, a.passes) for F in flights.values()])
            out[f"{mode}_ms"] = stats(ms)
        res["configs"].append(out)
        w, t = out["worst_ms"], out["typical_ms"]
        verdict = ("reference" if name.startswith("flown") else
                   "PASS" if (w["p99"] <= LIMIT_P99 and w["max"] <= LIMIT_MAX) else "FAIL")
        out["verdict"] = verdict
        print(f"{name:18s} typical median {t['median']:6.2f} p99 {t['p99']:6.2f} max {t['max']:6.2f} | worst median "
              f"{w['median']:6.2f} p99 {w['p99']:6.2f} max {w['max']:6.2f} ms  -> {verdict} "
              f"(worst p99 <= {LIMIT_P99:g}, max <= {LIMIT_MAX:g} ms)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
