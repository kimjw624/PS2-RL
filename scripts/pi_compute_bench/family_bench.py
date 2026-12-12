"""Decision time of the behaviour-family filter (backup_family strike, PS2-RL branch feat/strike-online-family) on the
states of the 2026-11-21 flights (log 37 straight, log 39 planner), replayed in order, one vehicle, as onboard.

  python3 family_bench.py [--out family.json] [--passes 1] [--only most,middle,least]

For each configuration below, every controller step of both flights is decided with OnlineFilter.decide and timed:
the typical case (rollouts stop at a verdict) and the worst case (early_exit off: every rollout runs the whole 1 s
horizon). The flown configuration (learned w128 alone, lambda {1, 0}) is included as the reference, so the ratio
family / flown is measured on this machine directly.

Configurations (2026-12-12 evening, user: "test the three policies' computation times on the Pi, then use the one
that passes and has the most variants"): the flown filter (reference) and the three family tiers, in the order they
are preferred. All use the gentle reflex, deviation selection and escapes at +/-90 deg (3 variants); candidates =
blends x 3; each tier is one Tarot YAML in dual_stage_rl's bridge config/ (choose_family.py checks the YAML holds the
settings timed here; cruise does not change the cost):
  most    5 blends, blend fade over h 0-1 m, cruise 1.0   cyl_online_tarot650_family_most.yaml   (15 candidates)
  middle  3 blends, blend fade over h 0-1 m, cruise 1.0   cyl_online_tarot650_family.yaml        (9)
  least   2 blends, ramp 0.15 (no fade), cruise 0.5        cyl_online_tarot650_family_least.yaml  (6)
Limits for flying a tier (worst case, per decision): p99 <= 20 ms and max <= 30 ms; the whole control step (decision +
observer + nominal + command) must stay inside the 40 ms control period, which the bridge test with the stand-in PX4
(runbook B3, choose_family.py) measures.
"""
import argparse, json, os, sys, time
import numpy as np

os.environ.setdefault("PS2RL", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # this checkout
sys.path.insert(0, os.path.expanduser(os.environ["PS2RL"])); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_grid import load_flight, stats   # noqa: E402  (the flight records as the runtime saw them)
from ps2rl.online.filter import FilterConfig, OnlineFilter  # noqa: E402

GENTLE = {"escape_speed": 0.5, "k_att": 3.0, "tilt_max_deg": 8.0, "a_evade": 1.0}
DEV = {**GENTLE, "select_by": "deviation", "prefer_committed_variant": True,
       "escape_variants": [[0.5, 90], [0.5, -90]], "lqr_alternative": False}
FADE = {**DEV, "blend_h_on": 0.0, "blend_h_off": 1.0}
L2, L3, L5 = (1.0, 0.0), (1.0, 0.5, 0.0), (1.0, 0.75, 0.5, 0.25, 0.0)
# name -> filter settings (lambdas, escape) + "tier", "cruise", "yaml" (the bridge config that flies it), in the
# order the tiers are preferred
CONFIGS = {
    "flown l2": dict(lambdas=L2, yaml="cyl_online_tarot650.yaml"),                 # the 11/21 filter (reference)
    "most: fade 5x3": dict(tier="most", lambdas=L5, escape=FADE, cruise=1.0, yaml="cyl_online_tarot650_family_most.yaml"),
    "middle: fade 3x3": dict(tier="middle", lambdas=L3, escape=FADE, cruise=1.0, yaml="cyl_online_tarot650_family.yaml"),
    "least: 2x3 ramp": dict(tier="least", lambdas=L2, escape={**DEV, "lam_rise_max": 0.15}, cruise=0.5,
                            yaml="cyl_online_tarot650_family_least.yaml"),
}
TIERS = [kw["tier"] for kw in CONFIGS.values() if "tier" in kw]                    # most, middle, least
LIMIT_P99, LIMIT_MAX = 20.0, 30.0                 # [ms] worst case per decision, for flying a family tier


def filter_kw(kw):
    return {k: kw[k] for k in ("lambdas", "escape") if k in kw}


def replay(m, actor, kw, F, early_exit, passes):
    fc = FilterConfig(backups=("learned",), horizon=1.0, period=1, hold=2, early_exit=early_exit, **filter_kw(kw))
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
    ap.add_argument("--only", default="", help="comma-separated tiers (most,middle,least) besides the reference line")
    a = ap.parse_args()
    only = {t.strip() for t in a.only.split(",") if t.strip()}
    if only - set(TIERS):
        raise SystemExit(f"unknown tier(s) {sorted(only - set(TIERS))}; tiers: {TIERS}")
    configs = {k: v for k, v in CONFIGS.items() if "tier" not in v or not only or v["tier"] in only}
    flights = {k: load_flight(k) for k in ("37", "39")}
    rt = flights["37"]["rt"]
    m, actor = rt.m, rt.actor
    t0 = time.perf_counter()
    for kw in configs.values():                   # compile (or load from the numba cache) every kernel once
        replay(m, actor, kw, {k: (v[:3] if isinstance(v, np.ndarray) and v.ndim and k != "goal" else v)
                              for k, v in flights["37"].items()}, True, 1)
    print(f"compile / cache load {time.perf_counter() - t0:.1f} s", flush=True)
    res = {"machine": os.uname().nodename, "limits_ms": {"worst_p99": LIMIT_P99, "worst_max": LIMIT_MAX}, "configs": []}
    for name, kw in configs.items():
        out = {"config": name, "tier": kw.get("tier"), "yaml": kw.get("yaml"), "cruise": kw.get("cruise"),
               "candidates": len(kw["lambdas"]) * (3 if "tier" in kw else 1), "filter": filter_kw(kw)}
        for mode, ee in (("typical", True), ("worst", False)):
            ms = np.concatenate([replay(m, actor, kw, F, ee, a.passes) for F in flights.values()])
            out[f"{mode}_ms"] = stats(ms)
        res["configs"].append(out)
        w, t = out["worst_ms"], out["typical_ms"]
        verdict = ("reference" if "tier" not in kw else
                   "PASS" if (w["p99"] <= LIMIT_P99 and w["max"] <= LIMIT_MAX) else "FAIL")
        out["verdict"] = verdict
        print(f"{name:18s} typical median {t['median']:6.2f} p99 {t['p99']:6.2f} max {t['max']:6.2f} | worst median "
              f"{w['median']:6.2f} p99 {w['p99']:6.2f} max {w['max']:6.2f} ms  -> {verdict} "
              f"(worst p99 <= {LIMIT_P99:g}, max <= {LIMIT_MAX:g} ms)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
