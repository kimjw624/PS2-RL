"""Decision time of the online filter vs. the number of lambda values and of backup policies, on the states of the
2026-11-21 hardware flights (log 37 straight, log 39 planner), replayed in order through the filter.

  python3 run_grid.py [--parallel] [--out results.json] [--quick]

Each configuration replays every controller step of both flights (the filter keeps its committed plan and latch
across steps, as onboard) and times OnlineFilter.decide (typical case: rollouts stop at the base set or the safe-set
exit). A second pass times the worst case (early_exit off: every rollout runs the whole 1 s horizon with the
network evaluated at every command), the bound a deadline has to hold against. The flown configuration (lambda
{1, 0}, backup td3_w128) is also checked against the onboard decisions, and its per-step times against the Pi's.
"""
import argparse, csv, json, os, sys, time
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # PS2-RL (scripts/pi_compute_bench/..)
sys.path.insert(0, os.path.expanduser(os.environ.get("PS2RL", _REPO))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ps2rl.deploy.cyl_online_runtime import CylOnlineRuntime, CylOnlineRuntimeConfig
from ps2rl.online.model import load_backup, surface_distance
from ps2rl.online.filter import MODES
from multinet import MultiNetFilter

PI = os.path.expanduser(os.environ.get("PI_RECORDS", "~/ps2rl_flights/cyl_online_650"))
PS2 = os.path.expanduser(os.environ.get("PS2RL", _REPO))
FLIGHTS = {
    "37": ("20261121_114756-G2_650_straight", "1.7,-0.1,0.27", "3.7,0", "straight"),
    "39": ("20261121_121953-S_650_planner", "1.5,-0.3,0.3;3.0,-1.0,0.3", "4.6,-1.0", "planner"),
}
LAMBDAS = {2: (1.0, 0.0), 3: (1.0, 0.5, 0.0), 5: (1.0, 0.75, 0.5, 0.25, 0.0), 9: tuple(np.linspace(1, 0, 9)),
           17: tuple(np.linspace(1, 0, 17))}


def load_flight(key):
    folder, obstacles, goal, nominal = FLIGHTS[key]
    cfg = CylOnlineRuntimeConfig(course="S1", obstacles=obstacles, goal=goal, nominal=nominal, control_period=0.04)
    rt = CylOnlineRuntime(cfg, ps2rl_path=PS2)
    rows = [r for r in csv.DictReader(open(f"{PI}/{folder}/flight.csv")) if r["mode"]]
    g = lambda ks: np.array([[float(r[k]) for k in ks] for r in rows])
    X = g(("px", "py", "pz", "vx", "vy", "vz", "qw", "qx", "qy", "qz"))
    U = g(("a_nom", "wx_nom", "wy_nom", "wz_nom"))
    D = g(("dhat_x", "dhat_y", "dhat_z"))
    known = np.zeros(rt.obst.shape[0], bool)
    O = []
    for x in X:                                              # the known set as the runtime grows it
        known |= surface_distance(x[None, 0:2], rt.obst[None])[0] <= rt.cfg.sensing_range
        o = rt.obst.copy(); o[:, 3] = known
        O.append(o)
    return {"rt": rt, "X": X, "U": U, "D": D, "O": np.array(O), "goal": rt.goal[None],
            "pi_ms": g(("decide_ms",))[:, 0], "pi_mode": [r["mode"] for r in rows], "pi_lam": g(("lam",))[:, 0]}


def replay(f, F, every=1, passes=1):
    """Times decide() at every `every`-th step (all steps are decided, to keep the filter's state as onboard). With
    several passes each step keeps its fastest time (the work; this machine's scheduling noise removed). Returns
    (total ms, kernel ms, modes, lams, ncert, steps)."""
    X, U, D, O, goal = F["X"], F["U"], F["D"], F["O"], F["goal"]
    best_t = best_k = None
    for _ in range(passes):
        f.reset(X[0:1], O[0:1], goal)
        if hasattr(f, "kernel_ms"):
            f.kernel_ms.clear()
        ms, modes, lams, ncert, steps = [], [], [], [], []
        for i in range(len(X)):
            t0 = time.perf_counter()
            p = f.decide(X[i:i + 1], O[i:i + 1], goal, U[i:i + 1], D[i:i + 1])
            ms.append(1e3 * (time.perf_counter() - t0))
            modes.append(MODES[int(p.mode[0])]); lams.append(0.0 if p.held[0] else float(p.lam[0]))
            ncert.append(int(p.stats["n_cert"][0])); steps.append(int(p.stats["steps"]))
        ms = np.array(ms); km = np.array(getattr(f, "kernel_ms", [0.0] * len(ms)))
        best_t = ms if best_t is None else np.minimum(best_t, ms)
        best_k = km if best_k is None else np.minimum(best_k, km)
    sel = slice(None, None, every)
    return best_t[sel], best_k[sel], modes, np.array(lams), np.array(ncert), np.array(steps)


def stats(a):
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "max": float(a.max()), "mean": float(a.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", action="store_true")
    ap.add_argument("--out", default="results_serial.json")
    ap.add_argument("--quick", action="store_true", help="lambda 2, 5, 9 only; worst case on every 8th step")
    ap.add_argument("--lambdas", default="", help="comma list of lambda counts (2,3,5,9,17)")
    ap.add_argument("--families", default="", help="comma list of family numbers 1-6 (default all available)")
    ap.add_argument("--passes", type=int, default=2, help="timing passes per configuration (fastest kept)")
    a = ap.parse_args()
    nets = {}
    for n in ("w128", "w64", "w32"):
        try:
            nets[n] = load_backup(f"{PS2}/checkpoints/cyl_online/td3_{n}_seed0")[1]
        except Exception as e:
            print(f"backup td3_{n}_seed0 not found ({e}); families with it are skipped")
    fam_all = [
        ("w128 (flown)", ["w128"]), ("w128 + LQR", ["w128", None]), ("w128, w64, w32 + LQR", ["w128", "w64", "w32", None]),
        ("2 x w128", ["w128"] * 2), ("4 x w128", ["w128"] * 4), ("8 x w128", ["w128"] * 8)]
    pick = [int(v) for v in a.families.split(",") if v] or list(range(1, 7))
    families = {name: [nets[n] if n else None for n in names] for i, (name, names) in enumerate(fam_all, 1)
                if i in pick and all(n is None or n in nets for n in names)}
    lam_counts = tuple(int(v) for v in a.lambdas.split(",") if v) or ((2, 5, 9) if a.quick else (2, 3, 5, 9, 17))
    flights = {k: load_flight(k) for k in FLIGHTS}
    m = flights["37"]["rt"].m
    # warm-up (compile) both kernels
    for par in (False, True):
        w = MultiNetFilter(m, [nets["w128"], None], LAMBDAS[2], parallel=par, hold=2)
        replay(w, {k: v[:5] if isinstance(v, np.ndarray) and v.ndim and k != "goal" else v for k, v in flights["37"].items()})
    res = {"machine": os.uname().nodename, "parallel": a.parallel, "threads": int(os.environ.get("NUMBA_NUM_THREADS", 0) or 0),
           "configs": []}
    # check: the flown configuration reproduces the onboard decisions
    for k, F in flights.items():
        f = MultiNetFilter(m, [nets["w128"]], LAMBDAS[2], parallel=a.parallel, hold=2)
        ms, _, modes, lams, ncert, steps = replay(f, F)
        same = float(np.mean([x == y for x, y in zip(modes, F["pi_mode"])]))
        ratio = F["pi_ms"] / ms
        res.setdefault("flown_check", {})[k] = {"mode_match": same, "local_ms": stats(ms), "pi_ms": stats(F["pi_ms"]),
                                               "pi_over_local": stats(ratio)}
        print(f"flown config, log {k}: modes match {same:.3f}; local {np.median(ms):.2f} ms, Pi {np.median(F['pi_ms']):.2f} ms, "
              f"ratio median {np.median(ratio):.2f} (p5 {np.percentile(ratio, 5):.2f}, p95 {np.percentile(ratio, 95):.2f})", flush=True)
    for fam, actors in families.items():
        for nl in lam_counts:
            rows = nl * len(actors) + 1
            out = {"family": fam, "n_backups": len(actors), "n_lambda": nl, "rows": rows}
            typ, worst, typk, worstk = [], [], [], []
            for k, F in flights.items():
                f = MultiNetFilter(m, actors, LAMBDAS[nl], parallel=a.parallel, hold=2)
                ms, km, modes, lams, ncert, steps = replay(f, F, passes=a.passes)
                typ.append(ms); typk.append(km)
                out[f"modes_{k}"] = {md: modes.count(md) for md in MODES}
                out[f"lam_mean_{k}"] = float(lams.mean())
                out[f"switches_{k}"] = int(np.sum(np.abs(np.diff(lams)) > 1e-9))
                fw = MultiNetFilter(m, actors, LAMBDAS[nl], parallel=a.parallel, hold=2, early_exit=False)
                ws, wk, *_ = replay(fw, F, every=4 if not a.quick else 8, passes=a.passes)
                worst.append(ws); worstk.append(wk)
            T, Kt, W, Kw = (np.concatenate(v) for v in (typ, typk, worst, worstk))
            out["typical_ms"] = stats(T); out["worst_ms"] = stats(W)
            out["typical_kernel_ms"] = stats(Kt); out["typical_overhead_ms"] = stats(T - Kt)
            out["worst_kernel_ms"] = stats(Kw); out["worst_overhead_ms"] = stats(W - Kw)
            res["configs"].append(out)
            print(f"{fam:22s} lambda {nl:2d} rows {rows:4d}: typical median {out['typical_ms']['median']:7.2f} "
                  f"p99 {out['typical_ms']['p99']:7.2f} max {out['typical_ms']['max']:7.2f} | worst median "
                  f"{out['worst_ms']['median']:7.2f} max {out['worst_ms']['max']:7.2f} ms | "
                  f"modes37 {out['modes_37']} sw37 {out['switches_37']} modes39 {out['modes_39']}", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
