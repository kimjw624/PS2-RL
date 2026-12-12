"""Choose the family tier to fly on this Pi (runbook B in one go). User, 2026-12-12: "test the three policies'
computation times on the Raspberry Pi, then use the one that passes and has the most variants." The tiers, in the order
they are preferred (family_bench.CONFIGS; candidates = blends x the 3 variants):
  most    5 blends, blend fade, cruise 1.0   cyl_online_tarot650_family_most.yaml   (15 candidates)
  middle  3 blends, blend fade, cruise 1.0   cyl_online_tarot650_family.yaml        (9)
  least   2 blends, ramp 0.15, cruise 0.5    cyl_online_tarot650_family_least.yaml  (6)
Run through choose_family.sh, with ROS 2 and ~/ros2_px4_ws sourced and nothing else running (no bridge, Agent, PX4).

  python3 choose_family.py [--skip_b1] [--tiers most,middle,least] [--out DIR]
  env, for rehearsal on a machine without CPUs 2-3 only: BENCH_CPU (default 3), FAKE_CPU (1),
  B3_EXTRA ("worker_cpu:=1 bridge_cpu:=0")

A tier is flyable when all pass:
  B1  correct code: check_cyl_escape.py --states 100 and check_cyl_smoothing.py, every line "mismatches 0" (once);
  B2  decision time (family_bench.py on CPU 3, the 11/21 states, worst case): p99 <= 20 ms and max <= 30 ms;
  B3  the whole control step through the real bridge against the stand-in PX4 (tools/bench_fake.py, the tier's YAML,
      the two-cylinder layout of runbook D, worker on CPU 3 and bridge on CPU 2 as in flight): goal reached,
      steps >= 99 % of expected, whole step max < 40 ms and p95 <= 30 ms, PX4 command gap p95 <= 50 ms, no failsafe.
Before timing, each tier's YAML is checked to hold the settings family_bench times (blends, escape, backup, horizon,
cruise). Prints the table, the chosen tier and its runbook-D launch line; writes DIR/choice.txt and DIR/choice.json.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PS2RL = Path(os.path.expanduser(os.environ.get("PS2RL", str(HERE.parents[1]))))
DSRL = Path(os.path.expanduser(os.environ.get("DSRL", "~/dual_stage_rl")))
BRIDGE = DSRL / "SITL_src" / "ps2rl_px4_bridge"
sys.path.insert(0, str(PS2RL)); sys.path.insert(0, str(HERE))
COURSE = ["obstacles:=1.5,-0.3,0.3;3.0,-1.0,0.3", "goal:=4.6,-1.0"]          # the D course (11/21 two-cylinder layout)
STEP_MAX, STEP_P95, GAP_P95, STEPS_MIN = 40.0, 30.0, 50.0, 0.99
BENCH_CPU, FAKE_CPU = os.environ.get("BENCH_CPU", "3"), os.environ.get("FAKE_CPU", "1")
B3_EXTRA = os.environ.get("B3_EXTRA", "").split()                            # rehearsal on another machine only
W128 = "td3_w128_seed0"


def sh(cmd, log, cwd=None, timeout=None):
    """Run a command, save its output to the log and show its end; returns (exit code, output)."""
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    Path(log).write_text(p.stdout)
    print(p.stdout[-2000:], flush=True)
    return p.returncode, p.stdout


def yaml_settings(name):
    import yaml
    from ps2rl.deploy.cyl_online_runtime import LAMBDA_SETS
    d = yaml.safe_load(open(BRIDGE / "config" / name))
    p = next(iter(d.values()))["ros__parameters"]
    return {"backup_family": p.get("backup_family", "flown"), "lambdas": tuple(LAMBDA_SETS[int(p["blends"])]),
            "escape": json.loads(p["escape"]) if p.get("escape") else None, "backup": p["backup"],
            "horizon": float(p.get("horizon", 1.0)), "cruise": float(p.get("cruise", 1.0)), "nominal": p.get("nominal")}


def check_yaml(kw):
    """The tier's bridge YAML must hold what family_bench times and what flew in SITL."""
    y = yaml_settings(kw["yaml"])
    bad = []
    if y["backup_family"] != "strike":
        bad.append(f"backup_family {y['backup_family']}")
    if tuple(y["lambdas"]) != tuple(kw["lambdas"]):
        bad.append(f"blends {y['lambdas']} vs {kw['lambdas']}")
    if (y["escape"] or {}) != (kw.get("escape") or {}):
        bad.append(f"escape {y['escape']} vs {kw.get('escape')}")
    if Path(y["backup"]).name != W128:
        bad.append(f"backup {y['backup']}")
    if abs(y["horizon"] - 1.0) > 1e-9:
        bad.append(f"horizon {y['horizon']}")
    if abs(y["cruise"] - float(kw["cruise"])) > 1e-9:
        bad.append(f"cruise {y['cruise']} vs {kw['cruise']}")
    if y["nominal"] != "straight":
        bad.append(f"nominal {y['nominal']}")
    return bad, y


def b3(label, yaml_name, out, extra=()):
    """The bridge with the stand-in PX4; returns (pass, numbers)."""
    rdir = Path("/tmp/bench_fake") / label
    code, _ = sh([sys.executable, "tools/bench_fake.py", "--ps2rl_path", str(PS2RL), "--config", f"config/{yaml_name}",
                  "--fake_cpu", FAKE_CPU, "--timeout", "200", "--label", label, "--", *extra, *B3_EXTRA],
                 out / f"b3_{label}.log", cwd=BRIDGE, timeout=400)
    r = {"label": label, "exit": code}
    try:
        bench = json.loads((rdir / "bench.json").read_text())
        summ = json.loads(next((rdir / "flights").glob("*/summary.json")).read_text())["controller"]
    except (OSError, StopIteration, ValueError) as e:
        r["error"] = f"no bench report: {e}"
        r["pass"] = False
        return False, r
    m = re.search(r"p95\s+([\d.]+)", bench.get("px4_rate_gap_ms") or "")        # "40.0 / p95 41.5 / max 50.0"
    r.update(goal_s=summ.get("goal_entered_s"), steps=summ.get("steps"), expected=summ.get("expected_steps"),
             decide_ms=summ.get("decide_ms"), step_ms=summ.get("latency_ms"), gap_p95=float(m.group(1)) if m else None,
             failsafe=bench.get("px4_failsafe"), tilt_max=summ.get("max_tilt_deg"), clearance=summ.get("min_clearance_m"))
    st = r["step_ms"] or {}
    why = []
    if r["goal_s"] is None:
        why.append("goal not reached")
    if not (r["expected"] and r["steps"] is not None and r["steps"] >= STEPS_MIN * r["expected"]):
        why.append(f"steps {r['steps']}/{r['expected']}")
    if not st.get("max", 1e9) < STEP_MAX:
        why.append(f"step max {st.get('max')} ms")
    if not st.get("p95", 1e9) <= STEP_P95:
        why.append(f"step p95 {st.get('p95')} ms")
    if r["gap_p95"] is None or r["gap_p95"] > GAP_P95:
        why.append(f"command gap p95 {r['gap_p95']} ms")
    if r["failsafe"]:
        why.append("PX4 failsafe")
    r["fail_reasons"] = why
    r["pass"] = not why
    return not why, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_b1", action="store_true")
    ap.add_argument("--tiers", default="", help="comma-separated subset of most,middle,least (default all)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = Path(a.out or os.path.expanduser(f"~/cyl_family_choice_{time.strftime('%Y%m%d_%H%M%S')}"))
    out.mkdir(parents=True, exist_ok=True)
    import family_bench as fb
    by_tier = {kw["tier"]: (name, kw) for name, kw in fb.CONFIGS.items() if "tier" in kw}      # in preference order
    want = [t.strip() for t in a.tiers.split(",") if t.strip()] or list(by_tier)
    if set(want) - set(by_tier):
        raise SystemExit(f"unknown tier(s) {sorted(set(want) - set(by_tier))}; tiers: {list(by_tier)}")
    tiers = [t for t in by_tier if t in want]
    res = {"machine": os.uname().nodename, "time": time.strftime("%F %T"), "ps2rl": str(PS2RL), "bridge": str(BRIDGE),
           "tiers": {}}
    for t in tiers:
        name, kw = by_tier[t]
        bad, y = check_yaml(kw)
        res["tiers"][t] = {"bench_line": name, "yaml": kw["yaml"], "candidates": len(kw["lambdas"]) * 3, "settings": y,
                           "yaml_ok": not bad, "yaml_problems": bad}
        print(f"tier {t}: {kw['yaml']}: {'settings match the bench' if not bad else 'MISMATCH ' + '; '.join(bad)}", flush=True)
    if any(not res["tiers"][t]["yaml_ok"] for t in tiers):
        raise SystemExit("a tier's YAML does not hold the settings the bench times: pull both repos and rebuild the bridge")

    # B1: the code is right (once, for all tiers)
    b1 = None
    if not a.skip_b1:
        b1 = True
        for cmd, log in (([sys.executable, "scripts/check_cyl_escape.py", "--states", "100"], "b1_escape.log"),
                         ([sys.executable, "scripts/check_cyl_smoothing.py"], "b1_smoothing.log")):
            code, txt = sh(["taskset", "-c", BENCH_CPU, *cmd], out / log, cwd=PS2RL, timeout=1800)
            lines = [ln for ln in txt.splitlines() if "mismatches" in ln]
            b1 = b1 and code == 0 and bool(lines) and all(re.search(r"mismatches 0\b", ln) for ln in lines)
    res["b1_pass"] = b1

    # B2: decision time on the worker's core
    sh(["taskset", "-c", BENCH_CPU, sys.executable, str(HERE / "family_bench.py"), "--out", str(out / "family.json"),
        "--only", ",".join(tiers)], out / "b2_family_bench.log", timeout=7200)
    try:
        b2 = {c["tier"]: c for c in json.loads((out / "family.json").read_text())["configs"] if c.get("tier")}
    except (OSError, ValueError):
        b2 = {}

    # B3: the whole control step through the real bridge, every tier (and the 11/21 filter for reference)
    b3res = {t: b3(f"pi_{t}", res["tiers"][t]["yaml"], out, COURSE) for t in tiers}
    b3res["flown"] = b3("pi_flown", "cyl_online_tarot650.yaml", out,
                        ["obstacles:=1.7,-0.1,0.27", "goal:=3.7,0", "nominal:=planner"])

    choice = None
    lines = ["tier    cand  B1    B2 worst p99 / max [ms]   B3 step p95 / max [ms], goal [s]   result"]
    for t in tiers:
        w = (b2.get(t) or {}).get("worst_ms", {})
        p2 = (b2.get(t) or {}).get("verdict") == "PASS"
        p3, r3 = b3res[t]
        st = r3.get("step_ms") or {}
        ok = (b1 is not False) and p2 and p3
        if ok and choice is None:
            choice = t
        res["tiers"][t].update(b2=b2.get(t), b3=r3, pass_all=ok)
        lines.append(f"{t:7s} {res['tiers'][t]['candidates']:4d}  {'-' if b1 is None else 'PASS' if b1 else 'FAIL':5s} "
                     f"{'PASS' if p2 else 'FAIL'} {w.get('p99', float('nan')):6.1f} / {w.get('max', float('nan')):6.1f}      "
                     f"{'PASS' if p3 else 'FAIL'} {st.get('p95', float('nan')):5.1f} / {st.get('max', float('nan')):5.1f}, "
                     f"{r3.get('goal_s') or float('nan'):5.2f}        {'PASS' if ok else 'fail'}"
                     + ("" if p3 else "   (B3: " + "; ".join(r3.get("fail_reasons") or [r3.get("error", "?")]) + ")"))
    res["b3_flown_reference"] = b3res["flown"][1]
    res["choice"] = choice
    if choice:
        y = res["tiers"][choice]["yaml"]
        flight = ("CFGF=$(ros2 pkg prefix ps2rl_px4_bridge)/share/ps2rl_px4_bridge/config/" + y + "\n"
                  "ros2 launch ps2rl_px4_bridge ps2rl_cyl_online.launch.py config:=$CFGF "
                  "obstacles:=\"1.5,-0.3,0.3;3.0,-1.0,0.3\" goal:=4.6,-1.0 label:=D1_S_650_family_" + choice)
        verdict = (f"FLY tier \"{choice}\" ({res['tiers'][choice]['candidates']} candidates, {y}): the tier with the most "
                   f"candidates that passed B1-B3. Runbook D:\n{flight}")
    else:
        verdict = ("NO family tier passes on this Pi: do not fly the family as it stands (the user decides: skip it, or "
                   "find a cheaper policy). Send back the archive.")
    res["verdict"] = verdict
    text = "\n".join(lines) + "\n\n" + verdict + "\n"
    (out / "choice.txt").write_text(text)
    json.dump(res, open(out / "choice.json", "w"), indent=1, default=str)
    print("\n" + "=" * 100 + "\n" + text + f"\nrecords: {out}", flush=True)


if __name__ == "__main__":
    main()
