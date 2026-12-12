#!/usr/bin/env python
"""Compare the last few obstacle-only flights (SITL, hardware or rehearsal): numpy and matplotlib only.

    python3 scripts/plot_cyl_runs.py                       # the 3 newest flights under the default records folder
    python3 scripts/plot_cyl_runs.py -n 4                  # the 4 newest
    python3 scripts/plot_cyl_runs.py -n 3 --match sitl_S   # the 3 newest whose label contains "sitl_S"
    python3 scripts/plot_cyl_runs.py FLIGHT_A FLIGHT_B     # these flight folders
    python3 scripts/plot_cyl_runs.py --root ~/px4-ros-docker/ws_shared/experiments/cyl_online -n 3

Records folder: --root, else ~/ws_shared/experiments/cyl_online (inside the container), else
~/px4-ros-docker/ws_shared/experiments/cyl_online (the laptop host). Each flight is a folder <time>-<label>/ with
flight.csv, summary.json and bridge_params.json.

Prints one line per flight (time to the goal, blend changes per second, cuts = falls of the blend from >= 0.5 to
< 0.5, path length, minimum clearance, tilt, speed) and writes runs_<newest flight>.png into the records folder (or
--out): the paths from above with the cylinders, speed and tilt over time, and the blend lam of each flight.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6", "#c2185b", "#6b6a66"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
ROOTS = ("~/ws_shared/experiments/cyl_online", "~/px4-ros-docker/ws_shared/experiments/cyl_online")


def load(folder: Path) -> dict:
    rows = [r for r in csv.DictReader(open(folder / "flight.csv", encoding="utf-8"))
            if r["phase"] == "POLICY" and r["t_policy"]]
    if not rows:
        raise ValueError("no controller phase in flight.csv")
    col = lambda k: np.array([float(r[k]) if r.get(k) not in (None, "") else np.nan for r in rows])  # noqa: E731
    d = {k: col(k) for k in ("t_policy", "px", "py", "vx", "vy", "qx", "qy", "lam", "clearance")}
    d["t"] = d["t_policy"] - d["t_policy"][0]
    d["tilt"] = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (d["qx"] ** 2 + d["qy"] ** 2), -1.0, 1.0)))
    d["speed"] = np.hypot(d["vx"], d["vy"])
    d["summary"] = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    bp = folder / "bridge_params.json"
    d["params"] = json.loads(bp.read_text()).get("parameters", {}) if bp.exists() else {}
    d["name"] = folder.name
    d["label"] = folder.name.split("-", 1)[1] if "-" in folder.name else folder.name
    return d


def settings(p: dict) -> str:
    """A short line with what differs between family flights: cruise, blends and the escape options."""
    out = []
    if "nominal" in p:
        out.append(str(p["nominal"]))
    if "cruise" in p:
        out.append(f"cruise {float(p['cruise']):g}")
    if "blends" in p:
        out.append(f"{int(p['blends'])} blends")
    if p.get("backup_family", "flown") != "strike":
        out.append("flown filter")
        return ", ".join(out)
    try:
        e = json.loads(p.get("escape") or "{}")
    except (TypeError, ValueError):
        e = {}
    if "escape_speed" in e:
        out.append(f"escape {e['escape_speed']:g}")
    if e.get("blend_h_off", 0) > 0:
        out.append(f"fade {e.get('blend_h_on', 0):g}-{e['blend_h_off']:g} m")
    if e.get("lam_rise_max", 0) > 0:
        out.append(f"ramp {e['lam_rise_max']:g}")
    if e.get("select_by") == "deviation":
        out.append("deviation")
    return ", ".join(out)


def metrics(d: dict, goal) -> dict:
    t, lam = d["t"], d["lam"]
    dur = max(float(t[-1]), 1e-6)
    c = d["summary"].get("controller", {})
    xy = np.c_[d["px"], d["py"]]
    away = np.hypot(*(xy - np.asarray(goal[0:2])).T) > 1.0 if goal is not None else np.ones(len(t), bool)
    cruise = (t > 2.0) & away                            # speed spread while cruising (not the start or the arrival)
    return {"goal_s": c.get("goal_entered_s"),
            "lam_changes_per_s": float(np.nansum(np.abs(np.diff(lam))) / dur),
            "cuts": int(np.sum((lam[:-1] >= 0.5) & (lam[1:] < 0.5))),
            "path_m": float(np.nansum(np.linalg.norm(np.diff(xy, axis=0), axis=1))),
            "clear_min": float(np.nanmin(d["clearance"])),
            "tilt_max": float(np.nanmax(d["tilt"])),
            "speed_max": float(np.nanmax(d["speed"])),
            "speed_sd": float(np.nanstd(d["speed"][cruise])) if cruise.sum() > 5 else float("nan")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flights", nargs="*", help="flight folders (default: the newest under the records folder)")
    ap.add_argument("-n", type=int, default=3, help="how many of the newest flights (default 3)")
    ap.add_argument("--match", default="", help="only flights whose folder name contains this text")
    ap.add_argument("--root", default="", help="records folder (default: see above)")
    ap.add_argument("--out", default="", help="figure file (default: <records folder>/runs_<newest flight>.png)")
    a = ap.parse_args(argv)

    if a.flights:
        folders = [Path(f).expanduser().resolve() for f in a.flights]
        root = folders[-1].parent
    else:
        roots = [Path(a.root).expanduser()] if a.root else [Path(r).expanduser() for r in ROOTS]
        root = next((r for r in roots if r.is_dir()), None)
        if root is None:
            raise SystemExit("no records folder: give --root or flight folders (tried " + ", ".join(map(str, roots)) + ")")
        folders = sorted(q for q in root.iterdir() if (q / "flight.csv").exists() and a.match in q.name)
        if not folders:
            raise SystemExit(f"no flight under {root}" + (f" matching {a.match!r}" if a.match else ""))
        folders = folders[-a.n:]
    fl = []
    for f in folders:
        try:
            fl.append(load(f))
        except (OSError, ValueError, KeyError) as err:
            print(f"skipped {f.name}: {err}")
    if not fl:
        raise SystemExit("nothing to plot")

    course = next((d["summary"]["course"] for d in fl if d["summary"].get("course")), {})
    cyl = np.asarray(course.get("cylinders_xyr", []), dtype=float).reshape(-1, 3)
    goal = np.asarray(course["goal"], float) if course.get("goal") else None
    r_d = float(course.get("r_drone", 0.35))
    other = {d["name"] for d in fl if d["summary"].get("course", {}).get("cylinders_xyr", course.get("cylinders_xyr"))
             != course.get("cylinders_xyr")}

    print(f"{'flight':34s} {'goal s':>7s} {'λ chg/s':>8s} {'cuts':>5s} {'path m':>7s} {'clear m':>8s} {'tilt°':>6s} "
          f"{'v max':>6s} {'v sd':>6s}  outcome / settings")
    ms = []
    for d in fl:
        m = metrics(d, goal)
        ms.append(m)
        g = f"{m['goal_s']:.2f}" if m["goal_s"] else "-"
        print(f"{d['name'][:34]:34s} {g:>7s} {m['lam_changes_per_s']:8.2f} {m['cuts']:5d} {m['path_m']:7.2f} "
              f"{m['clear_min']:+8.2f} {m['tilt_max']:6.1f} {m['speed_max']:6.2f} {m['speed_sd']:6.3f}  "
              f"{d['summary'].get('outcome', '?')}")
        print(f"{'':34s} {settings(d['params'])}")
    if other:
        print("note: other cylinders in", ", ".join(sorted(other)), "- the top view shows those of the first flight")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False})
    n = len(fl)
    fig = plt.figure(figsize=(13.0, 4.6 + 0.75 * n))
    gs = fig.add_gridspec(2 + n, 2, width_ratios=[1.05, 1.0], height_ratios=[1.3, 1.0] + [0.62] * n,
                          hspace=0.75, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    for c in cyl:
        ax.add_patch(Circle(c[0:2], c[2], color="#9a9893", zorder=3))
        ax.add_patch(Circle(c[0:2], c[2] + r_d, fill=False, ls=":", lw=0.9, color=INK2, zorder=3))
    if goal is not None:
        ax.plot([goal[0]], [goal[1]], marker="*", color=INK, ms=11, ls="none", zorder=6)
        ax.add_patch(Circle(goal[0:2], float(course.get("goal_radius", 0.5)), fill=False, ls="--", lw=0.8, color=INK, zorder=3))
    ax.plot([0.0], [0.0], marker="o", color=INK, ms=4, ls="none", zorder=6)
    for i, (d, m) in enumerate(zip(fl, ms)):
        g = f"{m['goal_s']:.1f} s" if m["goal_s"] else "no goal"
        ax.plot(d["px"], d["py"], lw=1.7, color=COLORS[i % len(COLORS)], zorder=4,
                label=f"{d['label']} ({g}, {m['cuts']} cuts)")
    xs = np.concatenate([d["px"] for d in fl] + [cyl[:, 0] - cyl[:, 2] - r_d, cyl[:, 0] + cyl[:, 2] + r_d, [0.0]]
                        + ([[goal[0] - 0.5, goal[0] + 0.5]] if goal is not None else []))
    ys = np.concatenate([d["py"] for d in fl] + [cyl[:, 1] - cyl[:, 2] - r_d, cyl[:, 1] + cyl[:, 2] + r_d, [0.0]]
                        + ([[goal[1] - 0.5, goal[1] + 0.5]] if goal is not None else []))
    ax.set_xlim(np.nanmin(xs) - 0.4, np.nanmax(xs) + 0.4)
    ax.set_ylim(np.nanmin(ys) - 0.4, np.nanmax(ys) + 0.9)          # room for the legend above the paths
    ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.6)
    ax.set_xlabel("x east of the take-off point [m]")
    ax.set_ylabel("y north [m]")
    ax.set_title("Paths from above (dotted: cylinder + drone radius; dashed: goal circle)", loc="left")
    ax.legend(fontsize=7.5, loc="best", frameon=False)

    a_v = fig.add_subplot(gs[0, 1])
    a_t = fig.add_subplot(gs[1, 1], sharex=a_v)
    a_l = [fig.add_subplot(gs[2 + i, 1], sharex=a_v) for i in range(n)]
    for i, d in enumerate(fl):
        col = COLORS[i % len(COLORS)]
        a_v.plot(d["t"], d["speed"], lw=1.1, color=col)
        a_t.plot(d["t"], d["tilt"], lw=1.0, color=col)
        a_l[i].step(d["t"], d["lam"], where="post", lw=0.9, color=col)
        a_l[i].set_ylim(-0.1, 1.1)
        a_l[i].set_yticks([0, 0.5, 1])
        a_l[i].set_title(f"blend λ, {d['label']}: {ms[i]['lam_changes_per_s']:.2f} changes/s", loc="left", fontsize=8, pad=2)
    a_v.set_title("horizontal speed [m/s]", loc="left")
    a_t.set_title("tilt [deg]", loc="left")
    for x in [a_v, a_t] + a_l:
        x.grid(color=GRID, lw=0.6)
    for x in [a_v, a_t] + a_l[:-1]:
        plt.setp(x.get_xticklabels(), visible=False)
    a_l[-1].set_xlabel("time since the hand-over [s]")

    out = Path(a.out).expanduser() if a.out else root / f"runs_{fl[-1]['name']}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"figure: {out}")


if __name__ == "__main__":
    main()
