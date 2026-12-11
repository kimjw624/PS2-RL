#!/usr/bin/env python
"""Check the escape family (``ps2rl.online.escape``, numba) against a separate numpy implementation written from the
module's docstring with ``ps2rl.online.model``'s functions: on random states near the cylinders, every row (each
variant x blend, and the committed continuation) must give the same verdicts (certified, failed, backup steps used,
braking end) and the same state after the first control period; the vehicle's command (OnlineFilter.command) must
equal the numpy backup at the same state.

    python scripts/check_cyl_escape.py [--backup checkpoints/cyl_online/td3_w128_seed0] [--states 300]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ps2rl.online.escape import EscapeConfig  # noqa: E402
from ps2rl.online.filter import FilterConfig, OnlineFilter  # noqa: E402
from ps2rl.online.model import (ABSENT, combine, load_backup, local_view, lqr_action, margin_parts, rvec,  # noqa: E402
                                anchor, step)


# ------------------------------------------------------------------ the numpy reference
def h_lowest(m, x, obst, a_e, delay):
    best, e_best = ABSENT, np.array([1.0, 0.0])
    for c in obst:
        if c[3] <= 0.5:
            continue
        rel = x[0:2] - c[0:2]
        R = np.sqrt(rel @ rel + 1e-12)
        e = rel / R
        s = max(-(e @ x[3:5]), 0.0)
        h = (R - c[2] - m.r_drone) - s * delay - s * s / (2.0 * a_e)
        if h < best:
            best, e_best = h, e
    return best, e_best


def reflex(m, esc, x, obst, d, speed, angle, t_off, t_on):
    h, e = h_lowest(m, x, obst, esc.a_evade, esc.delay)
    sig = float(np.clip((t_off - h) / (t_off - t_on), 0.0, 1.0))
    if sig <= 0.0:
        return np.zeros(4), 0.0
    ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    away = np.array([ca * e[0] - sa * e[1], sa * e[0] + ca * e[1]])
    q = anchor(m, x, d=d)[0:2]
    present = obst[:, 3] > 0.5
    dist = np.where(present, np.sqrt(np.sum((q - obst[:, 0:2]) ** 2, axis=1) + 1e-12) - obst[:, 2], ABSENT)
    j = int(np.argmin(dist))
    n_o = (q - obst[j, 0:2]) / np.sqrt(np.sum((q - obst[j, 0:2]) ** 2) + 1e-12) if present.any() else np.zeros(2)
    push = float(np.clip((esc.push_dist - (dist[j] - (m.rho_xy + m.r_drone))) / esc.push_dist, 0.0, 1.0))
    if esc.slide_along and push > 0.0 and away @ n_o < 0.0:
        away = away - (away @ n_o) * n_o
    want = away + 2.0 * push * n_o
    dirn = want / (np.linalg.norm(want) + 1e-6)
    z_ref = max(x[2], m.z_floor + esc.z_min_escape)
    v_des = np.array([speed * dirn[0], speed * dirn[1], 1.5 * (z_ref - x[2])])
    a = esc.k_vel * (v_des - x[3:6]) - d
    a_max = m.gravity * np.tan(np.radians(esc.tilt_max_deg))
    nxy = np.linalg.norm(a[0:2]) + 1e-9
    if nxy > a_max:
        a[0:2] *= a_max / nxy
    a_des = np.array([a[0], a[1], a[2] + m.gravity])
    qw, qx, qy, qz = x[6:10]
    Rm = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                   [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                   [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])
    zb = Rm[:, 2]
    zd = a_des / max(np.linalg.norm(a_des), 1e-6)
    w = esc.k_att * (Rm.T @ np.cross(zb, zd))
    w[2] -= esc.k_yaw * np.arctan2(Rm[1, 0], Rm[0, 0])
    return np.clip(np.concatenate([[a_des @ zb], w]), m.low, m.high), sig


def backup(m, actor, esc, v, x, view, obst, d, switch_extra):
    sw = combine(m, margin_parts(m, x, obst, d), switch_extra)[1] >= 0.0
    if v["learned"] and not sw:
        u = actor(x[None], view[None], rvec(x[None], d[None], m), d[None])[0]
    else:
        u = lqr_action(m, x, None, d)
    if v["reflex"]:
        ur, sig = reflex(m, esc, x, obst, d, v["speed"], v["angle"], v["t_off"], v["t_on"])
        if sig > 0.0:
            u = np.clip((1.0 - sig) * u + sig * ur, m.low, m.high)
    return u


def brake_clear(m, esc, x, obst, rd, h_min):
    v = x[3:5]
    p = x[0:2]
    sp = p + v * (esc.delay + np.linalg.norm(v) / (2.0 * esc.a_evade))
    L = sp - p
    for c in obst:
        if c[3] <= 0.5:
            continue
        t = 0.0 if L @ L <= 1e-12 else float(np.clip((c[0:2] - p) @ L / (L @ L), 0.0, 1.0))
        if np.linalg.norm(p + t * L - c[0:2]) - c[2] < rd:
            return False
        if np.linalg.norm(sp - c[0:2]) - c[2] < m.rho_xy + rd:
            return False
    return h_lowest(m, x, obst, esc.a_evade, esc.delay)[0] >= h_min


def rollout(m, actor, esc, v, x0, view, obst, d, lam, u_nom, extra, h_min, switch_extra, N, H):
    """(hit, fail, used, brake, x after the first control period)."""
    ub = backup(m, actor, esc, v, x0, view, obst, d, switch_extra)
    u = np.clip(lam * u_nom + (1.0 - lam) * ub, m.low, m.high)
    x, fail = x0.copy(), False
    for _ in range(H):
        x = step(m, x, u, d)
        s, b = combine(m, margin_parts(m, x, obst, d), extra)
        fail |= s < 0.0
    xP = x.copy()
    sig_ok = (not v["reflex"]) or reflex(m, esc, x, obst, d, v["speed"], v["angle"], v["t_off"], v["t_on"])[1] <= 0.0
    hit = (b >= 0.0) and not fail and sig_ok
    used, brake = 0, False
    if not (fail or hit):
        done = False
        for j in range(N):
            if j % H == 0:
                ub = backup(m, actor, esc, v, x, view, obst, d, switch_extra)
            x = step(m, x, ub, d)
            used += 1
            s, b = combine(m, margin_parts(m, x, obst, d), extra)
            if s < 0.0:
                fail, done = True, True
            elif b >= 0.0 and (j + 1) % H == 0:
                if (not v["reflex"]) or reflex(m, esc, x, obst, d, v["speed"], v["angle"], v["t_off"], v["t_on"])[1] <= 0.0:
                    hit, done = True, True
            if done:
                break
        if not done and v["reflex"] and esc.brake_terminal:
            if brake_clear(m, esc, x, obst, m.r_drone + extra, h_min):
                hit, brake = True, True
    return hit and not fail, fail, used, brake and hit and not fail, xP


# ------------------------------------------------------------------ the check
def random_states(rng, n, obst):
    x = np.zeros((n, 10))
    c = obst[rng.integers(0, len(obst), n)]
    ang = rng.uniform(0, 2 * np.pi, n)
    dist = c[:, 2] + rng.uniform(0.3, 2.8, n)
    x[:, 0] = c[:, 0] + dist * np.cos(ang)
    x[:, 1] = c[:, 1] + dist * np.sin(ang)
    x[:, 2] = rng.uniform(1.2, 1.8, n)
    x[:, 3:5] = rng.normal(0, 0.6, (n, 2))
    x[:, 5] = rng.normal(0, 0.15, n)
    rot = rng.normal(0, 0.06, (n, 3))
    q = np.concatenate([np.ones((n, 1)), 0.5 * rot], 1)
    x[:, 6:10] = q / np.linalg.norm(q, axis=1, keepdims=True)
    return x


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backup", default=str(ROOT / "checkpoints/cyl_online/td3_w128_seed0"))
    p.add_argument("--states", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    m, actor, _ = load_backup(a.backup)
    rng = np.random.default_rng(a.seed)
    esc_d = {"learned_alone": True, "escape_variants": [[1.0, 60.0], [1.0, -60.0], [0.8, 30.0, 1.5]]}
    cfg = FilterConfig(lambdas=(1.0, 0.5, 0.0), horizon=1.0, hold=2, backend="numba", escape=esc_d)
    f = OnlineFilter(m, actor, cfg)
    esc = f.esc
    variants = esc.variants()
    obst = np.array([[1.7, -0.1, 0.27, 1.0], [3.0, 1.2, 0.3, 1.0], [0.0, 0.0, 0.0, 0.0]])
    X = random_states(rng, a.states, obst[:2])
    U = np.clip(rng.uniform(m.low, m.high, (a.states, 4)) * 0.3 + 0.7 * m.u_hover, m.low, m.high)
    D = rng.normal(0, 0.2, (a.states, 3))
    goal = np.tile([[4.6, 0.0, 1.5]], (a.states, 1))
    O = np.broadcast_to(obst, (a.states,) + obst.shape).copy()
    f.reset(X, O, goal)
    f.committed["k"] = rng.integers(0, len(variants), a.states)              # a committed variant per state
    f.committed["view"] = local_view(m, X + rng.normal(0, 0.3, X.shape) * np.r_[1, 1, 0, 0, 0, 0, 0, 0, 0, 0], O, 5.0)
    # the kernel, through the filter (rows: C candidates + the committed continuation per state)
    captured = {}
    orig = f._rollouts_family

    def wrap(*args):
        out = orig(*args)
        captured["out"] = out
        captured["args"] = args
        return out

    f._rollouts_family = wrap
    f.decide(X, O, goal, U, D)
    hit, fail, used, X_P, b_P, _, brake = captured["out"]
    Xr, N, lam_r, _, R, rows_k, views, obs_r, d_r, extra, C, E = captured["args"]
    mism = 0
    counts = {"hit": 0, "fail": 0, "brake": 0, "rows": 0}
    for i in range(Xr.shape[0]):
        v = variants[int(rows_k[i])]
        h_min = esc.fresh_margin_h if (i % R) < C else 0.0
        rh, rf, ru, rb, rxP = rollout(m, actor, esc, v, Xr[i], views[i], obs_r[i], d_r[i], lam_r[i], U[i // R],
                                      extra[i], h_min, f.switch_extra, N, cfg.hold)
        ok = (rh == hit[i]) and (rf == fail[i]) and (ru == used[i]) and (rb == brake[i]) and np.allclose(rxP, X_P[i], atol=1e-9)
        if not ok:
            mism += 1
            if mism <= 5:
                print(f"row {i} ({v['label']}, lam {lam_r[i]}): kernel hit {hit[i]} fail {fail[i]} used {used[i]} brake "
                      f"{brake[i]} | numpy {rh} {rf} {ru} {rb}; |dxP| {np.abs(rxP - X_P[i]).max():.2e}")
        counts["rows"] += 1; counts["hit"] += int(rh); counts["fail"] += int(rf); counts["brake"] += int(rb)
    # the vehicle's command between decisions
    k = rng.integers(0, len(variants), a.states)
    views_c = local_view(m, X, O, 5.0)
    ub = f.family_action(X, views_c, O, k, D)
    cm = 0
    for i in range(a.states):
        ref = backup(m, actor, esc, variants[int(k[i])], X[i], views_c[i], O[i], D[i], f.switch_extra)
        cm += not np.allclose(ref, ub[i], atol=1e-9)
    print(f"variants: {[v['label'] for v in variants]}")
    print(f"rollout rows {counts['rows']}: certified {counts['hit']} (braking end {counts['brake']}), failed {counts['fail']}; "
          f"mismatches {mism}")
    print(f"commands {a.states}: mismatches {cm}")
    return int(mism > 0 or cm > 0)


if __name__ == "__main__":
    raise SystemExit(main())
