"""Check the online filter's smoothing options (STRIKE's blend ramp and escape latch, ps2rl/online/filter.py
_select_smooth) against a plain one-vehicle-at-a-time version of STRIKE's rule (ps2rl/cil/strike_filter.py):

  - the choice is always a certified candidate when one exists (no certificate is lost);
  - the largest certified blend up to the allowance; if only larger blends are certified, the smallest of those;
  - select_by deviation: the certified candidate nearest the nominal (within the allowance);
  - the allowance follows the applied blend and rises by lam_rise_max per decision (escape latch: allowance 0 while
    latched, the latch set below escape_latch_on and released above escape_latch_off);
  - blend fade (not in STRIKE): the allowance is also at most (h - blend_h_on) / (blend_h_off - blend_h_on), in [0, 1].

    python3 scripts/check_cyl_smoothing.py            # prints mismatches 0 when the two agree
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ps2rl.online.escape import EscapeConfig, _h_min  # noqa: E402
from ps2rl.online.filter import OnlineFilter  # noqa: E402


class _M:
    r_drone = 0.35


def reference(lam, kk, good, cap, latch, h, k_com, e: EscapeConfig, dev=None):
    """STRIKE's rule for one vehicle (plain Python)."""
    if e.escape_latch_on > 0.0:
        latch = True if h < e.escape_latch_on else (False if h > e.escape_latch_off else latch)
        if latch:
            cap = 0.0
    if e.blend_h_off > 0.0:
        cap = min(cap, min(max((h - e.blend_h_on) / (e.blend_h_off - e.blend_h_on), 0.0), 1.0))
    tie = [-1e-6 * k + (1e-3 if (e.prefer_committed_variant and k == k_com) else 0.0) for k in kk]
    within = [g and l <= cap + 1e-6 for g, l in zip(good, lam)]
    base = list(lam) if dev is None else [-dv + 1e-3 * l for dv, l in zip(dev, lam)]
    if any(within):
        i = max((j for j in range(len(lam)) if within[j]), key=lambda j: base[j] + tie[j])
    elif any(good):
        i = max((j for j in range(len(lam)) if good[j]), key=lambda j: -lam[j] + tie[j])
    else:
        i = None
    lam_app = lam[i] if i is not None else 0.0
    binding = any(g and l > cap + 1e-6 for g, l in zip(good, lam))
    rise = e.lam_rise_max if e.lam_rise_max > 0.0 else 1.0
    allow = min(1.0, max(cap if binding else lam_app, lam_app) + rise)
    return i, allow, latch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    bad = n = 0
    for lams, nv in (((1.0, 0.0), 2), ((1.0, 0.5, 0.0), 2), ((1.0, 0.75, 0.5, 0.25, 0.0), 2), ((1.0, 0.5, 0.0), 4)):
        for e in (EscapeConfig(lam_rise_max=0.25), EscapeConfig(lam_rise_max=0.1, prefer_committed_variant=True),
                  EscapeConfig(escape_latch_on=0.3, escape_latch_off=0.8),
                  EscapeConfig(lam_rise_max=0.25, escape_latch_on=0.5, escape_latch_off=1.0),
                  EscapeConfig(select_by="deviation"), EscapeConfig(select_by="deviation", lam_rise_max=0.25,
                                                                    prefer_committed_variant=True),
                  EscapeConfig(select_by="deviation", prefer_committed_variant=True, blend_h_on=0.0, blend_h_off=1.0),
                  EscapeConfig(lam_rise_max=0.15, blend_h_on=0.2, blend_h_off=1.5)):
            f = OnlineFilter.__new__(OnlineFilter)
            f.esc, f.m = e, _M()
            f.cand_lam = np.repeat(np.asarray(lams, float), nv)            # lambda-major, as OnlineFilter
            f.cand_k = np.tile(np.arange(nv), len(lams))
            E = a.cases // 16
            x = np.zeros((E, 10)); x[:, 6] = 1.0
            x[:, 0:2] = rng.uniform(-2, 2, (E, 2)); x[:, 3:5] = rng.uniform(-1, 1, (E, 2))
            obst = np.zeros((E, 2, 4)); obst[:, 0] = [0.0, 0.0, 0.3, 1.0]; obst[:, 1, 3] = 0.0
            good = rng.random((E, len(f.cand_lam))) < rng.uniform(0.05, 0.9, (E, 1))
            com = {"allow": rng.choice([0.0, 0.1, 0.25, 0.5, 0.6, 1.0], E), "esc_latch": rng.random(E) < 0.3,
                   "k": rng.integers(0, nv, E)}
            dev = rng.uniform(0.0, 2.0, good.shape) if e.select_by == "deviation" else None
            ok_f, i_f, allow_n, latch_n = f._select_smooth(x, obst, good, com, dev)
            for i in range(E):
                h = _h_min(x[i], obst[i], 0.35, e.a_evade, e.delay)[0]
                ir, ar, lr = reference(list(f.cand_lam), list(f.cand_k), list(good[i]), float(com["allow"][i]),
                                       bool(com["esc_latch"][i]), h, int(com["k"][i]), e,
                                       None if dev is None else list(dev[i]))
                n += 1
                same = (ok_f[i] == (ir is not None)) and (ir is None or i_f[i] == ir) \
                    and abs(allow_n[i] - ar) < 1e-9 and (e.escape_latch_on <= 0 or bool(latch_n[i]) == lr)
                certified = (not good[i].any()) or good[i, i_f[i]]
                if not (same and certified):
                    bad += 1
                    if bad <= 5:
                        print("mismatch", lams, e.lam_rise_max, e.escape_latch_on, good[i].astype(int), com["allow"][i],
                              "->", i_f[i], allow_n[i], "ref", ir, ar)
    print(f"cases {n}: mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
