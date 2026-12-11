"""Benchmark-only extension of ps2rl.online.filter: several backup networks in one filter.

The flown filter (ps2rl.online.fast.kernel) has one learned actor; rows are either 'learned' or 'lqr'. Here every
backup k is a network index (or -1 for the hover LQR), the rollout arithmetic is the flown kernel's, unchanged
(``_parts``, ``_combine``, ``_lqr``, ``_actor``, ``_step`` are imported from ps2rl.online.fast), and the rows can
run serially (as flown) or spread over threads (``prange``). Decisions are the flown filter's: with one network and
the serial kernel the replay reproduces the onboard decisions exactly (checked in run_grid.py).
"""
from __future__ import annotations

import time

import numpy as np
import numba as nb
from numba import prange
from numba.typed import List

from ps2rl.online.fast import _parts, _combine, _lqr, _actor, _step, _clip
from ps2rl.online.filter import OnlineFilter, FilterConfig


def _row(i, X0, full, lam, u_nom, net, views, obst, D, extra, switch_extra, N,
         dt, g, lo, hi, z_floor, r_d, c_B, rho_xy, z_ext, S, DT, KtT,
         W0s, B0s, W1s, B1s, W2s, B2s, relu, mid, half, residual_lqr,
         X_P, b_P, hit_out, fail_out, used_out, hold, o, h0, h1, r, u, ub, x, xn):
    """One candidate row: the flown kernel's per-row body (first_step = True), with network net[i] (-1: hover LQR)."""
    x[:] = X0[i]
    d = D[i]
    k = net[i]
    rd_sw = r_d + switch_extra
    rd = r_d + extra[i]
    h, dp, lv, da, az = _parts(x, obst[i], d, g, z_floor, c_B, z_ext, S, DT, r)
    sw = _combine(h, dp, lv, da, az, rd_sw, rho_xy)[1] >= 0.0
    if k >= 0 and not sw:
        _actor(x, views[i], r, d, g, z_floor, KtT, lo, hi, W0s[k], B0s[k], W1s[k], B1s[k], W2s[k], B2s[k], relu[k],
               mid[k], half[k], residual_lqr, o, h0, h1, ub)
    else:
        _lqr(r, d, g, KtT, lo, hi, ub)
    for a in range(4):
        u[a] = lam[i] * u_nom[i, a] + (1.0 - lam[i]) * ub[a]
    _clip(u, lo, hi)
    fail = False
    b = -1.0
    for _ in range(hold):
        _step(x, u, d, dt, g, lo, hi, xn)
        x[:] = xn
        h, dp, lv, da, az = _parts(x, obst[i], d, g, z_floor, c_B, z_ext, S, DT, r)
        s, b = _combine(h, dp, lv, da, az, rd, rho_xy)
        if s < 0.0:
            fail = True
    X_P[i] = x
    b_P[i] = b
    hit = (b >= 0.0) and not fail
    used = 0
    if full or not (fail or hit):
        done = fail or hit
        h, dp, lv, da, az = _parts(x, obst[i], d, g, z_floor, c_B, z_ext, S, DT, r)
        for j in range(N):
            if j % hold == 0:
                sw = _combine(h, dp, lv, da, az, rd_sw, rho_xy)[1] >= 0.0
                if k >= 0 and (full or not sw):
                    _actor(x, views[i], r, d, g, z_floor, KtT, lo, hi, W0s[k], B0s[k], W1s[k], B1s[k], W2s[k], B2s[k],
                           relu[k], mid[k], half[k], residual_lqr, o, h0, h1, ub)
                if k < 0 or sw:
                    _lqr(r, d, g, KtT, lo, hi, ub)
            _step(x, ub, d, dt, g, lo, hi, xn)
            x[:] = xn
            used += 1
            h, dp, lv, da, az = _parts(x, obst[i], d, g, z_floor, c_B, z_ext, S, DT, r)
            if done:
                continue
            s, b2 = _combine(h, dp, lv, da, az, rd, rho_xy)
            if s < 0.0:
                fail = True
                done = True
            elif b2 >= 0.0 and (j + 1) % hold == 0:
                hit = True
                done = True
            if done and not full:
                break
    hit_out[i] = hit and not fail
    fail_out[i] = fail
    used_out[i] = used


_row_jit = nb.njit(cache=True)(_row)


@nb.njit(cache=True)
def kernel_serial(X0, full, lam, u_nom, net, views, obst, D, extra, switch_extra, N,
                  dt, g, lo, hi, z_floor, r_d, c_B, rho_xy, z_ext, S, DT, KtT,
                  W0s, B0s, W1s, B1s, W2s, B2s, relu, mid, half, residual_lqr,
                  X_P, b_P, hit_out, fail_out, used_out, hold, obs_dim, width):
    o = np.zeros(obs_dim); h0 = np.zeros(width); h1 = np.zeros(width)
    r = np.zeros(6); u = np.zeros(4); ub = np.zeros(4); x = np.zeros(10); xn = np.zeros(10)
    for i in range(X0.shape[0]):
        _row_jit(i, X0, full, lam, u_nom, net, views, obst, D, extra, switch_extra, N,
                 dt, g, lo, hi, z_floor, r_d, c_B, rho_xy, z_ext, S, DT, KtT,
                 W0s, B0s, W1s, B1s, W2s, B2s, relu, mid, half, residual_lqr,
                 X_P, b_P, hit_out, fail_out, used_out, hold, o, h0, h1, r, u, ub, x, xn)


@nb.njit(cache=True, parallel=True)
def kernel_parallel(X0, full, lam, u_nom, net, views, obst, D, extra, switch_extra, N,
                    dt, g, lo, hi, z_floor, r_d, c_B, rho_xy, z_ext, S, DT, KtT,
                    W0s, B0s, W1s, B1s, W2s, B2s, relu, mid, half, residual_lqr,
                    X_P, b_P, hit_out, fail_out, used_out, hold, obs_dim, width):
    for i in prange(X0.shape[0]):
        o = np.zeros(obs_dim); h0 = np.zeros(width); h1 = np.zeros(width)
        r = np.zeros(6); u = np.zeros(4); ub = np.zeros(4); x = np.zeros(10); xn = np.zeros(10)
        _row_jit(i, X0, full, lam, u_nom, net, views, obst, D, extra, switch_extra, N,
                 dt, g, lo, hi, z_floor, r_d, c_B, rho_xy, z_ext, S, DT, KtT,
                 W0s, B0s, W1s, B1s, W2s, B2s, relu, mid, half, residual_lqr,
                 X_P, b_P, hit_out, fail_out, used_out, hold, o, h0, h1, r, u, ub, x, xn)


class MultiNetFilter(OnlineFilter):
    """OnlineFilter with backups = a list of actors (None = the hover LQR). ``parallel``: rows over threads."""

    def __init__(self, m, actors, lambdas, *, horizon=1.0, margin=0.1, fresh_margin=0.15, early_exit=True,
                 parallel=False, nominal=None, hold=2):
        cfg = FilterConfig(lambdas=tuple(lambdas), backups=tuple("learned" if a is not None else "lqr" for a in actors),
                           horizon=horizon, margin=margin, fresh_margin=fresh_margin, backend="numba",
                           early_exit=early_exit, period=1, hold=hold)
        first = next((a for a in actors if a is not None), None)
        super().__init__(m, first, cfg, nominal)
        nets = [a for a in actors if a is not None]
        idx, j = [], 0
        for a in actors:
            idx.append(j if a is not None else -1)
            j += a is not None
        self.learned_k = np.asarray(idx, np.int64)            # per backup: network index, -1 = hover LQR
        f = lambda a: np.ascontiguousarray(a, np.float64)
        Ls = [List() for _ in range(6)]
        if not nets:                                            # placeholders (never read)
            nets_layers = [[(np.zeros((m.obs_dim, 1)), np.zeros(1)), (np.zeros((1, 1)), np.zeros(1)), (np.zeros((1, 4)), np.zeros(4))]]
            act = [True]; mids = [np.zeros(4)]; halfs = [np.zeros(4)]
        else:
            nets_layers = [a.layers for a in nets]
            act = [a.activation == "relu" for a in nets]; mids = [f(a.mid) for a in nets]; halfs = [f(a.half) for a in nets]
        for layers in nets_layers:                          # own copies: K networks take K x the memory, as K real ones
            for li, (w, b) in enumerate(layers):
                Ls[2 * li].append(np.array(w, np.float64, copy=True, order="C")); Ls[2 * li + 1].append(np.array(b, np.float64, copy=True))
        self._nets = (*Ls, np.asarray(act), np.vstack(mids), np.vstack(halfs))
        self._width = max(max(w.shape[1] for w, _ in L[:2]) for L in nets_layers)
        self.parallel = parallel
        self.kernel_ms: list[float] = []

    def _rollouts_numba(self, X, P, N, lam_r, u_nom, R, learned, views, obs_r, d_r, extra, goal_r):
        assert P == 1 and u_nom is not None
        m, k = self.m, self._k
        n = X.shape[0]
        X_P = np.empty((n, 10)); b_P = np.empty(n)
        hit = np.zeros(n, bool); fail = np.zeros(n, bool); used = np.zeros(n, np.int64)
        H = int(self.cfg.hold)
        un = np.repeat(u_nom, R, axis=0)
        kern = kernel_parallel if self.parallel else kernel_serial
        t0 = time.perf_counter()
        kern(np.ascontiguousarray(X), not self.cfg.early_exit, np.ascontiguousarray(lam_r, dtype=float), un,
             np.ascontiguousarray(learned, dtype=np.int64), np.ascontiguousarray(views), np.ascontiguousarray(obs_r),
             np.ascontiguousarray(d_r), extra, self.switch_extra, N, *k[:12], *self._nets, k[-1],
             X_P, b_P, hit, fail, used, H, m.obs_dim, self._width)
        self.kernel_ms.append(1e3 * (time.perf_counter() - t0))
        return hit, fail, used, X_P, b_P, H + int(used.max(initial=0))
