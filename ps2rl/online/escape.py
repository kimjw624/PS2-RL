"""STRIKE's escape-reflex backup family for the online cylinder filter (``FilterConfig.escape``).

The strike filter's guidance model (``ps2rl.cil.strike_guidance``, ``ps2rl.cil.strike_filter._make_guidance_filter``)
ported to static cylinders, as close to it as the task allows: the cylinders take the chasers' place with speed 0.

  margin     h_j = (|p - c_j| - r_j - r_d) - s_j delay - s_j^2 / (2 a_evade),  s_j = max(closing speed toward c_j, 0)
             (STRIKE's h_c with v_c = 0: the clearance left after reacting and braking at a_evade)
  reflex     below ``trigger_off`` the backup's command is blended with an escape command - a velocity loop flying at
             ``escape_speed`` away from the most critical cylinder (lowest h), turned by the variant's angle, deflected by
             the cylinders near the hover point, at least ``z_min_escape`` above the floor - with a weight growing from 0
             at trigger_off to 1 at trigger_on:  u = (1 - sigma) u_backup + sigma u_escape
  family     backup variants, each tried with every blend lam; the filter applies the largest certified lam over all of
             them (ties: the earlier variant):
               [learned alone (the flown backup; option ``learned_alone``)]
               learned backup + reflex
               hover LQR + reflex                          (``lqr_alternative``)
               learned backup + reflex(speed, angle[, trigger_off]) for each of ``escape_variants``
  end        a rollout is certified when it stays in the safe set and either reaches the base set with the reflex off
             (sigma = 0; the hover LQR takes over there, as in the flown filter) or, after the whole horizon, ends
             mid-escape where it can brake clear (``brake_terminal``): the straight braking path (reaction ``delay``,
             then a_evade) and the stop point (with room for the hover) clear of every cylinder, and h_j >= h_min
             (``fresh_margin_h`` for new plans, 0 for the committed plan).

Where this differs from STRIKE: the push estimate d is compensated in the reflex's velocity loop (the online filter's
model carries d; STRIKE's had none); the braking end checks the whole braking path and room for the hover at the stop
point (STRIKE: the stop point at r_drone), since a static cylinder can lie between the drone and its stop point; there
are no arena walls or ceiling. Everything else (constants, blend, variants, ties) follows the strike filter.

The flown filter (``FilterConfig.escape`` None) does not use this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ps2rl.online.fast import ABSENT, HAVE_NUMBA, _actor, _clip, _combine, _lqr, _njit, _parts, _step


@dataclass(frozen=True)
class EscapeConfig:
    a_evade: float = 2.0            # [m/s^2] deceleration credited to the drone in h and the braking end (Tarot box)
    delay: float = 0.2              # [s] reaction lag in h and the braking end (STRIKE)
    trigger_on: float = 0.5         # [m of h] reflex at full weight below this (STRIKE)
    trigger_off: float = 2.0        # [m of h] reflex off above this (STRIKE)
    escape_speed: float = 1.0       # [m/s] the reflex's target speed (STRIKE: a ratio of the chaser speed); the vehicle
                                    # stays at the 1 m/s cruise. 0.5: more clearance (0.24 vs 0.16 m), slower, longer holds
    escape_variants: tuple = ()     # extra variants on the learned backup: (speed [m/s], angle [deg] from the line away
                                    # from the cylinder) or (speed, angle, trigger_off [m of h]); angle > 0 turns left
    lqr_alternative: bool = True    # also the hover LQR + reflex (STRIKE default)
    learned_alone: bool = False     # first variant: the flown backup by itself (no reflex, base-set end only)
    k_vel: float = 2.0              # [1/s] the reflex's velocity-loop gain (STRIKE)
    k_att: float = 10.0             # attitude gain: body rates from the thrust-axis error (STRIKE)
    k_yaw: float = 3.0              # (STRIKE)
    tilt_max_deg: float = 25.0      # the reflex's tilt limit (STRIKE 45 deg; the Tarot box)
    push_dist: float = 1.5          # [m] beyond the hover clearance: closer cylinders deflect the escape (STRIKE)
    z_min_escape: float = 1.0       # [m above the floor] the reflex climbs to at least this (STRIKE)
    slide_along: bool = False       # near a cylinder the escape loses its component into it (STRIKE option, off)
    fresh_margin_h: float = 0.2     # [m of h] new plans end with h >= this, the committed plan with h >= 0 (STRIKE)
    brake_terminal: bool = True     # a rollout may end mid-escape where it can brake clear (STRIKE)
    # smoothing near the safety boundary (STRIKE's GuidanceConfig options, all off by default; they only choose among
    # certified candidates, so no certificate is lost):
    lam_rise_max: float = 0.0       # > 0: the applied blend may rise by at most this per decision (it may always fall);
                                    # if only larger blends are certified, the smallest of those (STRIKE)
    escape_latch_on: float = 0.0    # > 0 [m of h]: once h drops below this, only blend 0 (the backup with its reflex) until
                                    # h rises above escape_latch_off: a decisive escape (the smallest certified blend if 0
                                    # is not certified) (STRIKE)
    escape_latch_off: float = 1.0   # [m of h] release of the escape latch (STRIKE)
    prefer_committed_variant: bool = False  # equal blends certified with several variants: keep the committed one (STRIKE)
    select_by: str = "lambda"       # "lambda": the largest certified blend (STRIKE default); "deviation": the certified
                                    # candidate whose first command is closest to the nominal's (|u - u_nom| / scale,
                                    # STRIKE's GuidanceConfig.select_by), which lets angled escape variants be chosen
    blend_h_on: float = 0.0         # [m of h] with blend_h_off > 0: the applied blend is at most (h - on) / (off - on),
    blend_h_off: float = 0.0        # clipped to [0, 1], h STRIKE's margin at the state: the nominal's share fades as a
                                    # cylinder nears instead of being cut at the certificate's edge (not in STRIKE; use
                                    # 5 blends). Only chooses among certified candidates, so no certificate is lost

    @classmethod
    def from_dict(cls, d: dict | None) -> "EscapeConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown escape keys {sorted(unknown)}")
        if "escape_variants" in d:
            d["escape_variants"] = tuple(tuple(float(v) for v in e) for e in d["escape_variants"])
            if any(len(e) not in (2, 3) for e in d["escape_variants"]):
                raise ValueError("escape_variants entries are [speed, angle] or [speed, angle, trigger_off]")
        c = cls(**d)
        if not (c.trigger_off > c.trigger_on):
            raise ValueError("trigger_off must exceed trigger_on")
        if c.a_evade <= 0.0 or c.escape_speed <= 0.0:
            raise ValueError("a_evade and escape_speed must be positive")
        if c.lam_rise_max < 0.0:
            raise ValueError("lam_rise_max must be >= 0")
        if c.escape_latch_on > 0.0 and not (c.escape_latch_off > c.escape_latch_on):
            raise ValueError("escape_latch_off must exceed escape_latch_on")
        if c.select_by not in ("lambda", "deviation"):
            raise ValueError(f"select_by must be 'lambda' or 'deviation', got {c.select_by!r}")
        if c.blend_h_off > 0.0 and not (c.blend_h_off > c.blend_h_on):
            raise ValueError("blend_h_off must exceed blend_h_on")
        return c

    @property
    def smoothing(self) -> bool:
        return (self.lam_rise_max > 0.0 or self.escape_latch_on > 0.0 or self.prefer_committed_variant
                or self.select_by == "deviation" or self.blend_h_off > 0.0)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["escape_variants"] = [list(e) for e in self.escape_variants]
        return d

    def variants(self) -> list[dict]:
        """The family, in the order the filter tries it (ties go to the earlier variant)."""
        ramp = self.trigger_off - self.trigger_on
        out = []
        if self.learned_alone:
            out.append({"label": "learned", "learned": True, "reflex": False, "speed": 0.0, "angle": 0.0,
                        "t_off": self.trigger_off, "t_on": self.trigger_on})
        out.append({"label": "learned+reflex", "learned": True, "reflex": True, "speed": self.escape_speed,
                    "angle": 0.0, "t_off": self.trigger_off, "t_on": self.trigger_on})
        if self.lqr_alternative:
            out.append({"label": "lqr+reflex", "learned": False, "reflex": True, "speed": self.escape_speed,
                        "angle": 0.0, "t_off": self.trigger_off, "t_on": self.trigger_on})
        for e in self.escape_variants:
            t_off = float(e[2]) if len(e) == 3 else self.trigger_off
            out.append({"label": f"learned+reflex({e[0]:g} m/s, {e[1]:+g} deg)", "learned": True, "reflex": True,
                        "speed": float(e[0]), "angle": float(e[1]), "t_off": t_off, "t_on": t_off - ramp})
        return out


class VariantTable:
    """The family as arrays for the kernel (one entry per variant)."""

    def __init__(self, cfg: EscapeConfig) -> None:
        v = cfg.variants()
        self.labels = [e["label"] for e in v]
        self.learned = np.array([e["learned"] for e in v], bool)
        self.reflex = np.array([e["reflex"] for e in v], bool)
        self.speed = np.array([e["speed"] for e in v], float)
        self.ca = np.cos(np.radians([e["angle"] for e in v]))
        self.sa = np.sin(np.radians([e["angle"] for e in v]))
        self.t_off = np.array([e["t_off"] for e in v], float)
        self.t_on = np.array([e["t_on"] for e in v], float)

    def __len__(self) -> int:
        return len(self.labels)


def reflex_constants(m, cfg: EscapeConfig) -> tuple:
    """(a_evade, delay, k_vel, k_att, k_yaw, a_max, push_dist, z_ref_min, slide) for the kernel."""
    a_max = float(m.gravity * np.tan(np.radians(cfg.tilt_max_deg)))
    return (float(cfg.a_evade), float(cfg.delay), float(cfg.k_vel), float(cfg.k_att), float(cfg.k_yaw), a_max,
            float(cfg.push_dist), float(m.z_floor + cfg.z_min_escape), bool(cfg.slide_along))


# ---------------------------------------------------------------------------------------------- compiled pieces
@_njit
def _h_min(x, ob, r_d, a_e, delay):
    """(lowest h over the present cylinders, its unit vector from the cylinder to the drone (ex, ey)); no cylinder:
    (ABSENT, 1, 0)."""
    hm = ABSENT
    ex_m = 1.0
    ey_m = 0.0
    for k in range(ob.shape[0]):
        if ob[k, 3] > 0.5:
            dx = x[0] - ob[k, 0]
            dy = x[1] - ob[k, 1]
            R = np.sqrt(dx * dx + dy * dy + 1e-12)
            ex = dx / R
            ey = dy / R
            s = -(ex * x[3] + ey * x[4])
            if s < 0.0:
                s = 0.0
            h = (R - ob[k, 2] - r_d) - s * delay - s * s / (2.0 * a_e)
            if h < hm:
                hm = h
                ex_m = ex
                ey_m = ey
    return hm, ex_m, ey_m


@_njit
def _sigma(x, ob, r_d, a_e, delay, t_off, t_on):
    hm, _, _ = _h_min(x, ob, r_d, a_e, delay)
    s = (t_off - hm) / (t_off - t_on)
    return min(max(s, 0.0), 1.0)


@_njit
def _reflex(x, ob, r, d, g, rho_xy, r_d, DT, lo, hi, speed, ca, sa, t_off, t_on,
            a_e, delay, k_vel, k_att, k_yaw, a_max, push_dist, z_ref_min, slide, ur):
    """The escape command (into ur) and its weight sigma at x (r: x's error vector, filled by _parts)."""
    hm, ex, ey = _h_min(x, ob, r_d, a_e, delay)
    sig = (t_off - hm) / (t_off - t_on)
    sig = min(max(sig, 0.0), 1.0)
    if sig <= 0.0:
        return 0.0
    ax = ca * ex - sa * ey                                   # the variant's direction (angle > 0: to the left)
    ay = sa * ex + ca * ey
    qx = x[0]
    qy = x[1]
    for j in range(6):                                        # the hover point (anchor)
        qx += r[j] * DT[j, 0]
        qy += r[j] * DT[j, 1]
    d_o = ABSENT
    nx = 0.0
    ny = 0.0
    for k in range(ob.shape[0]):
        if ob[k, 3] > 0.5:
            dx = qx - ob[k, 0]
            dy = qy - ob[k, 1]
            R = np.sqrt(dx * dx + dy * dy + 1e-12)
            v = R - ob[k, 2]
            if v < d_o:
                d_o = v
                nx = dx / R
                ny = dy / R
    push = (push_dist - (d_o - (rho_xy + r_d))) / push_dist
    push = min(max(push, 0.0), 1.0)
    if slide and push > 0.0:
        into = ax * nx + ay * ny
        if into < 0.0:
            ax -= into * nx
            ay -= into * ny
    wx = ax + 2.0 * push * nx
    wy = ay + 2.0 * push * ny
    nw = np.sqrt(wx * wx + wy * wy) + 1e-6
    z_ref = max(x[2], z_ref_min)
    vdx = speed * wx / nw
    vdy = speed * wy / nw
    vdz = 1.5 * (z_ref - x[2])
    axy_x = k_vel * (vdx - x[3]) - d[0]
    axy_y = k_vel * (vdy - x[4]) - d[1]
    a_z = k_vel * (vdz - x[5]) - d[2] + g
    n = np.sqrt(axy_x * axy_x + axy_y * axy_y) + 1e-9
    if n > a_max:
        axy_x *= a_max / n
        axy_y *= a_max / n
    qw = x[6]; q1 = x[7]; q2 = x[8]; q3 = x[9]
    R00 = 1.0 - 2.0 * (q2 * q2 + q3 * q3); R01 = 2.0 * (q1 * q2 - qw * q3); R02 = 2.0 * (q1 * q3 + qw * q2)
    R10 = 2.0 * (q1 * q2 + qw * q3); R11 = 1.0 - 2.0 * (q1 * q1 + q3 * q3); R12 = 2.0 * (q2 * q3 - qw * q1)
    R20 = 2.0 * (q1 * q3 - qw * q2); R21 = 2.0 * (q2 * q3 + qw * q1); R22 = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
    na = np.sqrt(axy_x * axy_x + axy_y * axy_y + a_z * a_z)
    if na < 1e-6:
        na = 1e-6
    zdx = axy_x / na; zdy = axy_y / na; zdz = a_z / na
    cx = R12 * zdz - R22 * zdy                                # zb x zd (world frame)
    cy = R22 * zdx - R02 * zdz
    cz = R02 * zdy - R12 * zdx
    ur[0] = axy_x * R02 + axy_y * R12 + a_z * R22             # thrust along the body z axis
    ur[1] = k_att * (R00 * cx + R10 * cy + R20 * cz)          # body rates = k_att R' (zb x zd)
    ur[2] = k_att * (R01 * cx + R11 * cy + R21 * cz)
    ur[3] = k_att * (R02 * cx + R12 * cy + R22 * cz) - k_yaw * np.arctan2(R10, R00)
    _clip(ur, lo, hi)
    return sig


@_njit
def _brake_clear(x, ob, rd, r_d, rho_xy, h_min, a_e, delay):
    """The braking end: the straight braking path (reaction delay, then a_e) clear by rd (drone radius + margin), room
    for the hover at the stop point (rho_xy + rd), and h_j >= h_min for every cylinder."""
    vx = x[3]; vy = x[4]
    sp = np.sqrt(vx * vx + vy * vy)
    k = delay + sp / (2.0 * a_e)
    px = x[0]; py = x[1]
    sx = px + vx * k
    sy = py + vy * k
    lx = sx - px; ly = sy - py
    L2 = lx * lx + ly * ly
    for j in range(ob.shape[0]):
        if ob[j, 3] > 0.5:
            cx = ob[j, 0]; cy = ob[j, 1]; rc = ob[j, 2]
            t = 0.0
            if L2 > 1e-12:
                t = ((cx - px) * lx + (cy - py) * ly) / L2
                t = min(max(t, 0.0), 1.0)
            qx = px + t * lx - cx; qy = py + t * ly - cy
            if np.sqrt(qx * qx + qy * qy) - rc < rd:
                return False
            ex = sx - cx; ey = sy - cy
            if np.sqrt(ex * ex + ey * ey) - rc < rho_xy + rd:
                return False
    hm, _, _ = _h_min(x, ob, r_d, a_e, delay)
    return hm >= h_min


@_njit
def _backup_command(x, view, ob, r, d, k_learned, k_reflex, sw, force_actor, g, z_floor, KtT, lo, hi,
                    W0, B0, W1, B1, W2, B2, relu, mid, half, residual_lqr, o, h0, h1, ub, ur,
                    rho_xy, r_d, DT, speed, ca, sa, t_off, t_on, a_e, delay, k_vel, k_att, k_yaw, a_max, push_dist,
                    z_ref_min, slide):
    """The variant's composed backup command at x into ub (r filled by _parts at x): the hover LQR inside the switch
    base set (sw), else the learned backup or the hover LQR, blended with the reflex. Returns sigma."""
    if k_learned and (force_actor or not sw):
        _actor(x, view, r, d, g, z_floor, KtT, lo, hi, W0, B0, W1, B1, W2, B2, relu, mid, half, residual_lqr,
               o, h0, h1, ub)
    if (not k_learned) or sw:
        _lqr(r, d, g, KtT, lo, hi, ub)
    sig = 0.0
    if k_reflex:
        sig = _reflex(x, ob, r, d, g, rho_xy, r_d, DT, lo, hi, speed, ca, sa, t_off, t_on,
                      a_e, delay, k_vel, k_att, k_yaw, a_max, push_dist, z_ref_min, slide, ur)
        if sig > 0.0:
            for a in range(4):
                ub[a] = (1.0 - sig) * ub[a] + sig * ur[a]
            _clip(ub, lo, hi)
    return sig


@_njit
def kernel_family(X0, full, lam, u_nom, var, views, obst, D, extra, h_min, switch_extra, N,
                  dt, g, lo, hi, z_floor, r_d, c_B, rho_xy, z_ext, S, DT, KtT,
                  W0, B0, W1, B1, W2, B2, relu, mid, half, residual_lqr,
                  v_learned, v_reflex, v_speed, v_ca, v_sa, v_toff, v_ton,
                  a_e, delay, k_vel, k_att, k_yaw, a_max, push_dist, z_ref_min, slide, brake_terminal,
                  X_P, b_P, hit_out, fail_out, used_out, brake_out, hold):
    """``ps2rl.online.fast.kernel`` (period 1, first_step) with a backup variant per row (var: index into the v_*
    arrays): the blend step from X0 with the variant's backup, then the variant's backup until the base set is reached
    with the reflex off, or the safe set is left; reflex rows that run the whole horizon are certified at their end
    when they can brake clear (brake_terminal). ``full``: every rollout runs N steps, the actor at every command
    (timing of the worst case only; verdicts unchanged)."""
    R = X0.shape[0]
    obs_dim = W0.shape[0]
    o = np.zeros(obs_dim)
    h0 = np.zeros(W0.shape[1])
    h1 = np.zeros(W1.shape[1])
    r = np.zeros(6)
    u = np.zeros(4)
    ub = np.zeros(4)
    ur = np.zeros(4)
    x = np.zeros(10)
    xn = np.zeros(10)
    for i in range(R):
        x[:] = X0[i]
        d = D[i]
        k = var[i]
        kl = v_learned[k]
        kr = v_reflex[k]
        rd_sw = r_d + switch_extra
        rd = r_d + extra[i]
        # the blend, held for one control period
        h, dp, lv, da, az = _parts(x, obst[i], d, g, z_floor, c_B, z_ext, S, DT, r)
        sw = _combine(h, dp, lv, da, az, rd_sw, rho_xy)[1] >= 0.0
        _backup_command(x, views[i], obst[i], r, d, kl, kr, sw, False, g, z_floor, KtT, lo, hi,
                        W0, B0, W1, B1, W2, B2, relu, mid, half, residual_lqr, o, h0, h1, ub, ur,
                        rho_xy, r_d, DT, v_speed[k], v_ca[k], v_sa[k], v_toff[k], v_ton[k], a_e, delay, k_vel, k_att,
                        k_yaw, a_max, push_dist, z_ref_min, slide)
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
        if hit and kr:
            hit = _sigma(x, obst[i], r_d, a_e, delay, v_toff[k], v_ton[k]) <= 0.0
        used = 0
        brake = False
        if full or not (fail or hit):
            done = fail or hit
            for j in range(N):
                if j % hold == 0:                             # a command time: the variant's next command
                    sw = _combine(h, dp, lv, da, az, rd_sw, rho_xy)[1] >= 0.0
                    _backup_command(x, views[i], obst[i], r, d, kl, kr, sw, full, g, z_floor, KtT, lo, hi,
                                    W0, B0, W1, B1, W2, B2, relu, mid, half, residual_lqr, o, h0, h1, ub, ur,
                                    rho_xy, r_d, DT, v_speed[k], v_ca[k], v_sa[k], v_toff[k], v_ton[k], a_e, delay,
                                    k_vel, k_att, k_yaw, a_max, push_dist, z_ref_min, slide)
                _step(x, ub, d, dt, g, lo, hi, xn)
                x[:] = xn
                used += 1
                h, dp, lv, da, az = _parts(x, obst[i], d, g, z_floor, c_B, z_ext, S, DT, r)
                if done:
                    continue
                s, b = _combine(h, dp, lv, da, az, rd, rho_xy)
                if s < 0.0:
                    fail = True
                    done = True
                elif b >= 0.0 and (j + 1) % hold == 0:       # the hand-over at a command time, reflex off
                    if (not kr) or _sigma(x, obst[i], r_d, a_e, delay, v_toff[k], v_ton[k]) <= 0.0:
                        hit = True
                        done = True
                if done and not full:
                    break
            if not done and kr and brake_terminal:            # the whole horizon run: the braking end
                if _brake_clear(x, obst[i], rd, r_d, rho_xy, h_min[i], a_e, delay):
                    hit = True
                    brake = True
        hit_out[i] = hit and not fail
        fail_out[i] = fail
        used_out[i] = used
        brake_out[i] = brake and hit and not fail


@_njit
def backup_command_rows(X, views, obst, D, var, sw, g, z_floor, KtT, lo, hi,
                        W0, B0, W1, B1, W2, B2, relu, mid, half, residual_lqr,
                        S, DT, c_B, z_ext, rho_xy, r_d,
                        v_learned, v_reflex, v_speed, v_ca, v_sa, v_toff, v_ton,
                        a_e, delay, k_vel, k_att, k_yaw, a_max, push_dist, z_ref_min, slide, out, sig_out):
    """The variants' backup commands at the states X (one row each; sw: inside the switch base set) - the vehicle's
    command between decisions (OnlineFilter.command)."""
    obs_dim = W0.shape[0]
    o = np.zeros(obs_dim)
    h0 = np.zeros(W0.shape[1])
    h1 = np.zeros(W1.shape[1])
    r = np.zeros(6)
    ub = np.zeros(4)
    ur = np.zeros(4)
    x = np.zeros(10)
    for i in range(X.shape[0]):
        x[:] = X[i]
        k = var[i]
        _parts(x, obst[i], D[i], g, z_floor, c_B, z_ext, S, DT, r)
        sig_out[i] = _backup_command(x, views[i], obst[i], r, D[i], v_learned[k], v_reflex[k], sw[i], False, g,
                                     z_floor, KtT, lo, hi, W0, B0, W1, B1, W2, B2, relu, mid, half, residual_lqr,
                                     o, h0, h1, ub, ur, rho_xy, r_d, DT, v_speed[k], v_ca[k], v_sa[k], v_toff[k],
                                     v_ton[k], a_e, delay, k_vel, k_att, k_yaw, a_max, push_dist, z_ref_min, slide)
        out[i] = ub


__all__ = ["EscapeConfig", "VariantTable", "reflex_constants", "kernel_family", "backup_command_rows", "HAVE_NUMBA"]
