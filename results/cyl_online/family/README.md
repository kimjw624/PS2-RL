# Behaviour-family backups (`backup_family: strike`), 2026-12-11

Simulations with the straight nominal (`ps2rl.online.sim.run_episodes`): standard plant (0–2 step delay, rate lag,
estimate noise), no wind, 40 ms commands, w128 backup. 20 episodes on each fixed course, 100 random scenes, the same
plant draws for every configuration. Courses: O3-Tarot = cylinder (1.7, −0.1, r 0.27), goal (3.7, 0); 11/21
two-cylinder = (1.5, −0.3, 0.3) + (3.0, −1.0, 0.3), goal (4.6, −1.0); S1 = (1.1, −0.1) + (3.1, 1.6), r 0.1, goal (4.3, 0).

| file | what |
|---|---|
| `family_sim_table.csv`, `family_sim.png` | flown vs family (escape 1.0 m/s), with and without ±60° escape variants, λ {1,0} vs {1,½,0}: success, time, clearance, holds, switches, variant shares, estimated Pi decision time |
| `family_timing.csv` | estimated Pi decision time for those six configurations (typical, worst ×1.5) |
| `escape_speed_table.csv` | the family (λ {1,0}) with escape speed 1.0 / 0.75 / 0.5 m/s vs flown: also peak speeds and the share of commands with the reflex on |
| `family_timing_escape05.csv` | estimated Pi decision time, flown vs family at 1.0 and 0.5 m/s (measured after a machine restart: read the ratios, not the absolute values) |
| `family_trajectories.png` | top view, flown vs family at 1.0 m/s (the default), every episode on the three fixed courses |
| `two_cyl_start_offsets.csv` | the two-cylinder course, 100 episodes with hand-over offsets of ±0.3 m / ±0.2 m/s, escape 1.0 / 0.75 / 0.5 m/s |
| `reflex_tilt_table.csv` | the family at 1 m/s with the reflex's tilt limit 25 / 20 / 15° and attitude gain 10 / 5 / 3: tilt and rate saturation |
| `slow_gentle_table.csv` | slow and gentle (cruise and escape 0.5 / 0.3 m/s, gain 3 / 2, tilt limit 8 / 6°, credited braking 1.0 / 0.8 m/s²) and the flown filter at 0.5 m/s; tilt ≤ 10° target |
| `family_sim_margin027.csv` | the family (1.0 m/s) with `margin 0.27` (0.1 m beyond the Tarot 650's 0.52 m radius) |
| `smoothing_table.csv` | STRIKE's smoothing options on the slow, gentle family (2026-12-12): blend ramp (`lam_rise_max` 0.25 / 0.1), escape latch (0.5/1.0 and 0.2/0.5 m of h), blend grids {1,0} / {1,½,0} / 5, keep-committed-variant: success, time, clearance, tilt, blend switches per second, blend total variation, rate-command change per step |
| `smoothing_summary.csv` | the current gentle family vs ramp 0.25 (now in the Tarot family YAML) vs ramp 0.1 |
| `ramp_two_cyl_flight.png` | one two-cylinder flight with and without the ramp: path, applied blend, rate-command change per step |
| `smooth_screen.csv` | 12/12 sweep, round 1 (3 fixed courses, 20 episodes each): 25 settings (ramp, blends, escape speed, cruise, σ triggers, push distance, gain, ±60/±90° variants, deviation selection, slide, learned alone): success, time, clearance, tilt, jerk, creep share, switches, command change |
| `smooth_round2.csv` | rounds 2 and 3 (4 courses incl. 100 random scenes): deviation + angled escapes refined (angles 45–90°, no hover-LQR variant, ramp 0 / 0.10 / 0.15 / 0.20 / 0.25 / 0.5, escape 0.7 m/s at the sides, gain 2, three blends, without keep-variant); adds speed CV |
| `smooth_pi_timing.csv` | sandbox decide() times (worst and typical) of the flown filter, the ramp-only family and the final family, with Pi estimates scaled to the flown filter's 6.8 ms |
| `bridge_two_cyl_dev90.png` | the real bridge with the stand-in PX4, two cylinders: ramp 0.25 vs the final family (path, speed, blend) |
| `pulse_screen.csv` | 12/12 evening, why the 2-blend final pulses (two cylinders, then O3 / S1): finer blend grids, more escape angles, σ triggers, faster side escapes, slow ramps (0.05–0.02), the escape latch, and two options tried and then removed from the code (`rise` = extra clearance before the blend may rise; `cont` = continuity weight in the deviation); `ref planner nominal + F` = the planner nominal (no cuts). Metrics: dips (λ falls ≥ 0.5 → < 0.5) per second, λ total variation per second, wobble (acceleration minus its 1 s average), creep, speed CV |
| `pulse_round3.csv` | the best of those on 4 courses incl. 100 random scenes (the clearance-raise option stalled in one narrow gap: removed) |
| `pulse_swing.csv` | slow ramp / latch vs the final: path length / straight line, share of time moving away from the goal, slow speed swings (a slow ramp turns pulsing into 2 s sideways runs) |
| `pulse_fade.csv`, `pulse_fade_courses.csv` | the blend fade (`blend_h_on` / `blend_h_off`): fade bands and blend grids on two cylinders; 5 blends + fade 0–1 m vs the 2-blend final on 4 courses (cruise 0.5) |
| `bridge_fade_vs_final.csv`, `bridge_two_cyl_fade.png` | the real bridge, two cylinders: the 2-blend final vs 5 blends + fade (cruise 0.5) |
| `fade_fewer_candidates.csv` | the fade with fewer candidates for the Pi (blends 5 / 3 / 2 × variants 3 / 1) at cruise 0.5 / 0.75 / 1.0 vs the 2-blend final, 4 courses: time, clearance, tilt, cuts, λ changes per second, acceleration RMS, speed spread, path ratio, share moving away from the goal |
| `bridge_two_cyl_fade3x3.png` | the real bridge (Tarot family YAML), two cylinders: the 2-blend final; fade 3 blends × 3 variants at cruise 0.5 and 1.0 (1.0 = the final); fade 5 × 3 at 1.0 (drawn with `scripts/plot_cyl_runs.py`) |

Pi estimates = 15.7 × this machine's Python time + 10.0 × its rollout-kernel time (calibrated on the 11/21 flights),
×1.5 for jitter; the Pi itself measures with `scripts/pi_compute_bench/family_bench.sh`.

Chosen: `backup_family: strike` with the defaults (learned + reflex, hover LQR + reflex, escape 1.0 m/s), blends 2,
margin 0.1. Simulated success 100 % on all four courses (flown: 15 % on the two-cylinder course, 56 % on random scenes),
no contact, minimum clearance beyond the model's 0.35 m drone radius 0.16–0.19 m (flown 0.30–0.45 m). The escape speed
is a target for the reflex's share of the command; the vehicle's peak speed stays at the 1 m/s cruise for 0.5–1.0.

Final Tarot family (2026-12-12, `cyl_online_tarot650_family.yaml`, flown in the laptop SITL): cruise and escape
0.5 m/s, gain 3, tilt limit 8°, a_evade 1.0, STRIKE's deviation selection with escape variants at ±90°, no hover-LQR
variant, the committed variant kept, ramp 0.15: 100 % on all four courses, two cylinders 21.8 s (max 24.2), tilt
≤ 7.2°, clearance 0.28–0.30 m (README §6b).

**The final (2026-12-12 evening, `cyl_online_tarot650_family.yaml`): the blend fade, 3 blends, cruise 1.0 m/s.** The
2-blend final above pulsed: the straight nominal aims into the cylinder, so each time λ returns to 1 it is cut again at
the certificate's edge (1.80 blend changes per second on two cylinders). The fade (`blend_h_on` 0, `blend_h_off` 1.0,
not in STRIKE) caps the blend at h / 1 m, h = STRIKE's margin, so the backup's share grows smoothly as a cylinder
nears; it only restricts the choice among certified candidates. With 3 blends × the 3 variants (9 candidates; 5 blends
= 15 was estimated too heavy for the Pi) at cruise 1.0 (simulation, `fade_fewer_candidates.csv`): 100 % on all four
courses; two cylinders 17.3 s (max 18.4), 1.24 changes/s, tilt ≤ 7.3°, clearance 0.44 m; O3 11.1 s, S1 10.5 s, random
18.9 s (max 26.6). Bridge: 16.94 s, tilt 6.6°, clearance 0.47 m. At cruise 0.5 the same filter is smoother still
(0.50 changes/s, tilt 2.7°, 24.0 s). Fallbacks if the Pi check fails: the 2-blend final, then ramp only (runbook D).

