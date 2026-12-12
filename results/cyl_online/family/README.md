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
