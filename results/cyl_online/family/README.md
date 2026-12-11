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
| `family_sim_margin027.csv` | the family (1.0 m/s) with `margin 0.27` (0.1 m beyond the Tarot 650's 0.52 m radius) |

Pi estimates = 15.7 × this machine's Python time + 10.0 × its rollout-kernel time (calibrated on the 11/21 flights),
×1.5 for jitter; the Pi itself measures with `scripts/pi_compute_bench/family_bench.sh`.

Chosen: `backup_family: strike` with the defaults (learned + reflex, hover LQR + reflex, escape 1.0 m/s), blends 2,
margin 0.1. Simulated success 100 % on all four courses (flown: 15 % on the two-cylinder course, 56 % on random scenes),
no contact, minimum clearance beyond the model's 0.35 m drone radius 0.16–0.19 m (flown 0.30–0.45 m). The escape speed
is a target for the reflex's share of the command; the vehicle's peak speed stays at the 1 m/s cruise for 0.5–1.0.
