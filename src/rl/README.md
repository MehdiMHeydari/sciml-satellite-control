# RL baseline

PPO controller for the station-keeping task: u = pi(x), no LQR term and no Lyapunov structure.
Same task, start states, thrust limit and metrics as the PINN scripts, so results go in one table.

Setup:
- state x = relative position/velocity in the chief's Hill frame (radial, along-track, normal), scaled so n = 1
- action u = thrust acceleration, |u_i| <= 1.5, held for dt = 0.1
- reward = -(|x| + 0.3 |u|) dt, same as the PINN outer loss
- 80 steps per episode, starts uniform in [-1, 1]^6
- training orbits: 500 +/- 20 km, 51.6 deg, random phase
- test: starts in [-3, 3]^6, and reference orbits at 350 km (with drag) and 800 km

## Files

- `hifi_plant.py`: two-body + J2 (+ drag) plant in torch, batched. Same call as `orbitzoo_step(x, u, dt)` and differentiable. One-step error vs Orekit is about 2e-5 (CWH is about 1.5e-3).
- `plants.py`: CWH plant and an Orekit plant used for the final check.
- `common.py`: plant wrapper, eval scenarios and metrics (accuracy, fuel, success rate, time to converge, success rate vs start box size).
- `ppo_train.py`: training.
- `evaluate_rl.py`: evaluation, tables and figures.

## Running

```
pip install torch numpy scipy matplotlib orekit-jpype==12.2.0 jpype1
export OREKIT_DATA=/path/to/orekit-data.zip
cd src/rl
python ppo_train.py --seed 0 --out ../../runs_hifi/rl_ppo_seed0.pt
python evaluate_rl.py ../../runs_hifi/rl_ppo_seed*.pt --orekit 32 --out ../../runs_hifi/rl_eval
```

Training takes about 6-10 min per seed on a laptop CPU.

To score another controller (PINN, Drew's LQR) on the same cases, add it to `POLICIES` in `evaluate_rl.py`. Anything with `forward(x) -> u` works.

## OrbitZoo harness (scripts/simulate.py)

`--harness` trains for Drew's setup: 1 km units, 50 min episodes, 0.5 m/s^2 per-axis limit.
The policy is trained with 60 s decisions (`--dt_s 60`) and run at the harness's 5 s steps.
Training at 5 s directly plateaued around 100 m (600 decisions per episode is a hard credit
assignment problem for PPO).

```
for s in 0 1 2; do python src/rl/ppo_train.py --harness --dt_s 60 --seed $s --iters 600 --n_envs 512 --out runs_orbitzoo/rl_ppo_seed$s.pt; done
python scripts/compare_controllers.py --seeds 5 --far_seeds 3 --out runs_orbitzoo/compare
```

`compare_controllers.py` runs PD, CWH-LQR and Koopman-LQR (from `koopman_lqr.py`, fit on J2
plant data) and the PPO seeds through `evaluate_controller`. Results: `runs_orbitzoo/compare.md`.

## Notes

- Length scale: with 1 unit = 100 m to 10 km, CWH and the full model give the same closed-loop numbers (within 1%), so there is nothing extra for the PINN residual to learn. The difference shows up around 100 km per unit, which is the default here (`--length_unit_km`). We should agree on this as a team.
- Because units are scaled per orbit, the 350 km and 800 km tests come out almost the same as 500 km. A thrust limit in m/s^2 would make that test meaningful.
