# sciml-satellite-control

Final project for CSE 7752 (Scientific Machine Learning), Fall 2026.
Team MAMA: Mugdha Daftardar, Andrew Flint, Mehdi Heydari, Anshul Tripathy.

We look at station-keeping for a satellite relative to a target in low Earth orbit. The controller we propose is an LQR designed on the Clohessy-Wiltshire-Hill (CWH) equations plus a small neural network correction, trained together with a Zubov network that estimates the domain of attraction. We compare it against PD, CWH-LQR, Koopman-LQR and a PPO policy. All controllers are tested in the same OrbitZoo/Orekit simulation.

## Setup

```
pip install -r requirements.txt
```

**You also need the `orekit-data/` folder.** Orekit will not start without it. The data folder is not tracked in this repository. We included it with our submission, and it can also be downloaded from https://gitlab.orekit.org/orekit/orekit-data (the archive unzips as `orekit-data-main`, rename it to `orekit-data`). Put the folder in the repo root so it looks like this:

```
sciml-satellite-control/
  orekit-data/
  scripts/
  src/
  ...
```

`src/dynamics/constants.py` looks for it at that path.

## Layout

```
scripts/
  simulate.py             OrbitZoo test harness and the PD controller
  compare_controllers.py  runs every controller through the harness
src/
  dynamics/               OrbitZoo dynamics (Orekit propagation, gravity, drag)
  controllers/
    zubov_surrogate.py    LQR + PINN training (surrogate model, Zubov network, DOA volume)
    koopman_lqr.py        CWH-LQR and Koopman-LQR (EDMDc)
    orbitzoo_adapter.py   rollouts through OrbitZoo for the scripts above
    zubov_es.py           gradient-free version, not finished and not used for results
  rl/                     PPO baseline, see src/rl/README.md
runs_orbitzoo/            PPO checkpoints and the comparison results
runs_hifi/                PPO results from an earlier study at 100 km scale
zubov_surrogate.pt        trained LQR + PINN checkpoint
```

## Running

Run everything from the repo root.

PD controller in the harness, as a quick check that Orekit is set up:

```
python scripts/simulate.py
```

Full comparison. This loads `zubov_surrogate.pt` and the PPO checkpoints in `runs_orbitzoo/`, fits the Koopman model, and writes the table and plots to `runs_orbitzoo/`:

```
python scripts/compare_controllers.py --seeds 5 --far_seeds 3 --out runs_orbitzoo/compare
```

Retrain the LQR + PINN controller with the settings used for the saved checkpoint. It saves `zubov_surrogate.pt` in the current directory:

```
python src/controllers/zubov_surrogate.py --u_max 10 --train_hw 2 --ood_hw 4.5 --zubov_hw 4.5
```

Retrain the PPO baseline (about 6 to 10 minutes per seed on a laptop CPU). Seed 0 was trained for 1000 iterations and seeds 1 and 2 for 600:

```
python src/rl/ppo_train.py --harness --dt_s 60 --seed 0 --iters 1000 --n_envs 512 --out runs_orbitzoo/rl_ppo_seed0.pt
python src/rl/ppo_train.py --harness --dt_s 60 --seed 1 --iters 600 --n_envs 512 --out runs_orbitzoo/rl_ppo_seed1.pt
python src/rl/ppo_train.py --harness --dt_s 60 --seed 2 --iters 600 --n_envs 512 --out runs_orbitzoo/rl_ppo_seed2.pt
```

## Test setup

The chaser starts 500 m radially from a target on a 500 km circular orbit at 51.6 degrees inclination. The harness uses 8x8 gravity and atmospheric drag, 5 s steps, and runs for 3000 s. Thrust is limited to 0.5 m/s^2 per axis. A run counts as a success if the final position error is under 10 m. The second scenario starts 2 km radial and 2 km along-track.

## Results

500 m radial start, averaged over 5 seeds of the initial uncertainty. Full table in `runs_orbitzoo/compare.md`.

| Controller | Final error (m) | Fuel (g) | Success |
|---|---|---|---|
| PD | 0.00 | 9.24 | yes |
| CWH-LQR | 13.17 | 2.51 | no |
| Koopman-LQR | 13.16 | 2.51 | no |
| PPO (3 seeds) | 18.55 | 1.78 | no |
| LQR + PINN | 0.71 | 2.20 | yes |

## Notes

- PPO is trained using our two-body + J2 simulator (`src/rl/hifi_plant.py`) and benchmarked against the other controllers in OrbitZoo.
- The Koopman model is also fit on data from that J2 simulator.
- The scripts in `src/controllers/` use nondimensional CWH units (mean motion n = 1). The harness and `compare_controllers.py` work in meters and seconds and convert between the two.

## References

- Oliveira et al., OrbitZoo: Real Orbital Systems Challenges for Reinforcement Learning.
- Koike and Qian, Physics-Informed Machine Learning for Characterizing System Stability, AIAA SciTech 2026.
- Korda and Mezić, Linear predictors for nonlinear dynamical systems: Koopman operator meets model predictive control, Automatica 2018.
- Miller, Phillips and Mitra, Guaranteed safe satellite guidance and navigation using reachability based switching controllers, ACC 2024.
