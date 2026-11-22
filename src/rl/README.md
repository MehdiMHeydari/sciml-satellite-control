# RL baseline (Mehdi): the "pure ML" end of the comparison

PPO policy `u = π(x)` with no LQR backbone and no Lyapunov/Zubov structure. It's trained purely from interaction with the simulated plant. It solves the same station-keeping task as the PINN (`LQR + π0` with a Zubov DOA loss) and the analytical LQR, under identical conditions, so all three go in one table.

## Task (matches the revised proposal and `zubov_surrogate.py` / `zubov_es.py`)

| | |
|---|---|
| Task | Station-keeping: drive the relative state to the reference (x = 0). No debris avoidance (scoped out after feedback). |
| State | `x = [Δr, Δv]` in the chief's LVLH/Hill frame (x radial, y along-track, z normal), nondimensional: mean motion n = 1, length unit L. |
| Action | Thrust accel `[ux, uy, uz]`, saturated at `u_max = 1.5`, zero-order hold over `dt = 0.1` (≈ 1/63 orbit). |
| Reward | `-(w_acc·|x_{t+1}| + c_fuel·|u_t|)·dt` with `w_acc = 1`, `c_fuel = 0.3`. This is the same accuracy + fuel objective as the PINN outer loop. |
| Episode | 80 steps (≈ 1.3 orbits). State clamped to ±50. |
| Training distribution | Starts in `[-1,1]^6`. Reference orbit 500 ± 20 km, 51.6°, random chief phase. |
| Out of distribution | Farther starts `[-3,3]^6`. Different reference orbits: 350 km with drag ("closer to Earth"), and 800 km. |

## Plant: known vs unknown physics

- `hifi_plant.py`: batched torch plant with nonlinear two-body gravity + J2 (+ optional drag). Chief and deputy are propagated in inertial coordinates, then mapped to the LVLH frame. It has the same signature as the PINN code's `orbitzoo_step(x, u, dt)`, it's differentiable, and it runs at about 10–20k transitions/s on CPU.
  - **Verification:** matches Orekit (OrbitZoo's engine) to 1.7e-5 relative error per step. CWH is off by 1.5e-3 (`hifi_plant.verify_against_orekit`).
- `plants.py`: `cwh_step` (the known physics: linear CWH) and `OrekitPlant` (Orekit numerical propagation, degree-4 gravity, used for final validation).
- **Length scale matters (team decision).** With L = 100 m to 10 km, closed-loop results on CWH and full physics are identical to within 1%, so there's no unknown physics for the PINN residual (or RL) to exploit. The gap shows up at L ≈ 100 km: about 10% in tracking error on the train box and 15%+ OOD. The default here is `--length_unit_km 100`. Everything is configurable, so it's easy to switch to whatever the team agrees on.

## Files

- `common.py`: plant wrapper (`Plant`, `PlantCfg`, `scenario_plants`), shared `evaluate()` with accuracy / fuel / median error / success / time-to-converge, Monte Carlo stability region (`doa_profile`), fixed-seed eval sets, and the reference LQR.
- `ppo_train.py`: vectorized PPO with a time-invariant policy (bootstraps on time-limit truncation). Picks the best checkpoint on a held-out validation set. Logs training transitions and wall time, for the data and compute comparison.
- `evaluate_rl.py`: every scenario plus the DOA profile plus Orekit validation. Writes `.md` tables, `.json` and figures.

## Run

```bash
pip install torch numpy scipy matplotlib orekit-jpype==12.2.0 jpype1
export OREKIT_DATA=/path/to/orekit-data.zip            # Drew's zip from Teams
cd src/rl
for s in 0 1 2; do python ppo_train.py --seed $s --out ../../runs_hifi/rl_ppo_seed$s.pt; done   # ~10 min each, CPU
python evaluate_rl.py ../../runs_hifi/rl_ppo_seed*.pt --orekit 32 --out ../../runs_hifi/rl_eval
```

To score the PINN or Drew's controller on exactly the same cases, add it to `POLICIES` in `evaluate_rl.py`. Any `nn.Module` with `forward(x) -> u` works. You can also call `common.evaluate(Plant(cfg), controller, x0)` directly.

To use the high-fidelity plant inside the PINN scripts, replace the black-box stub with:
`plant = Plant(PlantCfg(name="hifi", length_unit_m=1e5)); plant.reset(N); x_next = plant(x, u, dt)`. You can also call `HiFiPlant` directly; it's differentiable, so `zubov_surrogate.py` can backprop through it.
