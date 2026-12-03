"""Run every controller through the OrbitZoo harness (scripts/simulate.py) and tabulate.

Controllers: Drew's PD, CWH-LQR and Koopman-LQR (koopman_lqr.py, fit on J2 plant data),
and the PPO policies in runs_orbitzoo/. Scenarios: the harness start (500 m radial, several
seeds of its initial uncertainty) and a farther start that none of the controllers were tuned on.

    python scripts/compare_controllers.py --seeds 5 --out runs_orbitzoo/compare
"""
import argparse
import glob
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "src" / "rl", ROOT / "scripts"):
    sys.path.insert(0, str(p))

import simulate  # noqa: E402  (starts the JVM)
from common import Plant, PlantCfg  # noqa: E402
from ppo_train import RLPolicy  # noqa: E402

MU, RE = 3.986004418e14, 6378137.0
ALT_KM, L = 500.0, 1000.0
N = math.sqrt(MU / (RE + ALT_KM * 1e3) ** 3)
DT_S, STEPS = 5.0, 600
DT = DT_S * N
A_MAX = 0.5
U_MAX = A_MAX / (L * N ** 2)


def nanmean(v):
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def to_nd(x):
    # get_relative_state_rtn returns the inertial velocity difference in RTN axes;
    # CWH needs the velocity seen in the rotating frame, so remove w x r.
    v = x[3:] + N * np.array([x[1], -x[0], 0.0])
    return np.concatenate([x[:3] / L, v / (L * N)])


def to_accel(u):
    return np.asarray(u, dtype=float) * L * N ** 2


def wrap(name, policy):
    def ctrl(x_rel):
        with torch.no_grad():
            u = policy(torch.tensor(to_nd(x_rel), dtype=torch.float64)[None])[0]
        return to_accel(u.numpy())
    ctrl.__name__ = name
    return ctrl


def load_koopman(r_u):
    path = ROOT / "PINN Code tentative version 1" / "koopman_lqr.py"
    spec = importlib.util.spec_from_file_location("koopman_lqr", path)
    km = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(km)
    hifi = Plant(PlantCfg(name="hifi", length_unit_m=L, alt_km=ALT_KM))

    def plant(x, u, dt):
        hifi.reset(len(x))
        return hifi(x, u, dt)

    q = np.array([10.0] * 3 + [1.0] * 3)
    koop, info = km.fit_koopman_lqr(plant, DT, degree=2, n_samples=20000, hw=1.0, u_max=U_MAX,
                                    ridge=1e-8, q_diag=q, r_u=r_u, q_lift=0.0, seed=0)
    lqr, _ = km.cwh_lqr(DT, q, r_u, U_MAX)
    print(f"[koopman r_u={r_u:g}] holdout one-step rmse {info['holdout_rmse']:.3e}, closed-loop radius {info['spectral_radius']:.4f}")
    return koop, lqr


ORIG_BUILD = simulate.build_dynamics


def harness_params(step_size):
    """Capture the OrekitDynamics kwargs that simulate.build_dynamics uses."""
    captured = {}

    def capture(**kw):
        captured.update(kw)
    orig = simulate.OrekitDynamics
    simulate.OrekitDynamics = capture
    try:
        ORIG_BUILD(step_size)
    finally:
        simulate.OrekitDynamics = orig
    return captured


def build_with_offset(step_size, offset):
    """Harness setup with the chaser moved offset = (radial, along-track) metres from the target."""
    params = harness_params(step_size)
    target = np.array(params["drifters_params"][0]["initial_state"], dtype=float)
    r_hat = target[:3] / np.linalg.norm(target[:3])
    t_hat = target[3:] / np.linalg.norm(target[3:])
    chaser = target.copy()
    chaser[:3] += offset[0] * r_hat + offset[1] * t_hat
    params["spacecrafts_params"][0]["initial_state"] = chaser.tolist()
    return simulate.OrekitDynamics(**params)


def run(ctrl, seed, offset=None):
    if offset is None:
        simulate.build_dynamics = ORIG_BUILD
    else:
        simulate.build_dynamics = lambda step_size=DT_S: build_with_offset(step_size, offset)
    r = simulate.evaluate_controller(ctrl, plotting=False, seed=seed, num_steps=STEPS, step_size=DT_S)
    e = r["error_history"]
    hit = np.nonzero(e < 10.0)[0]
    return dict(final_err_m=float(e[-1]), int_err_m_s=float(e.sum() * DT_S),
                fuel_g=float(r["fuel_used_kg"] * 1e3),
                t_10m_s=float(hit[0] * DT_S) if len(hit) else float("nan"),
                success=float(e[-1] < 10.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--far_seeds", type=int, default=3)
    ap.add_argument("--ckpts", default=str(ROOT / "runs_orbitzoo" / "rl_ppo_seed*.pt"))
    ap.add_argument("--out", default=str(ROOT / "runs_orbitzoo" / "compare"))
    args = ap.parse_args()
    torch.set_num_threads(1)

    ctrls = {"PD (Drew)": simulate.pd_controller}
    for r_u, tag in [(0.3, "slow"), (1e-4, "fast")]:
        koop, lqr = load_koopman(r_u)
        ctrls[f"CWH-LQR ({tag})"] = wrap(f"cwh_lqr_{tag}", lqr)
        ctrls[f"Koopman-LQR ({tag})"] = wrap(f"koopman_lqr_{tag}", koop)
    ckpts = sorted(glob.glob(args.ckpts))
    n_ppo = len(ckpts)
    for i, p in enumerate(ckpts):
        ctrls[f"PPO seed {i}"] = wrap(f"ppo{i}", RLPolicy.load(p))

    scen = [("500 m radial (harness)", None, list(range(42, 42 + args.seeds))),
            ("2 km radial + 2 km along-track", (2000.0, 2000.0), list(range(42, 42 + args.far_seeds)))]
    rows, t0 = {}, time.time()
    for sname, off, seeds in scen:
        for cname, c in ctrls.items():
            res = [run(c, s, off) for s in seeds]
            rows[(sname, cname)] = res
            m = {k: nanmean([r[k] for r in res]) for k in res[0]}
            print(f"[{sname}] {cname:12s} final {m['final_err_m']:9.2f} m  int {m['int_err_m_s']:10.0f} m*s  "
                  f"fuel {m['fuel_g']:7.3f} g  t10m {m['t_10m_s']:7.1f} s  success {m['success']:.2f}  ({time.time()-t0:.0f}s)", flush=True)

    def agg():
        out = {}
        for (s, c), res in rows.items():
            key = (s, f"PPO ({n_ppo} seeds)" if c.startswith("PPO") else c)
            out.setdefault(key, []).extend(res)
        return out
    lines = ["| scenario | controller | final error (m) | int error dt (m*s) | fuel (g) | time to 10 m (s) | success |",
             "|---|---|---|---|---|---|---|"]
    for (s, c), res in agg().items():
        m = {k: nanmean([r[k] for r in res]) for k in res[0]}
        t = "n/a" if math.isnan(m["t_10m_s"]) else f"{m['t_10m_s']:.0f}"
        lines.append(f"| {s} | {c} | {m['final_err_m']:.2f} | {m['int_err_m_s']:.0f} | {m['fuel_g']:.2f} | {t} | {m['success']:.2f} |")
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    Path(args.out + ".json").write_text(json.dumps({f"{s} / {c}": r for (s, c), r in rows.items()}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
