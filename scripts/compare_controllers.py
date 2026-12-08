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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "src" / "controllers", ROOT / "src" / "rl", ROOT / "scripts"):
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
    return np.concatenate([x[:3] / L, x[3:] / (L * N)])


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
    path = ROOT / "src" / "controllers" / "koopman_lqr.py"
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
                success=float(e[-1] < 10.0),
                time_s=r["time_s"], err_hist=e, fuel_hist_g=r["fuel_history"] * 1e3)

L_ZUBOV = 500.0
N_ZUBOV = math.sqrt(MU / 6878e3 ** 3)


def wrap_zubov(name, policy):
    omega = np.array([0.0, 0.0, N_ZUBOV], dtype=np.float32)

    def ctrl(x_rel):
        pos = np.asarray(x_rel[:3], dtype=np.float32)
        vel_rot = np.asarray(x_rel[3:], dtype=np.float32) - np.cross(omega, pos)
        x_nd = np.concatenate([pos / L_ZUBOV, vel_rot / (L_ZUBOV * N_ZUBOV)])
        with torch.no_grad():
            u_nd = policy(torch.from_numpy(x_nd)[None])[0].numpy()
        return np.asarray(u_nd, dtype=np.float64) * L_ZUBOV * (N_ZUBOV ** 2)

    ctrl.__name__ = name
    return ctrl


def load_zubov_pinn(ckpt_path):
    path = ROOT / "src" / "controllers" / "zubov_surrogate.py"
    spec = importlib.util.spec_from_file_location("zubov_surrogate", path)
    zs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(zs)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    cargs = ckpt["args"]

    pinn_policy = zs.Policy(u_max=cargs["u_max"], hidden=cargs["hidden"])
    pinn_policy.load_state_dict(ckpt["policy"])
    pinn_policy.eval()

    lqr_base = zs.Policy(u_max=cargs["u_max"], hidden=cargs["hidden"], zero_init=True)
    lqr_base.eval()
    return pinn_policy, lqr_base

def plot_trajectories(rows, out_prefix, n_ppo):
    """Save a 2-panel (position error & cumulative fuel burn) figure per scenario."""
    by_scen = {}
    for (s, c), res in rows.items():
        label = f"PPO ({n_ppo} seeds)" if c.startswith("PPO") else c
        by_scen.setdefault(s, {}).setdefault(label, []).extend(res)

    for sname, ctrl_dict in by_scen.items():
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        for label, res in ctrl_dict.items():
            t = res[0]["time_s"]
            errs = np.vstack([r["err_hist"] for r in res])
            fuels = np.vstack([r["fuel_hist_g"] for r in res])

            lw = 2.4 if "PINN" in label else 1.5
            ls = "--" if "Koopman" in label else "-"

            e_mean, e_std = errs.mean(axis=0), errs.std(axis=0)
            f_mean, f_std = fuels.mean(axis=0), fuels.std(axis=0)

            line, = ax1.plot(t, e_mean, lw=lw, ls=ls, label=label)
            ax1.fill_between(t, np.maximum(1e-3, e_mean - e_std), e_mean + e_std,
                             color=line.get_color(), alpha=0.14)

            ax2.plot(t, f_mean, lw=lw, ls=ls, color=line.get_color(), label=label)
            ax2.fill_between(t, np.maximum(0.0, f_mean - f_std), f_mean + f_std,
                             color=line.get_color(), alpha=0.14)

        ax1.axhline(10.0, color="k", ls=":", lw=1.0, label="10 m threshold")
        ax1.set_yscale("log")
        ax1.set_ylabel("Position Error (m)")
        ax1.set_title(f"Controller Rollout Comparison — {sname}")
        ax1.grid(True, which="both", alpha=0.25)
        ax1.legend(loc="upper right", ncol=2, fontsize=8.5)

        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Cumulative Fuel Burned (g)")
        ax2.grid(True, alpha=0.25)

        plt.tight_layout()
        slug = "500m" if "500 m" in sname else "2km"
        out_png = f"{out_prefix}_{slug}.png"
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved trajectory plot to: {out_png}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--far_seeds", type=int, default=3)
    ap.add_argument("--ckpts", default=str(ROOT / "runs_orbitzoo" / "rl_ppo_seed*.pt"))
    ap.add_argument("--out", default=str(ROOT / "runs_orbitzoo" / "compare"))
    ap.add_argument("--zubov_ckpt", default=str(ROOT / "zubov_surrogate.pt"))
    args = ap.parse_args()
    torch.set_num_threads(1)

    ctrls = {"PD": simulate.pd_controller}
    #for r_u, tag in [(0.3, "slow"), (1e-4, "fast")]:
    for r_u, tag in [(0.3, "slow")]:
        koop, lqr = load_koopman(r_u)
        pinn_pol, lqr_base = load_zubov_pinn(args.zubov_ckpt)
        ctrls[f"CWH-LQR ({tag})"] = wrap(f"cwh_lqr_{tag}", lqr)
        ctrls[f"Koopman-LQR ({tag})"] = wrap(f"koopman_lqr_{tag}", koop)
        ctrls["LQR + PINN (Zubov)"] = wrap_zubov("lqr_pinn_zubov", pinn_pol)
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
    json_rows = {
        f"{s} / {c}": [{k: v for k, v in d.items() if not isinstance(v, np.ndarray)} for d in r]
        for (s, c), r in rows.items()
    }
    Path(args.out + ".json").write_text(json.dumps(json_rows, indent=1))
    plot_trajectories(rows, args.out, n_ppo)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
