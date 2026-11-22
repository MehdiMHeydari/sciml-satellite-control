#!/usr/bin/env python3
"""
evaluate_rl.py -- score PPO checkpoints (and the reference LQR) on every evaluation scenario with
the shared metrics, plus a Monte Carlo stability-region profile and an Orekit validation pass.

    python evaluate_rl.py ../../runs_hifi/rl_ppo_seed*.pt --out ../../runs_hifi/rl_eval
    python evaluate_rl.py ... --orekit 32        # also re-run the train scenario in Orekit (validation)

Writes <out>.json, <out>.md (tables for slides / paper) and <out>_traj.png, <out>_doa.png.
Any controller with forward(x) -> u (e.g. the trained Zubov policy) can be added to POLICIES.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULTS, Plant, PlantCfg, SaturatedLQR, doa_profile, evaluate,  # noqa: E402
                    make_eval_sets, rollout, scenario_plants)
from ppo_train import RLPolicy  # noqa: E402

KEYS = ("acc", "fuel", "med_err", "conv", "t_conv")


def agg(rows):
    out = {}
    for k in KEYS:
        v = np.array([r[k] for r in rows], dtype=float)
        v = v[~np.isnan(v)]
        out[k] = (float(v.mean()), float(v.std())) if len(v) else (float("nan"), 0.0)
    return out


def fmt(ms, k, multi):
    m, s = ms[k]
    if math.isnan(m):
        return "n/a"
    return f"{m:.3f} ± {s:.3f}" if multi else f"{m:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--orekit", type=int, default=0, help="if >0, validate on this many train starts in Orekit")
    ap.add_argument("--orekit_data", default=os.environ.get("OREKIT_DATA", "orekit-data.zip"))
    ap.add_argument("--out", default="rl_eval")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    d = DEFAULTS

    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    a0 = cks[0]["args"]
    base = PlantCfg(name=a0.get("plant", "cwh"), length_unit_m=a0.get("length_unit_km", 0.1) * 1e3,
                    alt_km=a0.get("alt_km", 500.0), inc_deg=a0.get("inc_deg", 51.6),
                    j2=not a0.get("no_j2", False), orekit_data=args.orekit_data)
    POLICIES = {"ref LQR": [SaturatedLQR(d["u_max"])], "PPO": [RLPolicy.load(p) for p in args.ckpts]}
    kw = dict(horizon=d["horizon"], dt=d["dt"], clamp=d["clamp"], conv_tol=d["conv_tol"])

    results, doa = {}, {}
    for scen, cfg, hw in scenario_plants(base):
        plant = Plant(cfg)
        x0 = make_eval_sets(args.n, hw, hw)[0]
        for name, pols in POLICIES.items():
            rows = [evaluate(plant, p, x0, **kw) for p in pols]
            results[(scen, name)] = dict(per_seed=rows, mean_std=agg(rows))
            ms = results[(scen, name)]["mean_std"]
            print(f"[{scen:15s}] {name:8s} " + "  ".join(f"{k} {ms[k][0]:.3f}" for k in KEYS), flush=True)
    for name, pols in POLICIES.items():
        prof = [doa_profile(Plant(base), p, **kw) for p in pols]
        doa[name] = {w: float(np.mean([pr[w] for pr in prof])) for w in prof[0]}
        print(f"[DOA profile] {name:8s} " + "  ".join(f"hw={w}: {v:.2f}" for w, v in doa[name].items()))

    if args.orekit > 0:   # validation: same controllers, same train-box starts, Orekit physics
        ocfg = PlantCfg(**{**base.__dict__, "name": "orekit"})
        oplant = Plant(ocfg)
        hplant = Plant(PlantCfg(**{**base.__dict__, "random_phase": False, "advance_phase": False}))
        x0 = make_eval_sets(args.orekit, d["train_hw"], d["ood_hw"])[0].double()
        for name, pols in POLICIES.items():
            ro = [evaluate(oplant, p, x0, **kw) for p in pols]
            rh = [evaluate(hplant, p, x0, **kw) for p in pols]
            results[("orekit_validation", name)] = dict(per_seed=ro, mean_std=agg(ro))
            results[("hifi_same_starts", name)] = dict(per_seed=rh, mean_std=agg(rh))
            print(f"[validation n={args.orekit}] {name}: orekit acc {agg(ro)['acc'][0]:.3f} conv {agg(ro)['conv'][0]:.2f}"
                  f" | hifi acc {agg(rh)['acc'][0]:.3f} conv {agg(rh)['conv'][0]:.2f}", flush=True)

    multi = len(args.ckpts) > 1
    lines = [f"Plant: {base.name}, x=1 <-> {base.length_unit_m/1e3:g} km, reference orbit {base.alt_km:g} km / "
             f"{base.inc_deg:g} deg, J2={base.j2}. PPO: mean ± std over {len(args.ckpts)} seeds. "
             f"Training data: {cks[0].get('train_transitions', 'n/a')} transitions, "
             f"{cks[0].get('train_wall_s', float('nan')):.0f} s CPU wall time per seed.", "",
             "| scenario | controller | accuracy ∫|x|dt | fuel ∫|u|dt | median final err | success rate | time to converge |",
             "|---|---|---|---|---|---|---|"]
    for (scen, name), r in results.items():
        ms = r["mean_std"]
        lines.append(f"| {scen} | {name} | " + " | ".join(fmt(ms, k, multi and name == 'PPO') for k in KEYS) + " |")
    lines += ["", "Monte Carlo stability region (success rate vs start-box half-width):", "",
              "| controller | " + " | ".join(f"hw {w}" for w in doa["PPO"]) + " |",
              "|---|" + "---|" * len(doa["PPO"])]
    for name, prof in doa.items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in prof.values()) + " |")
    open(args.out + ".md", "w").write("\n".join(lines) + "\n")
    json.dump({"results": {f"{s} / {n}": v for (s, n), v in results.items()},
               "doa_profile": {n: {str(w): v for w, v in p.items()} for n, p in doa.items()},
               "plant": base.__dict__}, open(args.out + ".json", "w"), indent=1)

    # ---------------- figures
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0 = make_eval_sets(12, d["train_hw"], d["ood_hw"], seed=7)[0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (name, pol) in zip(axes[:2], [("ref LQR", POLICIES["ref LQR"][0]), ("PPO (seed 0)", POLICIES["PPO"][0])]):
        tr = rollout(Plant(base), pol, x0, keep_traj=True, **kw)[4]
        for k in range(len(x0)):
            ax.plot(tr[k, :, 1], tr[k, :, 0], lw=1.2, color="#3366aa", alpha=0.8)
            ax.plot(tr[k, 0, 1], tr[k, 0, 0], "o", ms=3, color="#888888")
        ax.plot(0, 0, "*", ms=12, color="#cc3311")
        ax.set_title(name); ax.set_xlabel("along-track y"); ax.set_ylabel("radial x")
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax = axes[2]
    t = np.arange(d["horizon"] + 1) * d["dt"]
    for name, pol, c in [("ref LQR", POLICIES["ref LQR"][0], "#888888"), ("PPO (seed 0)", POLICIES["PPO"][0], "#3366aa")]:
        tr = rollout(Plant(base), pol, make_eval_sets(512)[0], keep_traj=True, **kw)[4]
        nrm = tr.norm(dim=2)
        ax.plot(t, nrm.median(0).values, color=c, label=name)
        ax.fill_between(t, nrm.quantile(0.1, 0), nrm.quantile(0.9, 0), color=c, alpha=0.2)
    ax.set_yscale("log"); ax.set_xlabel("time (nondim, 2π = 1 orbit)"); ax.set_ylabel("|x|")
    ax.set_title("state norm, train box (median, 10-90%)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(args.out + "_traj.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, c in [("ref LQR", "#888888"), ("PPO", "#3366aa")]:
        ws = list(doa[name]); ax.plot(ws, [doa[name][w] for w in ws], "o-", color=c, label=name)
    ax.axvline(d["train_hw"], ls="--", color="#cc3311", lw=1); ax.text(d["train_hw"] + 0.05, 0.05, "train box", color="#cc3311")
    ax.set_xlabel("start-box half-width"); ax.set_ylabel("success rate"); ax.set_ylim(0, 1.02)
    ax.set_title("Monte Carlo stability region"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(args.out + "_doa.png", dpi=150); plt.close(fig)
    print("wrote", args.out + ".md", args.out + ".json", args.out + "_traj.png", args.out + "_doa.png")


if __name__ == "__main__":
    main()
