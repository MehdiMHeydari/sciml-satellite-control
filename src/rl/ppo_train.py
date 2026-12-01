#!/usr/bin/env python3
"""PPO baseline for station-keeping.

Policy u = pi(x) with no LQR term. Reward is -(w_acc*|x| + c_fuel*|u|)*dt, the same
objective as the PINN outer loop. Starts are uniform in [-train_hw, train_hw]^6.

    python ppo_train.py --seed 0 --out runs/rl_ppo_seed0.pt
    python ppo_train.py --plant orekit --init runs/rl_ppo_seed0.pt --n_envs 32 --iters 50
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Plant, PlantCfg, evaluate, make_eval_sets, safe_norm, SaturatedLQR  # noqa: E402


def mlp(sizes, act=nn.Tanh):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, u_max, hidden=64, init_log_std=-0.5, squash="soft"):
        super().__init__()
        self.mu = mlp([6, hidden, hidden, hidden, 3])
        self.mu[-1].weight.data.mul_(0.01); self.mu[-1].bias.data.zero_()
        self.log_std = nn.Parameter(torch.full((3,), init_log_std))
        self.v = mlp([6, hidden, hidden, 1])
        self.u_max = u_max
        self.squash = squash  # "soft": u_max*tanh(a/u_max), "unit": u_max*tanh(a)

    def dist(self, x):
        return torch.distributions.Normal(self.mu(x), self.log_std.exp())

    def to_u(self, a):
        if self.squash == "unit":
            return self.u_max * torch.tanh(a)
        return self.u_max * torch.tanh(a / self.u_max)

    def forward(self, x):
        """Deterministic action used at eval time."""
        return self.to_u(self.mu(x.float())).to(x.dtype)


class RLPolicy(nn.Module):
    """Load a checkpoint as a plain controller: u = RLPolicy.load(path)(x)."""

    def __init__(self, ac):
        super().__init__(); self.ac = ac

    def forward(self, x):
        return self.ac(x)

    @staticmethod
    def load(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ac = ActorCritic(ck["args"]["u_max"], ck["args"]["hidden"], squash=ck["args"].get("squash", "soft"))
        ac.load_state_dict(ck["model"]); ac.eval()
        return RLPolicy(ac)


def collect(ac, plant, args, n_envs):
    """Roll out n_envs full episodes and compute GAE."""
    x = (torch.rand(n_envs, 6) * 2 - 1) * args.train_hw
    plant.reset(n_envs)
    obs, acts, logps, vals, rews = [], [], [], [], []
    with torch.no_grad():
        for _ in range(args.horizon):
            d = ac.dist(x)
            a = d.sample()
            u = ac.to_u(a)
            xn = plant(x, u, args.dt).float().clamp(-args.clamp, args.clamp)
            u_cost = safe_norm(u) / args.u_max if args.fuel_norm else safe_norm(u)
            err = safe_norm(xn)
            r = -(args.w_acc * err + args.w_log * torch.log1p(err / args.log_eps) + args.c_fuel * u_cost) * args.dt
            obs.append(x); acts.append(a); logps.append(d.log_prob(a).sum(-1))
            vals.append(ac.v(x).squeeze(-1)); rews.append(r * args.reward_scale)
            x = xn
        last_v = ac.v(x).squeeze(-1)  # bootstrap at the time limit
    T = args.horizon
    vals_t, rews_t = torch.stack(vals), torch.stack(rews)
    adv = torch.zeros_like(rews_t); gae = torch.zeros(n_envs)
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else vals_t[t + 1]
        delta = rews_t[t] + args.gamma * nv - vals_t[t]
        gae = delta + args.gamma * args.lam * gae
        adv[t] = gae
    ret = adv + vals_t
    flat = lambda z: torch.stack(z).reshape(T * n_envs, *z[0].shape[1:]) if isinstance(z, list) else z.reshape(T * n_envs)
    return dict(obs=flat(obs), act=flat(acts), logp=flat(logps), adv=flat(adv), ret=flat(ret),
                ep_return=rews_t.sum(0).mean().item() / args.reward_scale, final_err=x.norm(dim=1).median().item())


def ppo_update(ac, opt, batch, args):
    N = batch["obs"].shape[0]
    adv = (batch["adv"] - batch["adv"].mean()) / (batch["adv"].std() + 1e-8)
    stats = []
    for _ in range(args.epochs):
        perm = torch.randperm(N)
        for i in range(0, N, args.minibatch):
            idx = perm[i:i + args.minibatch]
            d = ac.dist(batch["obs"][idx])
            logp = d.log_prob(batch["act"][idx]).sum(-1)
            ratio = (logp - batch["logp"][idx]).exp()
            a_ = adv[idx]
            pg = -torch.min(ratio * a_, ratio.clamp(1 - args.clip, 1 + args.clip) * a_).mean()
            vl = ((ac.v(batch["obs"][idx]).squeeze(-1) - batch["ret"][idx]) ** 2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pg + args.vf_coef * vl - args.ent_coef * ent
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), args.max_grad_norm); opt.step()
            stats.append((pg.item(), vl.item(), ent.item()))
    return np.mean(stats, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--seed", type=int, default=0)
    a("--plant", default="hifi", choices=["cwh", "hifi", "orekit"],
      help="cwh, hifi (two-body + J2) or orekit")
    a("--length_unit_km", type=float, default=100.0, help="km per unit of x")
    a("--alt_km", type=float, default=500.0, help="reference orbit altitude")
    a("--alt_jitter_km", type=float, default=20.0, help="train on altitudes alt_km +/- jitter")
    a("--inc_deg", type=float, default=51.6)
    a("--no_j2", action="store_true")
    a("--drag", action="store_true")
    a("--orekit_data", default=os.environ.get("OREKIT_DATA", "orekit-data.zip"))
    # task settings, same defaults as zubov_surrogate.py
    a("--u_max", type=float, default=1.5)
    a("--dt", type=float, default=0.1)
    a("--horizon", type=int, default=80)
    a("--clamp", type=float, default=50.0)
    a("--train_hw", type=float, default=1.0)
    a("--ood_hw", type=float, default=3.0)
    a("--conv_tol", type=float, default=0.1)
    a("--w_acc", type=float, default=1.0)
    a("--c_fuel", type=float, default=0.3)
    # PPO
    a("--hidden", type=int, default=64)
    a("--n_envs", type=int, default=256)
    a("--iters", type=int, default=600)
    a("--lr", type=float, default=3e-4)
    a("--gamma", type=float, default=0.99)
    a("--lam", type=float, default=0.95)
    a("--clip", type=float, default=0.2)
    a("--epochs", type=int, default=5)
    a("--minibatch", type=int, default=4096)
    a("--vf_coef", type=float, default=0.5)
    a("--ent_coef", type=float, default=0.0)
    a("--max_grad_norm", type=float, default=0.5)
    a("--reward_scale", type=float, default=0.1)
    a("--init_log_std", type=float, default=-0.5)
    a("--init", default=None, help="checkpoint to start from")
    a("--eval_every", type=int, default=25)
    a("--n_eval", type=int, default=512)
    a("--out", default="rl_ppo.pt")
    a("--w_log", type=float, default=0.0, help="weight of a log(1 + |x|/log_eps) precision term")
    a("--log_eps", type=float, default=0.01)
    a("--squash", default="soft", choices=["soft", "unit"])
    a("--fuel_norm", action="store_true", help="fuel cost on |u|/u_max")
    a("--harness", action="store_true",
      help="match scripts/simulate.py: 1 km units, 5 s steps, 600 steps, 0.5 m/s^2 per-axis limit")
    a("--dt_s", type=float, default=5.0, help="training step in seconds (harness mode)")
    a("--a_max", type=float, default=0.5, help="per-axis accel limit in m/s^2 (harness mode)")
    args = ap.parse_args()
    if args.harness:
        n = math.sqrt(3.986004418e14 / (6378137.0 + args.alt_km * 1e3) ** 3)
        args.length_unit_km = 1.0
        args.dt = args.dt_s * n
        args.u_max = args.a_max / (args.length_unit_km * 1e3 * n ** 2)
        args.squash, args.fuel_norm = "unit", True
        args.horizon, args.conv_tol = int(round(3000.0 / args.dt_s)), 0.01  # 50 min episodes
        args.reward_scale = 10.0 if args.reward_scale == 0.1 else args.reward_scale

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    pcfg = PlantCfg(name=args.plant, length_unit_m=args.length_unit_km * 1e3, alt_km=args.alt_km,
                    alt_jitter_km=args.alt_jitter_km, inc_deg=args.inc_deg, j2=not args.no_j2,
                    drag=args.drag, orekit_data=args.orekit_data)
    plant = Plant(pcfg)
    eval_plant = Plant(PlantCfg(**{**pcfg.__dict__, "alt_jitter_km": 0.0}))
    ac = ActorCritic(args.u_max, args.hidden, args.init_log_std, args.squash)
    if args.init:
        ac.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=False)["model"])
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)

    n_eval = args.n_eval if args.plant != "orekit" else min(args.n_eval, 64)
    x_tr, x_ood = make_eval_sets(n_eval, args.train_hw, args.ood_hw)
    x_val, _ = make_eval_sets(n_eval, args.train_hw, args.ood_hw, seed=999)
    ev = lambda pol, x0: evaluate(eval_plant, pol, x0, args.horizon, args.dt, args.clamp, args.conv_tol)
    lqr = SaturatedLQR(args.u_max)
    base_tr, base_ood = ev(lqr, x_tr), ev(lqr, x_ood)
    print(f"== ppo_train.py  plant={args.plant}  envs={args.n_envs}  iters={args.iters}")
    print(f"[ref LQR] train: {base_tr}\n[ref LQR] OOD  : {base_ood}")
    print(f"{'it':>5} {'steps':>9} {'epRet':>8} {'medErr':>7} {'std':>6} {'pg':>8} {'vl':>8} | "
          f"{'tr_acc':>7} {'tr_fuel':>7} {'tr_conv':>7} {'ood_conv':>8}")

    history, t0, best = [], time.time(), None
    for it in range(1, args.iters + 1):
        batch = collect(ac, plant, args, args.n_envs)
        pg, vl, _ = ppo_update(ac, opt, batch, args)
        row = dict(it=it, steps=it * args.n_envs * args.horizon, ep_return=batch["ep_return"],
                   train_med_err=batch["final_err"])
        if it == 1 or it % args.eval_every == 0 or it == args.iters:
            ac.eval(); tr, ood = ev(ac, x_tr), ev(ac, x_ood); ac.train()
            row.update(eval_train=tr, eval_ood=ood)
            # pick the best checkpoint on a separate validation set
            ac.eval(); va = ev(ac, x_val); ac.train()
            score = va["acc"] + args.c_fuel * va["fuel"]
            if best is None or score < best[0]:
                best = (score, {k: v.clone() for k, v in ac.state_dict().items()}, it)
            print(f"{it:5d} {row['steps']:9d} {row['ep_return']:8.3f} {row['train_med_err']:7.3f} "
                  f"{ac.log_std.exp().mean().item():6.3f} {pg:8.4f} {vl:8.4f} | {tr['acc']:7.3f} "
                  f"{tr['fuel']:7.3f} {tr['conv']:7.2f} {ood['conv']:8.2f}  ({time.time() - t0:.0f}s)", flush=True)
        history.append(row)

    ac.load_state_dict(best[1]); ac.eval()
    tr, ood = ev(ac, x_tr), ev(ac, x_ood)
    print(f"\n== final ({args.plant}), best checkpoint from iter {best[2]} ==")
    for name, b, r in [("train box", base_tr, tr), ("OOD box", base_ood, ood)]:
        print(f" {name:9s} ref LQR : acc {b['acc']:.4f} fuel {b['fuel']:.4f} medErr {b['med_err']:.4f} conv {b['conv']:.2f}")
        print(f" {'':9s} PPO     : acc {r['acc']:.4f} fuel {r['fuel']:.4f} medErr {r['med_err']:.4f} conv {r['conv']:.2f}")
    print(f" wall time {time.time() - t0:.1f}s")
    wall = time.time() - t0
    torch.save({"model": ac.state_dict(), "args": vars(args), "best_iter": best[2],
                "train_transitions": args.iters * args.n_envs * args.horizon, "train_wall_s": wall}, args.out)
    with open(os.path.splitext(args.out)[0] + "_history.json", "w") as f:
        json.dump(dict(args=vars(args), train_transitions=args.iters * args.n_envs * args.horizon, train_wall_s=wall,
                       history=history, final=dict(train=tr, ood=ood),
                       ref_lqr=dict(train=base_tr, ood=base_ood)), f, indent=1)


if __name__ == "__main__":
    main()
