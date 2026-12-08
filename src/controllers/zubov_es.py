#!/usr/bin/env python3
"""
zubov_es.py -- Team MAMA Zubov-constrained PINN controller
Program 2: OrbitZoo AS THE PLANT, gradient-free outer loop (evolution strategies).

Standalone: imports nothing from zubov_surrogate.py.

Pipeline
--------
  1. Inner loop (policy frozen): train the Zubov network W on closed-loop
     velocities estimated from the plant,
         f_cl(x) ~ (orbitzoo_step(x, u(x), fd_dt) - x) / fd_dt,
     recomputed whenever pi0 changes.
  2. Outer loop (W frozen): evolution strategies on pi0's weights.
     Antithetic perturbations, shared initial states, rank normalisation,
     2N plant evaluations per update. No gradient through the plant.
     For each perturbed policy: rollouts through orbitzoo_step (accuracy,
     fuel) + short warm-started W refit + doa_volume (volume only).

Controller:  u(x) = u_max * tanh((u_LQR(x) + pi0(x)) / u_max)
             pi0(x) = pi_max * tanh((net(x) - net(0)) / pi_max), pi_max = u_max/2

Units: CWH frame, nondimensional, mean motion n = 1 (one orbit = 2*pi).

BLACK BOXES: orbitzoo_step, lqr_controller, doa_volume and lyapunov_anchor_P
are NOT implemented (they raise NotImplementedError). Fill them in before running.
zubov_residual is the residual of Zubov's equation (Koike & Qian 2026, eq. 4).

Cost per outer iteration (plant calls, batched):
  2N perturbations x (horizon steps of a batch-size rollout
                      + 1 call on es_col collocation points for the W refit)
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


# ============================================================================
#                              BLACK-BOX HOOKS
# ============================================================================

def orbitzoo_step(x, u, dt):
    """[BLACK BOX] One step of the real plant (OrbitZoo / Orekit).

    Input
      x  : (N,6) tensor, relative state [x,y,z,vx,vy,vz] in the CWH frame
      u  : (N,3) tensor, Cartesian thrust in the CWH frame (held over dt)
      dt : float, step length (nondimensional)
    Output
      x_next : (N,6) tensor, relative state after dt, same frame/units as x

    Not assumed differentiable. Batched over N. Any frame / thrust-format
    conversion OrbitZoo needs belongs inside this function.
    """
    raise NotImplementedError("Fill in orbitzoo_step()")


def lqr_controller(x):
    """[BLACK BOX] Nominal controller u_LQR(x).

    Input  x : (N,6) tensor, relative state in the CWH frame
    Output u_LQR : (N,3) tensor, Cartesian thrust in the CWH frame
    Need NOT be differentiable here (ES never backprops through it).
    """
    raise NotImplementedError("Fill in lqr_controller()")


def doa_volume(W_fn, policy, c=0.9, half_width=3.0):
    """[BLACK BOX] Volume of the domain of attraction {x : W(x) < c}.

    Input
      W_fn       : callable, x (N,6) -> W (N,)
      policy     : the pi0 policy network (nn.Module)
      c          : DOA level set (default 0.9, fixed across methods)
      half_width : half-width h of the state box [-h,h]^6
    Output
      vol  : float, Vol({W < c}) (as a fraction of [-h,h]^6)
      grad : d vol / d(policy params), as a list aligned with
             policy.parameters() or a flat vector
    """
    raise NotImplementedError("Fill in doa_volume()")


def zubov_residual(W_net, x, f, qz, create_graph):
    """Zubov PDE residual at collocation points.

    Koike & Qian (2026), Theorem 3.3, equation (4):

        grad W(x) · f(x) = -Psi(x) (1 - W(x)),
        Psi(x) = x^T Q x,  Q = qz * I.

    The residual is that PDE rearranged, their equation (8) with the network
    W in place of the quadratic truncation x^T P x:

        R(x) = grad W(x) · f(x) + Psi(x) (1 - W(x)).

    For W(x) = x^T P x with P symmetric this is exactly
        R = f^T P x + x^T P f + x^T Q x - (x^T Q x)(x^T P x).

    Input
      W_net        : ZubovNet, x (N,6) -> W (N,)
      x            : (N,6) collocation points
      f            : (N,6) closed-loop velocities f_cl(x), treated as constants
      qz           : float, Q = qz * I
      create_graph : bool. True when the inner loop trains W on R^2: the
                     returned R must then be differentiable w.r.t. W_net's
                     parameters, including through grad W (second-order
                     autograd). False for the mean|R| diagnostic only.
    Output
      R : (N,) tensor, residual at each collocation point
    """
    # f is data, not a quantity the residual differentiates through.
    f = f.detach()
    with torch.enable_grad():
        x_in = x.detach().requires_grad_(True)
        W = W_net(x_in)
        grad_W = torch.autograd.grad(
            W, x_in, grad_outputs=torch.ones_like(W),
            create_graph=create_graph, retain_graph=create_graph,
        )[0]
        psi = qz * (x_in * x_in).sum(dim=-1)
        R = (grad_W * f).sum(dim=-1) + psi * (1.0 - W)
    return R if create_graph else R.detach()


def lyapunov_anchor_P(A_cl, qz):
    """[BLACK BOX] Local Zubov solution near the origin, W(x) ~ x^T P x.

    P solves the Lyapunov equation  A_cl^T P + P A_cl = -Qz,  Qz = qz * I.

    Input
      A_cl : (6,6) numpy array, closed-loop Jacobian d f_cl / dx at x = 0
      qz   : float, Qz = qz * I
    Output
      P : (6,6) symmetric float32 torch tensor, or None if no anchor should
          be used (e.g. A_cl is not Hurwitz); None disables the anchor term
          for that inner phase.
    """
    raise NotImplementedError("Fill in lyapunov_anchor_P()")


# ============================================================================
#                                 NETWORKS
# ============================================================================

def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class Policy(nn.Module):
    """Full controller u(x) = u_max tanh((u_LQR + pi0)/u_max). Only pi0 is learned."""

    def __init__(self, u_max, hidden=32, zero_init=False):
        super().__init__()
        self.net = mlp([6, hidden, hidden, hidden, 3])          # 4-layer MLP
        self.net[-1].weight.data.mul_(0.0 if zero_init else 0.01)
        self.net[-1].bias.data.zero_()
        self.u_max, self.pi_max = u_max, 0.5 * u_max

    def pi0(self, x):
        out = self.net(x) - self.net(torch.zeros(1, 6, dtype=x.dtype))
        return self.pi_max * torch.tanh(out / self.pi_max)

    def forward(self, x):
        return self.u_max * torch.tanh((lqr_controller(x) + self.pi0(x)) / self.u_max)


class ZubovNet(nn.Module):
    """W(x) = tanh(||phi(x) - phi(0)||^2), phi: 6->96->96->48. W(0)=0, W in [0,1)."""

    def __init__(self):
        super().__init__()
        self.phi = mlp([6, 96, 96, 48])

    def forward(self, x):
        d = self.phi(x) - self.phi(torch.zeros(1, 6, dtype=x.dtype))
        return torch.tanh((d * d).sum(1))


# ============================================================================
#                          PLANT-BASED CLOSED LOOP
# ============================================================================

@torch.no_grad()
def f_cl_plant(plant, policy, x, fd_dt):
    """f_cl(x) ~ (plant(x, u(x), fd_dt) - x) / fd_dt   (forward difference, O(fd_dt))."""
    return ((plant(x, policy(x), fd_dt) - x) / fd_dt).float()


@torch.no_grad()
def closed_loop_jacobian_fd(plant, policy, fd_dt, h=1e-3):
    """d f_cl / dx at the origin by central finite differences (float64 plant calls)."""
    E = h * torch.eye(6, dtype=torch.float64)
    xs = torch.cat([E, -E])
    u = policy(xs.float()).double()
    f = (plant(xs, u, fd_dt) - xs) / fd_dt
    return ((f[:6] - f[6:]) / (2 * h)).T.numpy()      # columns = d f / d x_i


# ============================================================================
#                               ZUBOV MACHINERY
# ============================================================================

def sample_collocation(n, hw, frac_near=0.25, near_std=0.3):
    n_near = int(n * frac_near)
    xu = (torch.rand(n - n_near, 6) * 2 - 1) * hw
    xn = (torch.randn(n_near, 6) * near_std).clamp(-hw, hw)
    return torch.cat([xu, xn])


def sample_ball(n, r):
    d = torch.randn(n, 6); d = d / d.norm(dim=1, keepdim=True)
    return d * r * torch.rand(n, 1) ** (1 / 6)


def train_W(W_net, opt, x_col, f_col, steps, args, P):
    """Inner loop: minimise mean R^2 + w_anchor * anchor with f_col fixed."""
    anc_val, loss, R = 0.0, torch.tensor(0.0), torch.zeros(1)
    for _ in range(steps):
        R = zubov_residual(W_net, x_col, f_col, args.qz, create_graph=True)
        loss = (R ** 2).mean()
        if P is not None and args.w_anchor > 0:
            xa = sample_ball(512, args.anchor_radius)
            q = ((xa @ P) * xa).sum(1)
            anc = ((W_net(xa) - q) ** 2).mean() / (q ** 2).mean()   # relative error
            loss = loss + args.w_anchor * anc
            anc_val = anc.item()
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item(), (R ** 2).mean().item(), anc_val


# ============================================================================
#                          ROLLOUTS AND METRICS
# ============================================================================

@torch.no_grad()
def rollout(plant, policy, x0, H, dt, clamp):
    """Returns final state, integral |x| dt and integral |u| dt per start."""
    x, acc, fuel = x0, 0.0, 0.0
    for _ in range(H):
        u = policy(x)
        fuel = fuel + u.norm(dim=1) * dt
        x = plant(x, u, dt).float().clamp(-clamp, clamp)
        acc = acc + x.norm(dim=1) * dt
    return x, acc, fuel


def evaluate(plant, policy, x0, args):
    xT, acc, fuel = rollout(plant, policy, x0, args.horizon, args.dt, args.clamp)
    err = xT.norm(dim=1)
    return dict(acc=acc.mean().item(), fuel=fuel.mean().item(),
                med_err=err.median().item(), conv=(err < args.conv_tol).float().mean().item())


def centered_ranks(v):
    """Rank-normalise losses to [-0.5, 0.5] (lowest loss -> -0.5)."""
    r = torch.empty_like(v)
    r[v.argsort()] = torch.arange(len(v), dtype=v.dtype)
    return r / (len(v) - 1) - 0.5


# ============================================================================
#                                   MAIN
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--seed", type=int, default=0)
    # control / dynamics
    a("--u_max", type=float, default=1.5)
    a("--dt", type=float, default=0.1)
    a("--fd_dt", type=float, default=0.01, help="step used to estimate f_cl from the plant")
    a("--horizon", type=int, default=80)
    a("--clamp", type=float, default=50.0)
    a("--hidden", type=int, default=32, help="ES scales poorly with parameter count")
    # Zubov / inner loop
    a("--qz", type=float, default=0.05, help="Qz = qz * I")
    a("--n_col", type=int, default=4096)
    a("--zubov_hw", type=float, default=3.0)
    a("--w_anchor", type=float, default=10.0)
    a("--anchor_radius", type=float, default=0.1)
    a("--no_anchor", action="store_true")
    a("--lr_w", type=float, default=1e-3)
    a("--inner_warmup", type=int, default=1500)
    a("--inner_every", type=int, default=2)
    a("--inner_steps", type=int, default=100)
    a("--doa_level", type=float, default=0.9)
    # ES outer loop
    a("--n_outer", type=int, default=60)
    a("--es_pairs", type=int, default=8, help="N antithetic pairs -> 2N evaluations")
    a("--sigma", type=float, default=0.02)
    a("--lr_pi", type=float, default=0.01)
    a("--es_doa_inner", type=int, default=10, help="warm-started W refit steps per perturbation (0 = reuse W)")
    a("--es_col", type=int, default=1024, help="collocation points for the per-perturbation W refit")
    a("--batch", type=int, default=128)
    a("--train_hw", type=float, default=1.0)
    a("--ood_hw", type=float, default=3.0)
    a("--w_acc", type=float, default=1.0)
    a("--c_fuel", type=float, default=0.3)
    a("--w_doa", type=float, default=1.0)
    a("--conv_tol", type=float, default=0.1)
    a("--log_every", type=int, default=5)
    args = ap.parse_args()
    if args.no_anchor:
        args.w_anchor = 0.0

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    plant = orbitzoo_step
    print("== zubov_es.py")
    t0 = time.time()

    policy = Policy(args.u_max, args.hidden)
    pert = copy.deepcopy(policy)                                     # holds perturbed weights
    lqr_only = Policy(args.u_max, args.hidden, zero_init=True)       # pi0 == 0 baseline
    W_net = ZubovNet()
    opt_W = torch.optim.Adam(W_net.parameters(), lr=args.lr_w)
    theta = nn.Parameter(parameters_to_vector(policy.parameters()).detach().clone())
    opt_pi = torch.optim.Adam([theta], lr=args.lr_pi)
    print(f"pi0 parameters: {theta.numel()} | ES evaluations per update: {2 * args.es_pairs}")

    P_cur = None

    def inner_phase(steps):
        nonlocal P_cur
        x_col = sample_collocation(args.n_col, args.zubov_hw)
        f_col = f_cl_plant(plant, policy, x_col, args.fd_dt)
        P_cur = None
        if args.w_anchor > 0:
            P_cur = lyapunov_anchor_P(closed_loop_jacobian_fd(plant, policy, args.fd_dt), args.qz)
        return train_W(W_net, opt_W, x_col, f_col, steps, args, P_cur)

    def mean_abs_R():
        x = sample_collocation(args.n_col, args.zubov_hw)
        f = f_cl_plant(plant, policy, x, args.fd_dt)
        return zubov_residual(W_net, x, f, args.qz, False).abs().mean().item()

    def fitness(pol, x0, x_col, seed):
        """L_outer for one policy: rollouts through the plant + DOA volume of a refit W."""
        _, acc, fuel = rollout(plant, pol, x0, args.horizon, args.dt, args.clamp)
        acc_m, fuel_m = acc.mean().item(), fuel.mean().item()
        vol = 0.0
        if args.w_doa > 0:
            Wp = W_net
            if args.es_doa_inner > 0:
                torch.manual_seed(seed)                     # common random numbers
                Wp = copy.deepcopy(W_net)
                optp = torch.optim.Adam(Wp.parameters(), lr=args.lr_w)
                f_col = f_cl_plant(plant, pol, x_col, args.fd_dt)
                train_W(Wp, optp, x_col, f_col, args.es_doa_inner, args, P_cur)  # anchor P reused
            vol = doa_volume(Wp, pol, args.doa_level, args.zubov_hw)[0]   # grad ignored
        L = args.w_acc * acc_m + args.c_fuel * fuel_m - args.w_doa * vol
        return L, acc_m, fuel_m, vol

    x_eval_tr = (torch.rand(512, 6) * 2 - 1) * args.train_hw
    x_eval_ood = (torch.rand(512, 6) * 2 - 1) * args.ood_hw
    base_tr, base_ood = evaluate(plant, lqr_only, x_eval_tr, args), evaluate(plant, lqr_only, x_eval_ood, args)

    li = inner_phase(args.inner_warmup)
    print(f"[warmup] inner loss {li[0]:.3e} (R^2 {li[1]:.3e}, anchor {li[2]:.3e}) "
          f"| DOA vol {doa_volume(W_net, policy, args.doa_level, args.zubov_hw)[0]:.3f}")
    print(f"{'it':>4} {'L_in':>9} {'L_out':>8} {'acc':>7} {'fuel':>7} {'DOAvol':>7} "
          f"{'mean|R|':>8} {'|g_ES|':>7} {'medErr':>7} {'conv':>5} {'sec':>5}")

    for it in range(1, args.n_outer + 1):
        ti = time.time()
        x0 = (torch.rand(args.batch, 6) * 2 - 1) * args.train_hw      # shared across perturbations
        x_col_es = sample_collocation(args.es_col, args.zubov_hw)      # shared across perturbations
        eps = torch.randn(args.es_pairs, theta.numel())
        losses = torch.zeros(2 * args.es_pairs)
        for i in range(args.es_pairs):
            for s, sign in enumerate((1.0, -1.0)):
                vector_to_parameters(theta.detach() + sign * args.sigma * eps[i], pert.parameters())
                losses[2 * i + s] = fitness(pert, x0, x_col_es, seed=args.seed * 100003 + it)[0]
        r = centered_ranks(losses)
        g = ((r[0::2] - r[1::2])[:, None] * eps).sum(0) / (2 * args.es_pairs * args.sigma)
        opt_pi.zero_grad(); theta.grad = g; opt_pi.step()
        vector_to_parameters(theta.detach(), policy.parameters())

        if it % args.inner_every == 0:
            li = inner_phase(args.inner_steps)

        if it == 1 or it % args.log_every == 0:
            acc_m, fuel_m = rollout_stats(plant, policy, x0, args)
            vol = doa_volume(W_net, policy, args.doa_level, args.zubov_hw)[0]
            L = args.w_acc * acc_m + args.c_fuel * fuel_m - args.w_doa * vol
            ev = evaluate(plant, policy, x_eval_tr, args)
            print(f"{it:4d} {li[0]:9.2e} {L:8.4f} {acc_m:7.4f} {fuel_m:7.4f} {vol:7.3f} "
                  f"{mean_abs_R():8.4f} {g.norm().item():7.2f} {ev['med_err']:7.4f} {ev['conv']:5.2f} "
                  f"{time.time() - ti:5.1f}")

    tr, ood = evaluate(plant, policy, x_eval_tr, args), evaluate(plant, policy, x_eval_ood, args)
    print(f"\n== final evaluation on plant "
          f"(horizon {args.horizon}, conv tol {args.conv_tol}) ==")
    for name, b, r_ in [("train box", base_tr, tr), ("OOD box", base_ood, ood)]:
        print(f"  {name:9s} LQR only : acc {b['acc']:.4f} fuel {b['fuel']:.4f} "
              f"medErr {b['med_err']:.4f} conv {b['conv']:.2f}")
        print(f"  {'':9s} LQR + pi0: acc {r_['acc']:.4f} fuel {r_['fuel']:.4f} "
              f"medErr {r_['med_err']:.4f} conv {r_['conv']:.2f}")
    print(f"  DOA volume (fraction of [-{args.zubov_hw},{args.zubov_hw}]^6, W<{args.doa_level}): "
          f"{doa_volume(W_net, policy, args.doa_level, args.zubov_hw)[0]:.3f}")
    print(f"  wall time {time.time() - t0:.1f}s")
    torch.save({"policy": policy.state_dict(), "W": W_net.state_dict(), "args": vars(args)}, "zubov_es.pt")


def rollout_stats(plant, policy, x0, args):
    _, acc, fuel = rollout(plant, policy, x0, args.horizon, args.dt, args.clamp)
    return acc.mean().item(), fuel.mean().item()


if __name__ == "__main__":
    main()
