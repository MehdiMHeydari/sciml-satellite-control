#!/usr/bin/env python3
"""
zubov_surrogate.py -- Team MAMA Zubov-constrained PINN controller
Program 1: differentiable SURROGATE of OrbitZoo, gradient-based outer loop.

Standalone: imports nothing from zubov_es.py.

Pipeline
--------
  1. Fit surrogate  xdot = A x + B (u + g(x,u))  (CWH backbone + MLP residual)
     on black-box orbitzoo_step samples, then freeze it.
  2. Inner loop (policy frozen): train the Zubov network W on the surrogate's
     closed-loop field f_cl(x) = xdot(x, u(x)).
  3. Outer loop (W frozen): train pi0 by backprop through RK4 rollouts of the
     surrogate, plus the black-box DOA-volume gradient.
  4. Every --refit_every outer iterations: collect real OrbitZoo transitions
     under the current policy, fine-tune the surrogate, refit W.

Controller:  u(x) = u_max * tanh((u_LQR(x) + pi0(x)) / u_max)
             pi0(x) = pi_max * tanh((net(x) - net(0)) / pi_max), pi_max = u_max/2

Units: CWH frame, nondimensional, mean motion n = 1 (one orbit = 2*pi).

BLACK BOXES: orbitzoo_step, lqr_controller, doa_volume and lyapunov_anchor_P
are NOT implemented (they raise NotImplementedError). Fill them in before running.
zubov_residual is the residual of Zubov's equation (Koike & Qian 2026, eq. 4).
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn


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
    Must be torch-differentiable in x (the outer loop backprops through it).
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
#                                 DYNAMICS
# ============================================================================

def cwh_AB(n=1.0):
    A = np.zeros((6, 6)); A[0:3, 3:6] = np.eye(3)
    A[3, 0] = 3 * n * n; A[3, 4] = 2 * n; A[4, 3] = -2 * n; A[5, 2] = -n * n
    B = np.zeros((6, 3)); B[3:, :] = np.eye(3)
    return A, B


def _cwh_torch(dtype):
    A, B = cwh_AB()
    return torch.as_tensor(A, dtype=dtype), torch.as_tensor(B, dtype=dtype)


def safe_norm(v):
    return torch.sqrt((v * v).sum(-1) + 1e-12)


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

    def __init__(self, u_max, hidden=64, zero_init=False):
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


class Surrogate(nn.Module):
    """xdot = A x + B (u + g([x,u])), CWH backbone + learned residual MLP g."""

    def __init__(self, hidden=64):
        super().__init__()
        A, B = _cwh_torch(torch.float32)
        self.register_buffer("A", A); self.register_buffer("B", B)
        self.g = mlp([9, hidden, hidden, 3])
        self.g[-1].weight.data.zero_(); self.g[-1].bias.data.zero_()

    def xdot(self, x, u):
        return x @ self.A.T + (u + self.g(torch.cat([x, u], 1))) @ self.B.T

    def step(self, x, u, dt):
        """RK4 with zero-order hold on u (same convention as the plant)."""
        k1 = self.xdot(x, u); k2 = self.xdot(x + 0.5 * dt * k1, u)
        k3 = self.xdot(x + 0.5 * dt * k2, u); k4 = self.xdot(x + dt * k3, u)
        return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    def freeze(self, frozen=True):
        for p in self.parameters():
            p.requires_grad_(not frozen)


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
    anc_val = 0.0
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

def rollout(step_fn, policy, x0, H, dt, clamp):
    """Returns final state, integral |x| dt and integral |u| dt per start."""
    x, acc, fuel = x0, 0.0, 0.0
    for _ in range(H):
        u = policy(x)
        fuel = fuel + safe_norm(u) * dt
        x = step_fn(x, u, dt).clamp(-clamp, clamp)
        acc = acc + safe_norm(x) * dt
    return x, acc, fuel


@torch.no_grad()
def evaluate(plant, policy, x0, args):
    xT, acc, fuel = rollout(plant, policy, x0, args.horizon, args.dt, args.clamp)
    err = xT.norm(dim=1)
    return dict(acc=acc.mean().item(), fuel=fuel.mean().item(),
                med_err=err.median().item(), conv=(err < args.conv_tol).float().mean().item())


def param_list(grad, policy):
    """Accept the DOA gradient either as a list aligned with params or as a flat vector."""
    params = list(policy.parameters())
    if torch.is_tensor(grad) and grad.dim() == 1:
        out, i = [], 0
        for p in params:
            out.append(grad[i:i + p.numel()].view_as(p)); i += p.numel()
        return out
    return list(grad)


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
    a("--horizon", type=int, default=80)
    a("--clamp", type=float, default=50.0)
    a("--hidden", type=int, default=64)
    # surrogate
    a("--surr_samples", type=int, default=20000)
    a("--surr_steps", type=int, default=3000)
    a("--surr_lr", type=float, default=1e-3)
    a("--refit_every", type=int, default=50, help="0 = never refit")
    a("--refit_starts", type=int, default=128)
    a("--refit_steps", type=int, default=500)
    a("--refit_inner", type=int, default=200)
    # Zubov / inner loop
    a("--qz", type=float, default=0.05, help="Qz = qz * I")
    a("--n_col", type=int, default=4096)
    a("--zubov_hw", type=float, default=3.0)
    a("--w_anchor", type=float, default=10.0)
    a("--anchor_radius", type=float, default=0.1)
    a("--no_anchor", action="store_true")
    a("--lr_w", type=float, default=1e-3)
    a("--inner_warmup", type=int, default=1500)
    a("--inner_every", type=int, default=10)
    a("--inner_steps", type=int, default=100)
    a("--doa_level", type=float, default=0.9)
    # outer loop
    a("--n_outer", type=int, default=200)
    a("--batch", type=int, default=256)
    a("--train_hw", type=float, default=1.0)
    a("--ood_hw", type=float, default=3.0)
    a("--lr_pi", type=float, default=1e-3)
    a("--w_acc", type=float, default=1.0)
    a("--c_fuel", type=float, default=0.3)
    a("--w_doa", type=float, default=1.0)
    a("--grad_clip", type=float, default=5.0)
    a("--conv_tol", type=float, default=0.1)
    a("--log_every", type=int, default=10)
    args = ap.parse_args()
    if args.no_anchor:
        args.w_anchor = 0.0

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    plant = orbitzoo_step
    print("== zubov_surrogate.py")
    t0 = time.time()

    # ---------------- 1. initial surrogate fit ----------------
    X = (torch.rand(args.surr_samples, 6) * 2 - 1) * args.zubov_hw
    U = (torch.rand(args.surr_samples, 3) * 2 - 1) * args.u_max
    Xn = plant(X, U, args.dt).float()
    data = [X, U, Xn]
    surr = Surrogate()

    def fit_surrogate(steps):
        surr.freeze(False)
        opt = torch.optim.Adam(surr.g.parameters(), lr=args.surr_lr)
        Xa, Ua, Xna = data
        for _ in range(steps):
            idx = torch.randint(0, len(Xa), (1024,))
            pred = surr.step(Xa[idx], Ua[idx], args.dt)
            loss = ((pred - Xna[idx]) ** 2).sum(1).mean() / args.dt ** 2
            opt.zero_grad(); loss.backward(); opt.step()
        surr.freeze(True)
        with torch.no_grad():
            Xa, Ua, Xna = data
            err = ((surr.step(Xa, Ua, args.dt) - Xna).norm(dim=1) / args.dt).mean().item()
        return err

    with torch.no_grad():
        err_cwh = ((surr.step(X, U, args.dt) - Xn).norm(dim=1) / args.dt).mean().item()
    err_fit = fit_surrogate(args.surr_steps)
    print(f"[surrogate] one-step xdot error: pure CWH {err_cwh:.4f} -> fitted {err_fit:.4f}")

    # ---------------- 2. networks ----------------
    policy = Policy(args.u_max, args.hidden)
    lqr_only = Policy(args.u_max, args.hidden, zero_init=True)        # pi0 == 0 baseline
    W_net = ZubovNet()
    opt_pi = torch.optim.Adam(policy.parameters(), lr=args.lr_pi)
    opt_W = torch.optim.Adam(W_net.parameters(), lr=args.lr_w)

    def f_cl(x):
        with torch.no_grad():
            return surr.xdot(x, policy(x))

    def inner_phase(steps):
        x_col = sample_collocation(args.n_col, args.zubov_hw)
        f_col = f_cl(x_col)
        P = None
        if args.w_anchor > 0:
            fz = lambda z: surr.xdot(z[None], policy(z[None]))[0]
            A_cl = torch.autograd.functional.jacobian(fz, torch.zeros(6)).numpy()
            P = lyapunov_anchor_P(A_cl.astype(np.float64), args.qz)
        return train_W(W_net, opt_W, x_col, f_col, steps, args, P)

    def mean_abs_R():
        x = sample_collocation(args.n_col, args.zubov_hw)
        return zubov_residual(W_net, x, f_cl(x), args.qz, False).abs().mean().item()

    x_eval_tr = (torch.rand(512, 6) * 2 - 1) * args.train_hw
    x_eval_ood = (torch.rand(512, 6) * 2 - 1) * args.ood_hw
    base_tr, base_ood = evaluate(plant, lqr_only, x_eval_tr, args), evaluate(plant, lqr_only, x_eval_ood, args)

    li = inner_phase(args.inner_warmup)
    print(f"[warmup] inner loss {li[0]:.3e} (R^2 {li[1]:.3e}, anchor {li[2]:.3e}) "
          f"| DOA vol {doa_volume(W_net, policy, args.doa_level, args.zubov_hw)[0]:.3f}")

    # ---------------- 3. alternate outer / inner ----------------
    print(f"{'it':>4} {'L_in':>9} {'L_out':>8} {'acc':>7} {'fuel':>7} {'DOAvol':>7} "
          f"{'mean|R|':>8} {'|grad|':>7} {'medErr':>7} {'conv':>5}")
    for it in range(1, args.n_outer + 1):
        x0 = (torch.rand(args.batch, 6) * 2 - 1) * args.train_hw
        _, acc, fuel = rollout(surr.step, policy, x0, args.horizon, args.dt, args.clamp)
        loss_track = args.w_acc * acc.mean() + args.c_fuel * fuel.mean()
        vol, vgrad = doa_volume(W_net, policy, args.doa_level, args.zubov_hw)
        loss = loss_track
        if vgrad is not None and args.w_doa > 0:
            # inject the black-box gradient: d/dtheta sum(g*theta) = g
            loss = loss - args.w_doa * sum((g.detach() * p).sum()
                                           for g, p in zip(param_list(vgrad, policy), policy.parameters()))
        opt_pi.zero_grad(); loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip).item()
        opt_pi.step()
        L_out = loss_track.item() - args.w_doa * vol

        if args.refit_every and it % args.refit_every == 0:
            with torch.no_grad():
                h = args.refit_starts // 2
                xs = torch.cat([(torch.rand(h, 6) * 2 - 1) * args.train_hw,
                                (torch.rand(args.refit_starts - h, 6) * 2 - 1) * args.ood_hw])
                xr, Xs, Us, Xns = xs, [], [], []
                for _ in range(args.horizon):
                    u = policy(xr); xn = plant(xr, u, args.dt).float()
                    Xs.append(xr); Us.append(u); Xns.append(xn)
                    xr = xn.clamp(-args.clamp, args.clamp)
                xsT, _, _ = rollout(surr.step, policy, xs, args.horizon, args.dt, args.clamp)
                gap_before = (xsT - xr).norm(dim=1).median().item()
                # keep only transitions inside the surrogate's working box
                Xs, Us, Xns = torch.cat(Xs), torch.cat(Us), torch.cat(Xns)
                keep = (Xs.abs().amax(1) <= args.zubov_hw) & (Xns.abs().amax(1) <= args.zubov_hw * 1.5)
            data[0] = torch.cat([data[0], Xs[keep]]); data[1] = torch.cat([data[1], Us[keep]])
            data[2] = torch.cat([data[2], Xns[keep]])
            err = fit_surrogate(args.refit_steps)
            with torch.no_grad():
                xsT, _, _ = rollout(surr.step, policy, xs, args.horizon, args.dt, args.clamp)
                gap_after = (xsT - xr).norm(dim=1).median().item()
            li = inner_phase(args.refit_inner)
            print(f"[refit @ {it}] +{int(keep.sum())} transitions (total {len(data[0])}) | "
                  f"one-step err {err:.4f} | surrogate-vs-OrbitZoo median final-state gap "
                  f"{gap_before:.4f} -> {gap_after:.4f}")
        elif it % args.inner_every == 0:
            li = inner_phase(args.inner_steps)

        if it == 1 or it % args.log_every == 0:
            ev = evaluate(plant, policy, x_eval_tr, args)
            print(f"{it:4d} {li[0]:9.2e} {L_out:8.4f} {acc.mean().item():7.4f} {fuel.mean().item():7.4f} "
                  f"{vol:7.3f} {mean_abs_R():8.4f} {gnorm:7.3f} {ev['med_err']:7.4f} {ev['conv']:5.2f}")

    # ---------------- 4. final evaluation on the REAL plant ----------------
    tr, ood = evaluate(plant, policy, x_eval_tr, args), evaluate(plant, policy, x_eval_ood, args)
    print(f"\n== final evaluation on plant "
          f"(horizon {args.horizon}, conv tol {args.conv_tol}) ==")
    for name, b, r in [("train box", base_tr, tr), ("OOD box", base_ood, ood)]:
        print(f"  {name:9s} LQR only : acc {b['acc']:.4f} fuel {b['fuel']:.4f} "
              f"medErr {b['med_err']:.4f} conv {b['conv']:.2f}")
        print(f"  {'':9s} LQR + pi0: acc {r['acc']:.4f} fuel {r['fuel']:.4f} "
              f"medErr {r['med_err']:.4f} conv {r['conv']:.2f}")
    print(f"  DOA volume (fraction of [-{args.zubov_hw},{args.zubov_hw}]^6, W<{args.doa_level}): "
          f"{doa_volume(W_net, policy, args.doa_level, args.zubov_hw)[0]:.3f}")
    print(f"  wall time {time.time() - t0:.1f}s")
    torch.save({"policy": policy.state_dict(), "W": W_net.state_dict(),
                "surrogate": surr.state_dict(), "args": vars(args)}, "zubov_surrogate.pt")


if __name__ == "__main__":
    main()
