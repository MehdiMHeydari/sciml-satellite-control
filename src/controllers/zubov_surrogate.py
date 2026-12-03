#!/usr/bin/env python3
"""
zubov_surrogate.py -- Team MAMA Zubov-constrained PINN controller
Program 1: differentiable SURROGATE of OrbitZoo, gradient-based outer loop.

Imports nothing from zubov_es.py. The plant is in orbitzoo_adapter.py.

Pipeline
--------
  1. Fit surrogate  xdot = A x + B (u + g(x,u))  (CWH backbone + MLP residual)
     on short random-control orbitzoo_rollout samples, then freeze it.
  2. Inner loop (policy frozen): train the Zubov network W on the surrogate's
     closed-loop field f_cl(x) = xdot(x, u(x)).
  3. Outer loop (W frozen): train pi0 by backprop through RK4 rollouts of the
     surrogate, plus the black-box DOA-volume gradient.
  4. Every --refit_every outer iterations: collect real OrbitZoo transitions
     under the current policy, fine-tune the surrogate, refit W.

Controller:  u(x) = u_max * tanh((u_LQR(x) + pi0(x)) / u_max)
             pi0(x) = pi_max * tanh((net(x) - net(0)) / pi_max), pi_max = u_max/2

Units: CWH frame, nondimensional, mean motion n = 1 (one orbit = 2*pi).

lqr_controller is a continuous-time LQR on the CWH model (weights LQR_Q, LQR_R).

doa_volume is implemented: Sobol Monte Carlo volume plus a rollout-based gradient
(smoothed indicator, dW/dtheta from the Zubov identity along surrogate rollouts).
BLACK BOX: lyapunov_anchor_P is NOT implemented (it raises NotImplementedError);
run with --no_anchor until it is filled in.
With --no_doa, doa_volume is never called: pi0 trains on tracking and fuel only,
so W (still trained) has no influence on the policy.
zubov_residual is the residual of Zubov's equation (Koike & Qian 2026, eq. 4).
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import solve_continuous_are

from orbitzoo_adapter import orbitzoo_rollout


# ============================================================================
#                              BLACK-BOX HOOKS
# ============================================================================

def doa_volume(W_fn, policy, c=0.9, half_width=3.0, *, step_fn, dt, qz, clamp,
               T=30, tau=0.05, n_pts=2 ** 17, max_shell=4096, seed=None):
    """Volume of the domain of attraction {x : W(x) < c}, and its gradient wrt pi0.

    Volume: scrambled-Sobol Monte Carlo, fraction of [-h,h]^6 with W < c. No derivatives.

    Gradient (rollout method). The indicator is smoothed to sigmoid((c - W)/tau).
    W depends on the policy only through training, so dW/dtheta is taken from the
    Zubov equation along closed-loop trajectories (V = 1 - W obeys dV/dt = Psi V):

        W_roll(x0; theta) = 1 - (1 - W_net(x_T)) * exp(-sum_k Psi(x_k) dt),
        x_{k+1} = step_fn(x_k, policy(x_k), dt),  Psi(x) = qz |x|^2.

    Only points in the shell |W - c| < 5 tau contribute, so only those are rolled
    out (at most max_shell of them, subsampled and reweighted). W_net is a frozen
    function of x_T; its own dependence on theta is ignored.

    Input
      W_fn, policy, c, half_width : as before
      step_fn : (x, u, dt) -> x_next, the (differentiable) surrogate step
      dt, qz, clamp : time step, Zubov Q = qz*I, state clamp used after each step
      T       : rollout length for W_roll;  tau : sigmoid width
      n_pts   : Monte Carlo points (power of 2);  max_shell : cap on rolled-out points
    Output
      vol  : float, fraction of the box with W < c
      grad : list of tensors aligned with policy.parameters(), d V_tau / d theta
    """
    params = list(policy.parameters())
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    sob = torch.quasirandom.SobolEngine(6, scramble=True,
                                        seed=None if seed is None else int(seed))
    x = (sob.draw(n_pts) * 2 - 1) * half_width
    with torch.no_grad():
        w0 = W_fn(x)
    vol = (w0 < c).float().mean().item()

    shell = (w0 - c).abs() < 5 * tau
    n_shell = int(shell.sum())
    if n_shell == 0:
        return vol, [torch.zeros_like(p) for p in params]
    xs = x[shell]
    if n_shell > max_shell:
        idx = torch.randperm(n_shell, generator=gen)[:max_shell]
        xs = xs[idx]
    weight = n_shell / (len(xs) * n_pts)        # each kept point stands for n_shell/len(xs) shell points

    # differentiable rollout through the surrogate under the current policy
    xk, psi_int = xs, 0.0
    for _ in range(T):
        psi_int = psi_int + qz * (xk * xk).sum(-1) * dt
        xk = step_fn(xk, policy(xk), dt).clamp(-clamp, clamp)
    w_roll = 1.0 - (1.0 - W_fn(xk)) * torch.exp(-psi_int)
    v_tau = weight * torch.sigmoid((c - w_roll) / tau).sum()

    grads = torch.autograd.grad(v_tau, params, allow_unused=True)
    grads = [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(grads, params)]
    return vol, grads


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
#                            NOMINAL CONTROLLER
# ============================================================================

# LQR cost integral of x^T Q x + u^T R u, Q = LQR_Q * I, R = LQR_R * I.
# Placeholder weights: set them to match the project / comparison baseline.
LQR_Q, LQR_R = 1.0, 1.0
_LQR_K = None                      # gain, computed on first use


def _lqr_gain():
    global _LQR_K
    if _LQR_K is None:
        A, B = cwh_AB()
        Q, R = LQR_Q * np.eye(6), LQR_R * np.eye(3)
        P = solve_continuous_are(A, B, Q, R)
        _LQR_K = torch.as_tensor(np.linalg.solve(R, B.T @ P), dtype=torch.float64)
    return _LQR_K


def lqr_controller(x):
    """Nominal controller u_LQR(x) = -K x.

    Designed on the continuous-time, unconstrained CWH model; it does not account
    for the control hold dt or for the u_max limit applied in Policy.

    Input  x : (N,6) tensor, relative state in the CWH frame
    Output u_LQR : (N,3) tensor, Cartesian thrust in the CWH frame
    Torch-differentiable in x (the outer loop backprops through it).
    """
    return -x @ _lqr_gain().to(x.dtype).T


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
        """RK4 with zero-order hold on u (the plant also holds u over dt)."""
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
    """Metrics on the plant. Failed runs score fail_penalty and never count as converged."""
    X, U, valid = plant(policy, x0, args.horizon, args.dt, limit=args.clamp)
    ok = valid.all(1)
    acc = (safe_norm(X[:, 1:]) * args.dt).sum(1)
    acc[~ok] = args.fail_penalty
    fuel = (safe_norm(U) * args.dt).sum(1)
    err = X[:, -1].norm(dim=1)
    err[~ok] = float("inf")
    return dict(acc=acc.mean().item(),
                fuel=fuel[ok].mean().item() if ok.any() else float("nan"),   # successful runs only
                med_err=err.median().item(),
                conv=(err < args.conv_tol).float().mean().item(),
                fail=(~ok).float().mean().item())


def transitions(X, U, valid, hw):
    """Successful (x, u, x_next) steps inside the surrogate's working box."""
    x, u, xn = X[:, :-1][valid], U[valid], X[:, 1:][valid]
    keep = (x.abs().amax(1) <= hw) & (xn.abs().amax(1) <= 1.5 * hw)
    return x[keep], u[keep], xn[keep]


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
    a("--surr_samples", type=int, default=20000, help="initial plant steps before filtering")
    a("--init_horizon", type=int, default=10, help="length of the initial random-control rollouts")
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
    a("--doa_T", type=int, default=30, help="rollout steps for the DOA gradient (W_roll)")
    a("--doa_tau", type=float, default=0.05, help="sigmoid width of the smoothed DOA indicator")
    a("--doa_pts", type=int, default=2 ** 17, help="Sobol points for the DOA volume")
    a("--doa_shell_max", type=int, default=4096, help="max shell points rolled out per gradient")
    # outer loop
    a("--n_outer", type=int, default=200)
    a("--batch", type=int, default=256)
    a("--train_hw", type=float, default=1.0)
    a("--ood_hw", type=float, default=3.0)
    a("--lr_pi", type=float, default=1e-3)
    a("--w_acc", type=float, default=1.0)
    a("--c_fuel", type=float, default=0.3)
    a("--w_doa", type=float, default=1.0)
    a("--no_doa", action="store_true",
      help="never call doa_volume; train pi0 without the DOA objective")
    a("--grad_clip", type=float, default=5.0)
    a("--conv_tol", type=float, default=0.1)
    a("--fail_penalty", type=float, default=1000.0,
      help="acc score of a failed run; keep above any successful acc")
    a("--log_every", type=int, default=10)
    a("--eval_starts", type=int, default=32,
      help="plant starts for progress checks (first N of the train-box evaluation set)")
    a("--final_eval_starts", type=int, default=512,
      help="plant starts per box for the baseline and final comparisons")
    ##########################################################################
    ###  ADDED: --starts_file loads saved evaluation starts shared with koopman_lqr.py.
    ###  It changes only what is evaluated, not training. Keep --final_eval_starts
    ###  unchanged between runs: it still sets how many random numbers are drawn.
    ##########################################################################
    a("--starts_file", type=str, default="",
      help="shared evaluation starts from make_starts.py (validation or test set)")
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    args = ap.parse_args()
    if not 1 <= args.eval_starts <= args.final_eval_starts:
        ap.error("need 1 <= --eval_starts <= --final_eval_starts")
    if args.no_anchor:
        args.w_anchor = 0.0
    if args.no_doa:
        args.w_doa = 0.0

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    plant = orbitzoo_rollout
    print("== zubov_surrogate.py")
    if args.no_doa:
        print("DOA objective OFF (--no_doa): W does not affect the policy")
    t0 = time.time()

    # ---------------- 1. initial surrogate fit ----------------
    n_roll = args.surr_samples // args.init_horizon
    x0 = (torch.rand(n_roll, 6) * 2 - 1) * args.zubov_hw
    random_u = lambda x: (torch.rand(len(x), 3) * 2 - 1) * args.u_max
    data = list(transitions(*plant(random_u, x0, args.init_horizon, args.dt, limit=args.clamp),
                            args.zubov_hw))
    X, U, Xn = data
    print(f"[surrogate] {len(X)} initial transitions from {n_roll} rollouts")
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

    x_eval_tr = (torch.rand(args.final_eval_starts, 6) * 2 - 1) * args.train_hw
    x_eval_ood = (torch.rand(args.final_eval_starts, 6) * 2 - 1) * args.ood_hw
    ##########################################################################
    ###  ADDED: replace the random evaluation starts with the shared ones. The random
    ###  draws above are kept, so training is identical with or without this.
    ##########################################################################
    if args.starts_file:
        from make_starts import load_starts
        x_eval_tr, x_eval_ood = map(torch.from_numpy,
                                    load_starts(args.starts_file, args.train_hw, args.ood_hw))
        if args.eval_starts > len(x_eval_tr):
            raise ValueError("--eval_starts is larger than the number of starts in --starts_file")
        print(f"evaluation starts from {args.starts_file}")
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    x_eval_prog = x_eval_tr[:args.eval_starts]          # same starts at every progress check
    base_tr, base_ood = evaluate(plant, lqr_only, x_eval_tr, args), evaluate(plant, lqr_only, x_eval_ood, args)

    def volume():
        """(vol, grad) from doa_volume, or (None, None) with --no_doa."""
        if args.no_doa:
            return None, None
        return doa_volume(W_net, policy, args.doa_level, args.zubov_hw,
                          step_fn=surr.step, dt=args.dt, qz=args.qz, clamp=args.clamp,
                          T=args.doa_T, tau=args.doa_tau, n_pts=args.doa_pts,
                          max_shell=args.doa_shell_max)

    def show(vol):
        return "n/a" if vol is None else f"{vol:.3f}"

    li = inner_phase(args.inner_warmup)
    print(f"[warmup] inner loss {li[0]:.3e} (R^2 {li[1]:.3e}, anchor {li[2]:.3e}) "
          f"| DOA vol {show(volume()[0])}")

    # ---------------- 3. alternate outer / inner ----------------
    print(f"medErr and conv below use {args.eval_starts} train-box starts; "
          ##########################################################################
          ###  CHANGED: print the number of starts actually used.
          ###  Old line(s), commented out:
          ##########################################################################
          # f"baseline and final use {args.final_eval_starts} per box")
          f"baseline and final use {len(x_eval_tr)} per box")
          ###  END OF ADDED / CHANGED BLOCK  #######################################
    print(f"{'it':>4} {'L_in':>9} {'L_out':>8} {'acc':>7} {'fuel':>7} {'DOAvol':>7} "
          f"{'mean|R|':>8} {'|grad|':>7} {'medErr':>7} {'conv':>5}")
    for it in range(1, args.n_outer + 1):
        x0 = (torch.rand(args.batch, 6) * 2 - 1) * args.train_hw
        _, acc, fuel = rollout(surr.step, policy, x0, args.horizon, args.dt, args.clamp)
        loss_track = args.w_acc * acc.mean() + args.c_fuel * fuel.mean()
        vol, vgrad = volume()
        loss = loss_track
        if vgrad is not None and args.w_doa > 0:
            # inject the black-box gradient: d/dtheta sum(g*theta) = g
            loss = loss - args.w_doa * sum((g.detach() * p).sum()
                                           for g, p in zip(param_list(vgrad, policy), policy.parameters()))
        opt_pi.zero_grad(); loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip).item()
        opt_pi.step()
        L_out = loss_track.item() - (0.0 if vol is None else args.w_doa * vol)

        if args.refit_every and it % args.refit_every == 0:
            with torch.no_grad():
                h = args.refit_starts // 2
                xs = torch.cat([(torch.rand(h, 6) * 2 - 1) * args.train_hw,
                                (torch.rand(args.refit_starts - h, 6) * 2 - 1) * args.ood_hw])
                Xr, Ur, valid = plant(policy, xs, args.horizon, args.dt, limit=args.clamp)
                ok = valid.all(1)
                xsT, _, _ = rollout(surr.step, policy, xs, args.horizon, args.dt, args.clamp)
                gap_before = (xsT[ok] - Xr[ok, -1]).norm(dim=1).median().item()   # nan if all fail
            new = transitions(Xr, Ur, valid, args.zubov_hw)
            data[:] = [torch.cat([old, add]) for old, add in zip(data, new)]
            err = fit_surrogate(args.refit_steps)
            with torch.no_grad():
                xsT, _, _ = rollout(surr.step, policy, xs, args.horizon, args.dt, args.clamp)
                gap_after = (xsT[ok] - Xr[ok, -1]).norm(dim=1).median().item()
            li = inner_phase(args.refit_inner)
            print(f"[refit @ {it}] +{len(new[0])} transitions (total {len(data[0])}) | "
                  f"failed rollouts {int((~ok).sum())} | "
                  f"one-step err {err:.4f} | surrogate-vs-OrbitZoo median final-state gap "
                  f"{gap_before:.4f} -> {gap_after:.4f}")
        elif it % args.inner_every == 0:
            li = inner_phase(args.inner_steps)

        if it == 1 or it % args.log_every == 0:
            ev = evaluate(plant, policy, x_eval_prog, args)
            print(f"{it:4d} {li[0]:9.2e} {L_out:8.4f} {acc.mean().item():7.4f} {fuel.mean().item():7.4f} "
                  f"{show(vol):>7} {mean_abs_R():8.4f} {gnorm:7.3f} {ev['med_err']:7.4f} {ev['conv']:5.2f}")

    # ---------------- 4. final evaluation on the REAL plant ----------------
    tr, ood = evaluate(plant, policy, x_eval_tr, args), evaluate(plant, policy, x_eval_ood, args)
    print(f"\n== final evaluation on plant "
          f"(horizon {args.horizon}, conv tol {args.conv_tol}) ==")
    ##########################################################################
    ###  CHANGED (rename): box labels, same as koopman_lqr.py.
    ###  Old line(s), commented out:
    ##########################################################################
    # for name, b, r in [("train box", base_tr, tr), ("OOD box", base_ood, ood)]:
    for name, b, r in [("near box", base_tr, tr), ("far box", base_ood, ood)]:
    ###  END OF ADDED / CHANGED BLOCK  #######################################
        print(f"  {name:9s} LQR only : acc {b['acc']:.4f} fuel {b['fuel']:.4f} "
              f"medErr {b['med_err']:.4f} conv {b['conv']:.2f} fail {b['fail']:.2f}")
        print(f"  {'':9s} LQR + pi0: acc {r['acc']:.4f} fuel {r['fuel']:.4f} "
              f"medErr {r['med_err']:.4f} conv {r['conv']:.2f} fail {r['fail']:.2f}")
    print(f"  DOA volume (fraction of [-{args.zubov_hw},{args.zubov_hw}]^6, W<{args.doa_level}): "
          f"{show(volume()[0])}")
    print(f"  wall time {time.time() - t0:.1f}s")
    torch.save({"policy": policy.state_dict(), "W": W_net.state_dict(),
                "surrogate": surr.state_dict(), "args": vars(args)}, "zubov_surrogate.pt")


if __name__ == "__main__":
    main()
