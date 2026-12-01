#!/usr/bin/env python3
"""
koopman_lqr.py -- Classical Koopman LQR for relative-motion station-keeping.

Extended dynamic mode decomposition with control (EDMDc), then a discrete
linear quadratic regulator on the lifted model. No neural dictionary.

Pipeline
--------
  1. Collect one-step pairs (x, u, x_next) from the plant.
  2. Lift x with monomials of total degree 1..degree. There is no constant
     term, so psi(0) = 0 and the origin stays an equilibrium.
  3. Scale each observable by its training-set standard deviation and fit
         z_{k+1} = A z_k + B u_k
     by ridge least squares. This is the one-step predictor.
  4. Discrete LQR on a control model that keeps those physical-state rows
     and does not propagate higher monomials as their own states. They are
     algebraic functions of x, and the controller rebuilds them from the
     measured state every step. Leaving the fitted higher-monomial block in
     the Riccati treats that block as an independent unstable system and
     the gain saturates. See `control_matrices`.
  5. Saturate like the PINN controller:
         u(x) = u_max * tanh((-K z) / u_max).

Units match zubov_surrogate.py: CWH frame, nondimensional, mean motion n = 1
(one orbit = 2*pi). State is [x, y, z, vx, vy, vz], thrust is [ux, uy, uz].

The default plant is the nonlinear circular-chief relative dynamics. Its
linearization at the origin is the Clohessy-Wiltshire-Hill model, plus an
optional linear drag. `--plant cwh` uses that linear model alone.
`--plant orbitzoo` uses the Orekit plant through orbitzoo_adapter.py: data
comes from short random-control rollouts, and evaluation runs full closed-loop
rollouts. The default state box, clamp and cost weights were chosen for the
built-in plant, so set them explicitly for this one.
"""
##########################################################################
###  CHANGED: the docstring paragraph about --plant orbitzoo (just above) is new.
###  The line it replaced is kept here, commented out:
##########################################################################
# `--plant orbitzoo` calls orbitzoo_step, which is still a hook.
###  END OF ADDED / CHANGED BLOCK  #######################################
from __future__ import annotations

import argparse
import itertools

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import solve_discrete_are


N_STATE = 6
N_CONTROL = 3


# ============================================================================
#                                 PLANT
# ============================================================================

def cwh_AB(n=1.0):
    """Continuous CWH matrices. Same arrangement as zubov_surrogate.cwh_AB."""
    A = np.zeros((N_STATE, N_STATE))
    A[0:3, 3:6] = np.eye(3)
    A[3, 0] = 3 * n * n
    A[3, 4] = 2 * n
    A[4, 3] = -2 * n
    A[5, 2] = -(n * n)
    B = np.zeros((N_STATE, N_CONTROL))
    B[3:, :] = np.eye(N_CONTROL)
    return A, B


_CWH_A, _CWH_B = cwh_AB(1.0)
_CWH_A_T = torch.tensor(_CWH_A, dtype=torch.float64)
_CWH_B_T = torch.tensor(_CWH_B, dtype=torch.float64)


def cwh_xdot(x, u):
    """x, u float64 tensors shaped (N, 6) and (N, 3)."""
    return x @ _CWH_A_T.T + u @ _CWH_B_T.T


def nonlinear_xdot(x, u, drag=0.0, n=1.0, r0=1.0):
    """Exact relative dynamics of a circular chief, plus linear drag.

    With drag = 0 the Jacobian at the origin is cwh_AB(n). Position is in
    units of the chief radius r0, so |x| must stay well below 1.
    """
    mu = (n * n) * (r0 ** 3)
    pos = x[:, :3].clone()
    pos[:, 0] = pos[:, 0] + r0
    r2 = (pos * pos).sum(dim=1, keepdim=True).clamp_min(1e-8)
    grav = -mu * pos / r2.pow(1.5)
    vx, vy, vz = x[:, 3], x[:, 4], x[:, 5]
    ax = 2.0 * n * vy + (n * n) * pos[:, 0] + grav[:, 0] - drag * vx + u[:, 0]
    ay = -2.0 * n * vx + (n * n) * x[:, 1] + grav[:, 1] - drag * vy + u[:, 1]
    az = grav[:, 2] - drag * vz + u[:, 2]
    return torch.stack([vx, vy, vz, ax, ay, az], dim=1)


def rk4_step(xdot, x, u, dt):
    """Zero-order hold on u. Returns x advanced by dt, in the dtype of x."""
    dtype = x.dtype
    x64, u64 = x.double(), u.double()
    k1 = xdot(x64, u64)
    k2 = xdot(x64 + 0.5 * dt * k1, u64)
    k3 = xdot(x64 + 0.5 * dt * k2, u64)
    k4 = xdot(x64 + dt * k3, u64)
    return (x64 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).to(dtype)


def make_plant(kind, drag):
    """plant(x, u, dt) -> x_next, batched torch tensors. Matches orbitzoo_step."""
    if kind == "cwh":
        return lambda x, u, dt: rk4_step(cwh_xdot, x, u, dt)
    if kind == "nonlinear":
        return lambda x, u, dt: rk4_step(lambda xx, uu: nonlinear_xdot(xx, uu, drag=drag), x, u, dt)
    if kind == "orbitzoo":
        ##########################################################################
        ###  CHANGED: orbitzoo has no one-step plant. Returning None tells the rest of
        ###  the file to use full rollouts through orbitzoo_adapter.py instead.
        ##########################################################################
        # return orbitzoo_step
        return None
        ###  END OF ADDED / CHANGED BLOCK  #######################################
    raise ValueError(f"unknown plant {kind!r}")


##########################################################################
###  CHANGED: switched with orbitzoo_adapter.py and used rollouts instead of steps to use simulate.py
##########################################################################
# def orbitzoo_step(x, u, dt):
    # """Hook for the OrbitZoo / Orekit plant. Same contract as in zubov_es.py.
#
    # x : (N, 6) relative state, u : (N, 3) thrust, dt : float.
    # Returns x_next with the same shape, frame, and units.
    # """
    # raise NotImplementedError("Fill in orbitzoo_step() before using --plant orbitzoo")
###  END OF ADDED / CHANGED BLOCK  #######################################


##########################################################################
###  ADDED: collect_orbitzoo and to_pairs. They gather Orekit training data
###  as short random-control rollouts and turn them into (x, u, x_next).
###  orbitzoo_adapter is imported inside the function, so the built-in plants
###  never load Orekit.
##########################################################################
def collect_orbitzoo(n_samples, hw, u_max, dt, clamp, generator, H=10):
    """Short random-control Orekit rollouts. n_samples counts plant steps before filtering."""
    from orbitzoo_adapter import orbitzoo_rollout
    x0, _ = sample_xu(n_samples // H, hw, u_max, generator)
    random_u = lambda x: sample_xu(len(x), hw, u_max, generator)[1]
    return orbitzoo_rollout(random_u, x0.float(), H, dt, limit=clamp)


def to_pairs(X, U, valid, hw):
    """Successful steps inside the working box, as numpy (x, u, x_next)."""
    x, u, xn = X[:, :-1][valid], U[valid], X[:, 1:][valid]
    keep = (x.abs().amax(1) <= hw) & (xn.abs().amax(1) <= 1.5 * hw)
    return tuple(a[keep].double().numpy() for a in (x, u, xn))
###  END OF ADDED / CHANGED BLOCK  #######################################


def _jacobian(xdot, eps=1e-6):
    J = np.zeros((N_STATE, N_STATE))
    u = torch.zeros(1, N_CONTROL, dtype=torch.float64)
    for i in range(N_STATE):
        e = torch.zeros(1, N_STATE, dtype=torch.float64)
        e[0, i] = eps
        J[:, i] = ((xdot(e, u) - xdot(-e, u)) / (2.0 * eps)).numpy().ravel()
    return J


def assert_nonlinear_linearizes_to_cwh():
    J = _jacobian(lambda x, u: nonlinear_xdot(x, u, drag=0.0))
    err = np.max(np.abs(J - _CWH_A))
    if err > 1e-6:
        raise RuntimeError(f"nonlinear plant does not linearize to CWH (max abs error {err:.3e})")


# ============================================================================
#                              OBSERVABLES
# ============================================================================

def monomial_powers(degree, n=N_STATE):
    """Exponents of all monomials with total degree 1..degree. Shape (n_obs, n).

    Degree 1 is the identity, in state order, so psi[:, :n] recovers x.
    """
    if degree < 1:
        raise ValueError("degree must be >= 1")
    rows = []
    for d in range(1, degree + 1):
        for comb in itertools.combinations_with_replacement(range(n), d):
            e = np.zeros(n, dtype=np.int64)
            for i in comb:
                e[i] += 1
            rows.append(e)
    powers = np.stack(rows)
    if not np.array_equal(powers[:n], np.eye(n, dtype=np.int64)):
        raise RuntimeError("degree-1 block is not the identity; Q indexing would be wrong")
    return powers


def lift_numpy(x, powers):
    """x (N, 6) float array -> psi (N, n_obs). psi(0) = 0."""
    psi = np.ones((x.shape[0], powers.shape[0]), dtype=np.float64)
    for i in range(x.shape[1]):
        exp = powers[:, i]
        emax = int(exp.max())
        if emax == 0:
            continue
        col = x[:, i]
        acc = np.ones(x.shape[0], dtype=np.float64)
        contrib = np.ones_like(psi)
        for e in range(1, emax + 1):
            acc = acc * col
            mask = exp == e
            if np.any(mask):
                contrib[:, mask] = acc[:, None]
        psi *= contrib
    return psi


def lift_torch(x, powers):
    """x (N, 6) tensor, powers (n_obs, 6) long tensor -> psi (N, n_obs)."""
    psi = torch.ones(x.shape[0], powers.shape[0], dtype=x.dtype, device=x.device)
    for i in range(x.shape[1]):
        exp = powers[:, i]
        emax = int(exp.max())
        if emax == 0:
            continue
        col = x[:, i]
        acc = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
        contrib = torch.ones_like(psi)
        for e in range(1, emax + 1):
            acc = acc * col
            mask = exp == e
            if bool(mask.any()):
                contrib[:, mask] = acc.unsqueeze(1)
        psi = psi * contrib
    return psi


# ============================================================================
#                            FIT AND DISCRETE LQR
# ============================================================================

def sample_xu(n, hw, u_max, generator):
    """Half the states fill the box, half sit near the origin. Thrust in [-u_max, u_max]."""
    n_near = n // 2
    x_box = (torch.rand(n - n_near, N_STATE, generator=generator) * 2.0 - 1.0) * hw
    x_near = (torch.randn(n_near, N_STATE, generator=generator) * (0.25 * hw)).clamp(-hw, hw)
    x = torch.cat([x_box, x_near], dim=0)
    u = (torch.rand(n, N_CONTROL, generator=generator) * 2.0 - 1.0) * u_max
    quiet = torch.rand(n, generator=generator) < 0.5
    u[quiet] *= 0.25
    perm = torch.randperm(n, generator=generator)
    return x[perm].double(), u[perm].double()


def collect_pairs(plant, n, hw, u_max, dt, generator):
    x, u = sample_xu(n, hw, u_max, generator)
    x_next = plant(x, u, dt).double()
    if not torch.isfinite(x_next).all():
        raise RuntimeError("plant returned a non-finite state; shrink --train_hw")
    return x.numpy(), u.numpy(), x_next.numpy()


def fit_ab(z, u, z_next, ridge):
    """Ridge least squares for z_next ≈ z @ A.T + u @ B.T."""
    g = np.hstack([z, u])
    p = g.shape[1]
    rhs = g.T @ z_next
    gram = g.T @ g
    if ridge > 0.0:
        gram.flat[:: p + 1] += ridge
    try:
        w = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(g, z_next, rcond=None)[0]
    n_z = z.shape[1]
    return w[:n_z].T, w[n_z:].T


def control_matrices(A, B, decay):
    """Riccati model: physical rows of the EDMDc fit, higher monomials slaved.

    The first six observables are the state, so the first six rows of A and B
    are the linear map x |-> x_next in scaled coordinates. Higher monomials
    are rebuilt from x at every control step. Their fitted free response is
    not an invariant subspace once thrust is present (products of x and u
    leak into it), and that block is typically unstable. An infinite-horizon
    Riccati then spends a large gain trying to stabilize coordinates that are
    not independent states.

    The control model keeps the identified effect of the monomials on the
    next physical state and gives the monomials no dynamics of their own and
    no control authority. `decay` in [0, 1) lets a monomial persist in the
    Riccati's internal model; 0 means it is used for the current step only.
    """
    if not 0.0 <= decay < 1.0:
        raise ValueError("feature_decay must lie in [0, 1) so the monomial block stays stable")
    A_c = np.array(A, copy=True)
    B_c = np.array(B, copy=True)
    n_extra = A.shape[0] - N_STATE
    if n_extra > 0:
        A_c[N_STATE:, :] = 0.0
        A_c[N_STATE:, N_STATE:] = np.eye(n_extra) * decay
        B_c[N_STATE:, :] = 0.0
    return A_c, B_c


def discrete_lqr(A, B, Q, R, horizon_fallback=800):
    """Return K such that u = -K z, the Riccati P, and how K was computed.

    solve_discrete_are needs the lifted pair stabilizable and detectable.
    A long finite-horizon Riccati is the fallback when that solve fails;
    the gain is still the classical linear feedback, just not infinite-horizon.
    """
    Q = 0.5 * (Q + Q.T)
    R = 0.5 * (R + R.T)
    try:
        P = solve_discrete_are(A, B, Q, R)
        how = "dare"
    except (np.linalg.LinAlgError, ValueError) as exc:
        P = Q.copy()
        for _ in range(horizon_fallback):
            s = R + B.T @ P @ B
            k = np.linalg.solve(s, B.T @ P @ A)
            P = Q + A.T @ P @ (A - B @ k)
            P = 0.5 * (P + P.T)
        how = f"finite_horizon ({horizon_fallback} steps; DARE failed: {exc})"
    s = R + B.T @ P @ B
    K = np.linalg.solve(s, B.T @ P @ A)
    return K, P, how


def cwh_discrete(dt):
    """One-step map of RK4 on the linear CWH field, as matrices (Ad, Bd)."""
    # Rows of `eye` are the standard basis. rk4 returns x @ Ad.T, so transpose
    # back to the column-state matrices scipy's Riccati solver expects.
    eye_x = torch.eye(N_STATE, dtype=torch.float64)
    eye_u = torch.eye(N_CONTROL, dtype=torch.float64)
    zeros_u = torch.zeros(N_STATE, N_CONTROL, dtype=torch.float64)
    zeros_x = torch.zeros(N_CONTROL, N_STATE, dtype=torch.float64)
    Ad = rk4_step(cwh_xdot, eye_x, zeros_u, dt).numpy().T
    Bd = rk4_step(cwh_xdot, zeros_x, eye_u, dt).numpy().T
    return Ad, Bd


def lifted_cost(scale, q_diag, q_lift):
    """Q_z such that z' Q_z z = x' diag(q_diag) x, plus q_lift on extra observables.

    z_i = psi_i / scale_i and psi[:6] = x, so the physical weight is q_i * scale_i^2.
    """
    qz = np.full(scale.shape[0], q_lift, dtype=np.float64)
    qz[:N_STATE] = q_diag * (scale[:N_STATE] ** 2)
    return np.diag(qz)


# ============================================================================
#                                CONTROLLERS
# ============================================================================

class KoopmanLQR(nn.Module):
    """u(x) = u_max * tanh((-K psi(x) / scale) / u_max)."""

    def __init__(self, A, B, K, powers, scale, u_max):
        super().__init__()
        self.register_buffer("A", torch.tensor(np.asarray(A), dtype=torch.float64))
        self.register_buffer("B", torch.tensor(np.asarray(B), dtype=torch.float64))
        self.register_buffer("K", torch.tensor(np.asarray(K), dtype=torch.float64))
        self.register_buffer("powers", torch.tensor(np.asarray(powers), dtype=torch.long))
        self.register_buffer("scale", torch.tensor(np.asarray(scale), dtype=torch.float64))
        self.u_max = float(u_max)

    def lift(self, x):
        x = x.to(dtype=self.scale.dtype)
        return lift_torch(x, self.powers) / self.scale

    def forward(self, x):
        u = -(self.lift(x) @ self.K.T)
        return self.u_max * torch.tanh(u / self.u_max)

    def predict(self, x, u):
        """One-step state prediction from the lifted linear model. (N, 6) tensor."""
        z_next = self.lift(x) @ self.A.T + u.to(dtype=self.B.dtype) @ self.B.T
        return z_next[:, :N_STATE] * self.scale[:N_STATE]

    def act(self, x):
        """Numpy convenience: x shape (6,) or (N, 6) -> thrust, same rank."""
        single = np.ndim(x) == 1
        xt = torch.as_tensor(x, dtype=torch.float64)
        if single:
            xt = xt.unsqueeze(0)
        ut = self.forward(xt).detach().cpu().numpy()
        return ut[0] if single else ut

    def save(self, path):
        np.savez(
            path,
            A=self.A.detach().cpu().numpy(),
            B=self.B.detach().cpu().numpy(),
            K=self.K.detach().cpu().numpy(),
            powers=self.powers.detach().cpu().numpy(),
            scale=self.scale.detach().cpu().numpy(),
            u_max=np.array(self.u_max),
        )

    @classmethod
    def load(cls, path):
        data = np.load(path)
        return cls(data["A"], data["B"], data["K"], data["powers"], data["scale"], float(data["u_max"]))


class LinearDiscreteLQR(nn.Module):
    """Discrete LQR on the 6-state CWH model, saturated the same way."""

    def __init__(self, K, u_max):
        super().__init__()
        self.register_buffer("K", torch.tensor(np.asarray(K), dtype=torch.float64))
        self.u_max = float(u_max)

    def forward(self, x):
        u = -(x.to(dtype=self.K.dtype) @ self.K.T)
        return self.u_max * torch.tanh(u / self.u_max)

    def act(self, x):
        single = np.ndim(x) == 1
        xt = torch.as_tensor(x, dtype=torch.float64)
        if single:
            xt = xt.unsqueeze(0)
        ut = self.forward(xt).detach().cpu().numpy()
        return ut[0] if single else ut


##########################################################################
###  CHANGED: fit_koopman_lqr takes a new argument, clamp (state limit for the
###  OrbitZoo data rollouts). Old signature, commented out:
##########################################################################
# def fit_koopman_lqr(plant, dt, degree, n_samples, hw, u_max, ridge, q_diag, r_u, q_lift, seed, feature_decay=0.0):
def fit_koopman_lqr(plant, dt, degree, n_samples, hw, u_max, ridge, q_diag, r_u, q_lift, seed, feature_decay=0.0, clamp=50.0):
    """Fit EDMDc on `plant` and design the lifted discrete LQR.

    Returns the controller and a dict of fit diagnostics. One fifth of the
    data is held out of the regression and used only for the one-step RMSE
    (split by whole rollout when plant is None, i.e. OrbitZoo). clamp is the
    state limit of the OrbitZoo data rollouts.
    """
    ##########################################################################
    ###  CHANGED: the last sentences of the docstring above are new.
    ###  The line they replaced, commented out:
    ##########################################################################
    # pairs is held out of the regression and used only for the one-step RMSE.
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    powers = monomial_powers(degree)
    generator = torch.Generator().manual_seed(seed)
    ##########################################################################
    ###  CHANGED: where the data comes from. Original lines, commented out:
    ##########################################################################
    # x, u, x_next = collect_pairs(plant, n_samples, hw, u_max, dt, generator)
    # n_hold = max(1, n_samples // 5)
    # x_fit, u_fit, xn_fit = x[:-n_hold], u[:-n_hold], x_next[:-n_hold]
    # x_hold, u_hold, xn_hold = x[-n_hold:], u[-n_hold:], x_next[-n_hold:]
    ##########################################################################
    ###  ADDED: for OrbitZoo, collect rollouts and hold out WHOLE rollouts, so one
    ###  trajectory is never in both the fit and holdout sets. The else branch is
    ###  the original behaviour for the built-in plants. Also stops with a clear
    ###  error if too few fitting pairs survive.
    ##########################################################################
    if plant is None:      # OrbitZoo: split by whole rollout
        X, U, valid = collect_orbitzoo(n_samples, hw, u_max, dt, clamp, generator)
        h = max(1, len(X) // 5)
        x_fit, u_fit, xn_fit = to_pairs(X[:-h], U[:-h], valid[:-h], hw)
        x_hold, u_hold, xn_hold = to_pairs(X[-h:], U[-h:], valid[-h:], hw)
        n_hold = len(x_hold)
    else:
        x, u, x_next = collect_pairs(plant, n_samples, hw, u_max, dt, generator)
        n_hold = max(1, n_samples // 5)
        x_fit, u_fit, xn_fit = x[:-n_hold], u[:-n_hold], x_next[:-n_hold]
        x_hold, u_hold, xn_hold = x[-n_hold:], u[-n_hold:], x_next[-n_hold:]
    if len(x_fit) < powers.shape[0] + N_CONTROL:
        raise RuntimeError(f"only {len(x_fit)} fitting pairs; raise --n_samples or check the box and clamp")
    ###  END OF ADDED / CHANGED BLOCK  #######################################

    psi = lift_numpy(x_fit, powers)
    scale = np.maximum(psi.std(axis=0), 1e-8)
    z, z_next = psi / scale, lift_numpy(xn_fit, powers) / scale
    A, B = fit_ab(z, u_fit, z_next, ridge)
    A_c, B_c = control_matrices(A, B, feature_decay)

    Qz = lifted_cost(scale, q_diag, q_lift)
    R = np.eye(N_CONTROL) * r_u
    K, _, how = discrete_lqr(A_c, B_c, Qz, R)
    # A, B stay the one-step predictor. K is the gain of the slaved model.
    controller = KoopmanLQR(A, B, K, powers, scale, u_max)

    closed = A_c - B_c @ K
    radius = float(np.max(np.abs(np.linalg.eigvals(closed))))
    raw_radius = float(np.max(np.abs(np.linalg.eigvals(A))))
    hold_x = torch.tensor(x_hold)
    hold_u = torch.tensor(u_hold)
    pred = controller.predict(hold_x, hold_u).detach().numpy()
    rmse = float(np.sqrt(np.mean((pred - xn_hold) ** 2)))
    info = dict(
        n_obs=int(powers.shape[0]),
        n_fit=int(x_fit.shape[0]),
        n_hold=int(n_hold),
        how=how,
        spectral_radius=radius,
        raw_spectral_radius=raw_radius,
        holdout_rmse=rmse,
        scale=scale,
        K=K,
    )
    return controller, info


def cwh_lqr(dt, q_diag, r_u, u_max):
    Ad, Bd = cwh_discrete(dt)
    K, _, how = discrete_lqr(Ad, Bd, np.diag(q_diag), np.eye(N_CONTROL) * r_u)
    closed = Ad - Bd @ K
    radius = float(np.max(np.abs(np.linalg.eigvals(closed))))
    return LinearDiscreteLQR(K, u_max), dict(how=how, spectral_radius=radius, K=K, Ad=Ad, Bd=Bd)


# ============================================================================
#                              ROLLOUTS
# ============================================================================

@torch.no_grad()
def rollout(plant, policy, x0, horizon, dt, clamp):
    """Final state, integral ||x|| dt, integral ||u|| dt. Same accounting as zubov_es.py."""
    x = x0.double()
    acc = torch.zeros(x.shape[0], dtype=torch.float64)
    fuel = torch.zeros(x.shape[0], dtype=torch.float64)
    alive = torch.ones(x.shape[0], dtype=torch.bool)
    penalty = clamp * dt
    for _ in range(horizon):
        u = policy(x)
        fuel = fuel + torch.where(alive, u.norm(dim=1) * dt, torch.zeros_like(fuel))
        x_next = plant(x, u, dt)
        ok = alive & torch.isfinite(x_next).all(dim=1)
        x = torch.where(ok.unsqueeze(1), x_next, x).clamp(-clamp, clamp)
        alive = ok
        acc = acc + torch.where(alive, x.norm(dim=1) * dt, torch.full_like(acc, penalty))
    return x, acc, fuel


@torch.no_grad()
##########################################################################
###  CHANGED: evaluate takes a new argument, fail_penalty. Old signature:
##########################################################################
# def evaluate(plant, policy, x0, horizon, dt, clamp, conv_tol):
def evaluate(plant, policy, x0, horizon, dt, clamp, conv_tol, fail_penalty=1000.0):
    ##########################################################################
    ###  ADDED: OrbitZoo evaluation. Runs full closed-loop rollouts (no reset at
    ###  every step). Failed runs get fail_penalty as acc, never count as
    ###  converged, and are reported as fail. fuel averages successful runs only.
    ###  The original code below this block still handles the built-in plants.
    ##########################################################################
    if plant is None:
        from orbitzoo_adapter import orbitzoo_rollout
        X, U, valid = orbitzoo_rollout(policy, x0.float(), horizon, dt, limit=clamp)
        ok = valid.all(1)
        X, U = X.double(), U.double()
        acc = X[:, 1:].norm(dim=2).sum(1) * dt
        acc[~ok] = fail_penalty
        fuel = U.norm(dim=2).sum(1) * dt
        err = X[:, -1].norm(dim=1)
        err[~ok] = float("inf")
        return dict(acc=acc.mean().item(),
                    fuel=fuel[ok].mean().item() if ok.any() else float("nan"),
                    med_err=err.median().item(),
                    conv=(err < conv_tol).double().mean().item(),
                    fail=(~ok).double().mean().item())
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    x_T, acc, fuel = rollout(plant, policy, x0, horizon, dt, clamp)
    err = x_T.norm(dim=1)
    finite = torch.isfinite(err)
    return dict(
        acc=acc.mean().item(),
        fuel=fuel.mean().item(),
        med_err=err[finite].median().item() if bool(finite.any()) else float("inf"),
        conv=(err < conv_tol).float().mean().item(),
    )


def cwh_one_step_rmse(x, u, x_next, dt):
    pred = rk4_step(cwh_xdot, torch.tensor(x), torch.tensor(u), dt).numpy()
    return float(np.sqrt(np.mean((pred - x_next) ** 2)))


def _fmt(metrics):
    ##########################################################################
    ###  CHANGED: also print fail when it was measured (OrbitZoo only).
    ###  Original line, commented out:
    ##########################################################################
    # return "acc {acc:.4f}   fuel {fuel:.4f}   med_err {med_err:.4e}   conv {conv:.2f}".format(**metrics)
    line = "acc {acc:.4f}   fuel {fuel:.4f}   med_err {med_err:.4e}   conv {conv:.2f}".format(**metrics)
    if "fail" in metrics:
        line += f"   fail {metrics['fail']:.2f}"
    return line
    ###  END OF ADDED / CHANGED BLOCK  #######################################


# ============================================================================
#                                   MAIN
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--seed", type=int, default=0)
    a("--plant", choices=("nonlinear", "cwh", "orbitzoo"), default="nonlinear")
    a("--degree", type=int, default=2, help="max total degree of the polynomial dictionary")
    a("--drag", type=float, default=0.02, help="linear drag coefficient on the nonlinear plant")
    a("--n_samples", type=int, default=20000)
    a("--dt", type=float, default=0.1)
    a("--u_max", type=float, default=1.5)
    a("--horizon", type=int, default=80)
    ##########################################################################
    ###  CHANGED (rename): the evaluation box is now --near_hw / --far_hw. The old names
    ###  (--train_hw / --ood_hw) still work. They only choose test starts, not training data.
    ###  Old line(s), commented out:
    ##########################################################################
    # a("--train_hw", type=float, default=0.2, help="half-width of the box data is drawn from")
    a("--near_hw", "--train_hw", dest="train_hw", type=float, default=0.2,
      help="half-width of the NEAR test box (starting states for evaluation only)")
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    ##########################################################################
    ###  ADDED: --data_hw separates the model's data range from the test box.
    ###  --starts_file loads saved test starts shared with zubov_surrogate.py.
    ##########################################################################
    a("--data_hw", type=float, default=None,
      help="half-width of the box the MODEL is fitted on (default: --train_hw)")
    a("--starts_file", type=str, default="",
      help="shared test starts from make_starts.py; replaces the random --n_eval starts")
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    ##########################################################################
    ###  CHANGED (rename): the evaluation box is now --near_hw / --far_hw. The old names
    ###  (--train_hw / --ood_hw) still work. They only choose test starts, not training data.
    ###  Old line(s), commented out:
    ##########################################################################
    # a("--ood_hw", type=float, default=0.35)
    a("--far_hw", "--ood_hw", dest="ood_hw", type=float, default=0.35,
      help="half-width of the FAR test box (starting states for evaluation only)")
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    a("--ridge", type=float, default=1e-8)
    a("--q_pos", type=float, default=10.0)
    a("--q_vel", type=float, default=1.0)
    a("--r_u", type=float, default=0.3, help="control weight, shared with the CWH LQR baseline")
    a("--q_lift", type=float, default=0.0, help="cost weight on monomials beyond the physical state")
    a("--feature_decay", type=float, default=0.0, help="Riccati decay of higher monomials; 0 uses them for the current step only")
    a("--n_eval", type=int, default=256)
    a("--clamp", type=float, default=0.75)
    a("--conv_tol", type=float, default=0.05)
    a("--save", type=str, default="", help="optional .npz path for the fitted Koopman controller")
    args = ap.parse_args()
    ##########################################################################
    ###  ADDED: resolve the data range, and load the shared starts if given.
    ##########################################################################
    data_hw = args.train_hw if args.data_hw is None else args.data_hw
    starts = None
    if args.starts_file:
        from make_starts import load_starts
        ##########################################################################
        ###  CHANGED (rename): box labels.
        ###  Old line(s), commented out:
        ##########################################################################
        # starts = dict(zip(("train box", "ood box"),
        starts = dict(zip(("near box", "far box"),
        ###  END OF ADDED / CHANGED BLOCK  #######################################
                          load_starts(args.starts_file, args.train_hw, args.ood_hw)))
    ###  END OF ADDED / CHANGED BLOCK  #######################################

    assert_nonlinear_linearizes_to_cwh()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    plant = make_plant(args.plant, args.drag)
    q_diag = np.array([args.q_pos] * 3 + [args.q_vel] * 3, dtype=np.float64)
    koopman, info = fit_koopman_lqr(
        ##########################################################################
        ###  CHANGED: fit the model on data_hw instead of train_hw.
        ###  Old line(s), commented out:
        ##########################################################################
        # plant, args.dt, args.degree, args.n_samples, args.train_hw, args.u_max,
        plant, args.dt, args.degree, args.n_samples, data_hw, args.u_max,
        ###  END OF ADDED / CHANGED BLOCK  #######################################
        args.ridge, q_diag, args.r_u, args.q_lift, args.seed, args.feature_decay,
        ##########################################################################
        ###  ADDED: pass --clamp through to the OrbitZoo data rollouts.
        ##########################################################################
        clamp=args.clamp,
        ###  END OF ADDED / CHANGED BLOCK  #######################################
    )
    baseline, base_info = cwh_lqr(args.dt, q_diag, args.r_u, args.u_max)

    # Held-out pairs are rebuilt with the same seed offset so the CWH RMSE
    # is scored on a fresh draw from the training distribution, not the fit set.
    gen = torch.Generator().manual_seed(args.seed + 1)
    ##########################################################################
    ###  CHANGED: the fresh prediction-test data. Original line, commented out:
    ##########################################################################
    # x_s, u_s, xn_s = collect_pairs(plant, max(2000, args.n_samples // 5), args.train_hw, args.u_max, args.dt, gen)
    ##########################################################################
    ###  ADDED: for OrbitZoo the fresh test data also comes from rollouts.
    ##########################################################################
    n_test = max(2000, args.n_samples // 5)
    if plant is None:
        x_s, u_s, xn_s = to_pairs(*collect_orbitzoo(
            ##########################################################################
            ###  CHANGED: the OrbitZoo prediction-test data uses the model's data range.
            ###  Old line(s), commented out:
            ##########################################################################
            # n_test, args.train_hw, args.u_max, args.dt, args.clamp, gen), args.train_hw)
            n_test, data_hw, args.u_max, args.dt, args.clamp, gen), data_hw)
            ###  END OF ADDED / CHANGED BLOCK  #######################################
    else:
        ##########################################################################
        ###  CHANGED: same for the built-in plants.
        ###  Old line(s), commented out:
        ##########################################################################
        # x_s, u_s, xn_s = collect_pairs(plant, n_test, args.train_hw, args.u_max, args.dt, gen)
        x_s, u_s, xn_s = collect_pairs(plant, n_test, data_hw, args.u_max, args.dt, gen)
        ###  END OF ADDED / CHANGED BLOCK  #######################################
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    cwh_rmse = cwh_one_step_rmse(x_s, u_s, xn_s, args.dt)
    koop_rmse = float(np.sqrt(np.mean(
        (koopman.predict(torch.tensor(x_s), torch.tensor(u_s)).detach().numpy() - xn_s) ** 2
    )))

    print(
        f"[plant] {args.plant}   dt {args.dt}   drag {args.drag if args.plant == 'nonlinear' else 0.0}"
        ##########################################################################
        ###  CHANGED (rename): box label.
        ###  Old line(s), commented out:
        ##########################################################################
        # f"   train box +/-{args.train_hw}"
        f"   near box +/-{args.train_hw}"
        ###  END OF ADDED / CHANGED BLOCK  #######################################
    )
    print(
        f"[edmd] degree {args.degree}   observables {info['n_obs']}"
        f"   fit {info['n_fit']}   holdout {info['n_hold']}   ridge {args.ridge:g}"
    )
    print(f"[edmd] one-step RMSE on a fresh box:  CWH {cwh_rmse:.4e}    Koopman {koop_rmse:.4e}")
    print(
        f"[lqr] Koopman gain via {info['how']}    closed-loop spectral radius {info['spectral_radius']:.4f}"
        f"    raw lift radius {info['raw_spectral_radius']:.4f}"
    )
    print(f"[lqr] CWH gain via {base_info['how']}    spectral radius {base_info['spectral_radius']:.4f}")

    def report(title, hw):
        x0 = (torch.rand(args.n_eval, N_STATE) * 2.0 - 1.0) * hw
        ##########################################################################
        ###  ADDED: use the shared starts. The random draw above is kept so that the
        ###  random number stream is unchanged.
        ##########################################################################
        if starts is not None:
            x0 = torch.from_numpy(starts[title])
        ###  END OF ADDED / CHANGED BLOCK  #######################################
        ##########################################################################
        ###  CHANGED: print the number of starts actually used, and their source.
        ###  Old line(s), commented out:
        ##########################################################################
        # print(f"[eval] {title} +/-{hw}   {args.n_eval} starts   horizon {args.horizon}")
        print(f"[eval] {title} +/-{hw}   {len(x0)} starts   horizon {args.horizon}")
        if starts is not None:
            print(f"        starts from {args.starts_file}")
        ###  END OF ADDED / CHANGED BLOCK  #######################################
        print("        CWH-LQR     " + _fmt(evaluate(plant, baseline, x0, args.horizon, args.dt, args.clamp, args.conv_tol)))
        print("        Koopman-LQR " + _fmt(evaluate(plant, koopman, x0, args.horizon, args.dt, args.clamp, args.conv_tol)))

    ##########################################################################
    ###  CHANGED (rename): box labels.
    ###  Old line(s), commented out:
    ##########################################################################
    # report("train box", args.train_hw)
    # report("ood box", args.ood_hw)
    report("near box", args.train_hw)
    report("far box", args.ood_hw)
    ###  END OF ADDED / CHANGED BLOCK  #######################################
    ##########################################################################
    ###  ADDED: report the data range and the amount actually used for fitting.
    ##########################################################################
    print(f"[data] model fitted on box +/-{data_hw}: {info['n_fit']} fitting steps, "
          f"{info['n_hold']} held out (counts after filtering)")
    ###  END OF ADDED / CHANGED BLOCK  #######################################

    if args.save:
        koopman.save(args.save)
        print(f"[save] {args.save}")


if __name__ == "__main__":
    main()
