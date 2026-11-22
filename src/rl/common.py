"""
common.py -- shared plant construction + evaluation so RL, PINN (Zubov) and LQR are scored identically.

Metrics (definitions from the team's revised proposal / zubov_surrogate.py):
    acc      accuracy = integral |x(t)| dt over the horizon (state error)
    fuel     integral |u(t)| dt (delta-v proxy; mass is ~constant at these thrust levels)
    med_err  median final |x|
    conv     fraction of starts with final |x| < conv_tol (maneuver success)
    t_conv   mean time to first reach |x| < conv_tol (maneuver completion time; converged runs only)
    doa      Monte Carlo stability region: convergence rate for starts sampled in growing boxes
Scenarios (fixed seeds, identical for every controller):
    train : |x_i| <= 1, nominal reference orbit (500 km)
    ood   : |x_i| <= 3 (farther from the reference), nominal orbit
    ood_orbit_low  / ood_orbit_high : train-box starts, reference orbit at 350 km (+drag) / 800 km
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import torch

from plants import cwh_AB, cwh_step, OrekitPlant
from hifi_plant import HiFiPlant

DEFAULTS = dict(u_max=1.5, dt=0.1, horizon=80, clamp=50.0, conv_tol=0.1, train_hw=1.0, ood_hw=3.0)


def safe_norm(v):
    return torch.sqrt((v * v).sum(-1) + 1e-12)


# ---------------------------------------------------------------------------- plants
@dataclass
class PlantCfg:
    name: str = "hifi"                 # cwh | hifi | orekit
    length_unit_m: float = 1e5         # x = 1  <->  100 km (see README: below ~10 km CWH is ~exact)
    alt_km: float = 500.0
    alt_jitter_km: float = 0.0         # training distribution of reference orbits: alt +- jitter
    inc_deg: float = 51.6
    j2: bool = True
    drag: bool = False
    random_phase: bool = True          # chief argument of latitude uniform at episode start
    advance_phase: bool = True         # chief moves along its orbit during a rollout (False = frozen, like OrekitPlant)
    orekit_data: str = field(default_factory=lambda: os.environ.get("OREKIT_DATA", "orekit-data.zip"))


class Plant:
    """Uniform wrapper: step(x, u, dt) with an internal per-sample context (alt, phase)."""

    def __init__(self, cfg: PlantCfg):
        self.cfg = cfg
        if cfg.name == "cwh":
            self.p = None
        elif cfg.name == "hifi":
            self.p = HiFiPlant(alt_km=cfg.alt_km, inc_deg=cfg.inc_deg, length_unit_m=cfg.length_unit_m,
                               j2=cfg.j2, drag=cfg.drag, substep_s=20.0)
        elif cfg.name == "orekit":
            self.p = OrekitPlant(altitude_km=cfg.alt_km, inc_deg=cfg.inc_deg, length_unit_m=cfg.length_unit_m,
                                 gravity_deg=4 if cfg.j2 else 0, drag=cfg.drag, data_zip=cfg.orekit_data)
        else:
            raise ValueError(cfg.name)
        self.alt = self.phase = None

    def reset(self, N, generator=None):
        c = self.cfg
        r = lambda: torch.rand(N, generator=generator, dtype=torch.float64)
        self.alt = c.alt_km + c.alt_jitter_km * (2 * r() - 1)
        self.phase = 2 * np.pi * r() if c.random_phase else torch.zeros(N, dtype=torch.float64)

    def step(self, x, u, dt):
        if self.cfg.name == "cwh":
            return cwh_step(x, u, dt)
        if self.cfg.name == "hifi":
            out = self.p(x, u, dt, alt_km=self.alt, phase=self.phase)
            if self.cfg.advance_phase:
                self.phase = self.phase + dt
            return out
        return self.p(x.double(), u.double(), dt).to(x.dtype)     # orekit: fixed chief, alt from cfg

    __call__ = step


def scenario_plants(base: PlantCfg):
    """Evaluation scenarios as (name, PlantCfg, half-width)."""
    mk = lambda **kw: PlantCfg(**{**base.__dict__, "alt_jitter_km": 0.0, **kw})
    out = [("train", mk(), DEFAULTS["train_hw"]), ("ood", mk(), DEFAULTS["ood_hw"])]
    if base.name != "cwh":
        out += [("ood_orbit_low", mk(alt_km=350.0, drag=True), DEFAULTS["train_hw"]),
                ("ood_orbit_high", mk(alt_km=800.0), DEFAULTS["train_hw"])]
    return out


# ---------------------------------------------------------------------------- evaluation
def make_eval_sets(n=512, train_hw=1.0, ood_hw=3.0, seed=1234):
    g = torch.Generator().manual_seed(seed)
    tr = (torch.rand(n, 6, generator=g) * 2 - 1) * train_hw
    ood = (torch.rand(n, 6, generator=g) * 2 - 1) * ood_hw
    return tr, ood


@torch.no_grad()
def rollout(plant, policy, x0, horizon=80, dt=0.1, clamp=50.0, conv_tol=0.1, seed=4321, keep_traj=False):
    if isinstance(plant, Plant):
        plant.reset(len(x0), torch.Generator().manual_seed(seed))
    x = x0
    acc, fuel = torch.zeros(len(x0)), torch.zeros(len(x0))
    t_conv = torch.full((len(x0),), float("nan"))
    traj = [x0] if keep_traj else None
    for k in range(horizon):
        u = policy(x)
        fuel = fuel + safe_norm(u).float() * dt
        x = plant(x, u, dt).clamp(-clamp, clamp)
        acc = acc + safe_norm(x).float() * dt
        hit = torch.isnan(t_conv) & (x.norm(dim=1) < conv_tol)
        t_conv[hit] = (k + 1) * dt
        if keep_traj:
            traj.append(x)
    return x, acc, fuel, t_conv, (torch.stack(traj, 1) if keep_traj else None)


def evaluate(plant, policy, x0, horizon=80, dt=0.1, clamp=50.0, conv_tol=0.1, seed=4321):
    xT, acc, fuel, t_conv, _ = rollout(plant, policy, x0, horizon, dt, clamp, conv_tol, seed)
    err = xT.norm(dim=1)
    ok = err < conv_tol
    return dict(acc=acc.mean().item(), fuel=fuel.mean().item(), med_err=err.median().item(),
                conv=ok.float().mean().item(),
                t_conv=(t_conv[ok].mean().item() if ok.any() else float("nan")))


def doa_profile(plant, policy, widths=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0), n=256, seed=77, **kw):
    """Monte Carlo stability region: convergence rate vs. half-width of the start box."""
    out = {}
    for i, w in enumerate(widths):
        g = torch.Generator().manual_seed(seed + i)
        x0 = (torch.rand(n, 6, generator=g) * 2 - 1) * w
        out[w] = evaluate(plant, policy, x0, **kw)["conv"]
    return out


class SaturatedLQR(torch.nn.Module):
    """Reference LQR on CWH: u = u_max tanh(-Kx / u_max) (same saturation as the PINN controller).
    Sanity reference only; the paper's analytical baseline is Drew's LQR / Miller controller."""

    def __init__(self, u_max=1.5, q=1.0, r=1.0):
        super().__init__()
        A, B = cwh_AB()
        P = scipy.linalg.solve_continuous_are(A, B, q * np.eye(6), r * np.eye(3))
        self.register_buffer("K", torch.as_tensor(np.linalg.solve(r * np.eye(3), B.T @ P), dtype=torch.float32))
        self.u_max = u_max

    def forward(self, x):
        return self.u_max * torch.tanh(-(x.float() @ self.K.T) / self.u_max).to(x.dtype)
