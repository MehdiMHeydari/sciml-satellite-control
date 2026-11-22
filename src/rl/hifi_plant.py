"""
hifi_plant.py -- fast, batched, high-fidelity relative-motion plant in torch.

Same call signature as orbitzoo_step in the PINN code:  x_next = plant(x, u, dt)
    x : (N,6) relative state [x,y,z,vx,vy,vz], LVLH/Hill frame of the chief
        (x radial, y along-track, z orbit normal), NONDIMENSIONAL (n = 1, length unit L)
    u : (N,3) thrust acceleration in the deputy's LVLH frame (nondimensional), zero-order hold
    dt: nondimensional step (2*pi = one orbit)

Physics (the "unknown" physics the linear CWH model leaves out):
    * full nonlinear two-body gravity  (CWH linearises this)
    * J2 oblateness                     (CWH ignores it)
    * optional exponential-atmosphere drag with a deputy/chief ballistic-coefficient mismatch
Chief and deputy are both propagated in inertial coordinates with RK4 sub-steps, then the
deputy is expressed in the chief's LVLH frame, exactly like OrekitPlant in plants.py.
It is verified against Orekit (verify_against_orekit) and runs ~10^5 transitions/s on CPU,
so it can be used for RL training and for the Zubov PINN (it is also differentiable).

Reference orbit ("reference trajectory") per sample:
    alt_km  : chief circular-orbit altitude (tensor (N,) or float)
    inc_deg : inclination
    phase   : chief argument of latitude at the start of the step (radians, (N,) or float);
              rollouts can advance it with `advance_phase` so J2 effects vary along the orbit.
Nondimensionalisation uses each sample's own mean motion n(alt), so x/u keep the same meaning
for every reference orbit.
"""
from __future__ import annotations

import math

import torch

MU = 3.986004418e14            # m^3/s^2 (WGS84)
RE = 6378137.0                 # m
J2 = 1.08262668e-3
OMEGA_E = 7.2921159e-5         # rad/s


def _as(v, N, dtype):
    t = torch.as_tensor(v, dtype=dtype)
    return t.expand(N).clone() if t.dim() == 0 else t.to(dtype)


def accel(r, v, j2=True, drag_bc=None):
    """Inertial acceleration (N,3) from two-body + J2 (+ drag). drag_bc = Cd*A/m (m^2/kg), (N,)."""
    rn = r.norm(dim=-1, keepdim=True)
    a = -MU * r / rn ** 3
    if j2:
        z2 = (r[..., 2:3] / rn) ** 2
        k = -1.5 * J2 * MU * RE ** 2 / rn ** 5
        a = a + k * torch.cat([r[..., 0:1] * (1 - 5 * z2), r[..., 1:2] * (1 - 5 * z2),
                               r[..., 2:3] * (3 - 5 * z2)], -1)
    if drag_bc is not None:
        h = rn - RE
        rho = 1.0e-12 * torch.exp(-(h - 500e3) / 60e3)        # ~500 km reference, 60 km scale height
        w = torch.tensor([0.0, 0.0, OMEGA_E], dtype=r.dtype).expand_as(r)
        vrel = v - torch.cross(w, r, dim=-1)
        a = a - 0.5 * rho * drag_bc[..., None] * vrel.norm(dim=-1, keepdim=True) * vrel
    return a


def lvlh(r, v):
    """Rotation (N,3,3) with columns [radial, along-track, normal] and angular velocity (N,3)."""
    rh = r / r.norm(dim=-1, keepdim=True)
    h = torch.cross(r, v, dim=-1)
    hh = h / h.norm(dim=-1, keepdim=True)
    th = torch.cross(hh, rh, dim=-1)
    R = torch.stack([rh, th, hh], dim=-1)
    w = h / (r * r).sum(-1, keepdim=True)
    return R, w


class HiFiPlant:
    def __init__(self, alt_km=500.0, inc_deg=51.6, length_unit_m=1000.0, j2=True,
                 drag=False, bc_chief=0.01, bc_deputy=0.015, substep_s=10.0, dtype=torch.float64):
        self.alt_km, self.inc_deg, self.L = alt_km, inc_deg, length_unit_m
        self.j2, self.drag, self.bc_c, self.bc_d = j2, drag, bc_chief, bc_deputy
        self.substep_s, self.dtype = substep_s, dtype

    # ------------------------------------------------------------------ orbit helpers
    def mean_motion(self, alt_km):
        a = RE + alt_km * 1e3
        return torch.sqrt(MU / a ** 3)

    def chief_state(self, N, alt_km, inc_deg, phase):
        """Circular chief at argument of latitude `phase` (RAAN 0)."""
        a = RE + _as(alt_km, N, self.dtype) * 1e3
        i = torch.deg2rad(_as(inc_deg, N, self.dtype))
        u = _as(phase, N, self.dtype)
        vc = torch.sqrt(MU / a)
        r = torch.stack([a * torch.cos(u), a * torch.sin(u) * torch.cos(i), a * torch.sin(u) * torch.sin(i)], -1)
        v = torch.stack([-vc * torch.sin(u), vc * torch.cos(u) * torch.cos(i), vc * torch.cos(u) * torch.sin(i)], -1)
        return r, v

    # ------------------------------------------------------------------ main call
    def __call__(self, x, u, dt, alt_km=None, inc_deg=None, phase=0.0):
        N = x.shape[0]
        dt_in = x.dtype
        x = x.to(self.dtype); u = u.to(self.dtype)
        alt = _as(self.alt_km if alt_km is None else alt_km, N, self.dtype)
        inc = self.inc_deg if inc_deg is None else inc_deg
        n = self.mean_motion(alt)                                   # (N,)
        L = self.L
        rc, vc = self.chief_state(N, alt, inc, phase)
        R, w = lvlh(rc, vc)
        dr = (R @ (L * x[:, :3])[..., None])[..., 0]
        rd = rc + dr
        vd = vc + (R @ (L * n[:, None] * x[:, 3:])[..., None])[..., 0] + torch.cross(w, dr, dim=-1)
        acc_mag = L * n[:, None] ** 2 * u                           # m/s^2 in deputy LVLH
        T = float(dt) / n                                           # seconds per step, (N,)
        nsub = max(1, int(math.ceil(float(T.max()) / self.substep_s)))
        h = (T / nsub)[:, None]
        bc_c = torch.full((N,), self.bc_c, dtype=self.dtype) if self.drag else None
        bc_d = torch.full((N,), self.bc_d, dtype=self.dtype) if self.drag else None

        def f(rc, vc, rd, vd):
            Rd, _ = lvlh(rd, vd)
            ath = (Rd @ acc_mag[..., None])[..., 0]
            return vc, accel(rc, vc, self.j2, bc_c), vd, accel(rd, vd, self.j2, bc_d) + ath

        S = [rc, vc, rd, vd]
        for _ in range(nsub):
            k1 = f(*S)
            k2 = f(*[s + 0.5 * h * k for s, k in zip(S, k1)])
            k3 = f(*[s + 0.5 * h * k for s, k in zip(S, k2)])
            k4 = f(*[s + h * k for s, k in zip(S, k3)])
            S = [s + h / 6 * (a + 2 * b + 2 * c + d) for s, a, b, c, d in zip(S, k1, k2, k3, k4)]
        rc, vc, rd, vd = S
        R, w = lvlh(rc, vc)
        dr = rd - rc
        rho = (R.transpose(-1, -2) @ dr[..., None])[..., 0]
        rhod = (R.transpose(-1, -2) @ (vd - vc - torch.cross(w, dr, dim=-1))[..., None])[..., 0]
        out = torch.cat([rho / L, rhod / (L * n[:, None])], -1)
        return out.to(dt_in)

    @staticmethod
    def advance_phase(phase, dt):
        """Chief argument of latitude after one nondimensional step (n = 1 units)."""
        return phase + dt


def verify_against_orekit(n=16, dt=0.1, data_zip="orekit-data.zip", L=1000.0, seed=0):
    """Verification: HiFiPlant (two-body+J2) vs Orekit (point mass + J2 via degree-2 field)."""
    from plants import OrekitPlant, cwh_step
    g = torch.Generator().manual_seed(seed)
    x = ((torch.rand(n, 6, generator=g) * 2 - 1) * 3).double()
    u = ((torch.rand(n, 3, generator=g) * 2 - 1) * 1.5).double()
    ok = OrekitPlant(length_unit_m=L, gravity_deg=2, data_zip=data_zip)
    hf = HiFiPlant(length_unit_m=L)
    xo, xh, xc = ok(x, u, dt), hf(x, u, dt), cwh_step(x, u, dt)
    step = (xo - x).norm(dim=1)
    return dict(hifi_vs_orekit=((xh - xo).norm(dim=1) / step).mean().item(),
                cwh_vs_orekit=((xc - xo).norm(dim=1) / step).mean().item())
