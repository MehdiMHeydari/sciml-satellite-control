"""CWH and Orekit plants.

Both take (x, u, dt) like orbitzoo_step in the PINN scripts: x is the (N, 6) relative
state in the chief's Hill frame (radial, along-track, normal), u is the (N, 3) thrust
acceleration held over dt. Units are nondimensional with n = 1, so one orbit is 2*pi.
For the Orekit plant, position = L*x, velocity = L*n*v and accel = L*n^2*u.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch


# cwh (linear) plant

def cwh_AB(n: float = 1.0):
    A = np.zeros((6, 6)); A[0:3, 3:6] = np.eye(3)
    A[3, 0] = 3 * n * n; A[3, 4] = 2 * n; A[4, 3] = -2 * n; A[5, 2] = -n * n
    B = np.zeros((6, 3)); B[3:, :] = np.eye(3)
    return A, B


_A, _B = (torch.as_tensor(m, dtype=torch.float32) for m in cwh_AB())


def cwh_xdot(x, u):
    return x @ _A.to(x.dtype).T + u @ _B.to(x.dtype).T


def cwh_step(x, u, dt):
    """RK4 step with u held constant."""
    k1 = cwh_xdot(x, u); k2 = cwh_xdot(x + 0.5 * dt * k1, u)
    k3 = cwh_xdot(x + 0.5 * dt * k2, u); k4 = cwh_xdot(x + dt * k3, u)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


# orekit (high-fidelity) plant

_OREKIT_READY = False


def init_orekit(data_zip: str | None = None):
    """Start the JVM and load orekit-data.zip."""
    global _OREKIT_READY
    if _OREKIT_READY:
        return
    import orekit_jpype as orekit
    orekit.initVM()
    from orekit_jpype.pyhelpers import setup_orekit_data
    data_zip = data_zip or os.environ.get("OREKIT_DATA", "orekit-data.zip")
    if not os.path.exists(data_zip):
        raise FileNotFoundError(f"orekit-data.zip not found at '{data_zip}' (set OREKIT_DATA)")
    setup_orekit_data(filenames=data_zip, from_pip_library=False)
    _OREKIT_READY = True


class OrekitPlant:
    """Orekit numerical propagation, looped over the batch.

    The chief always starts from the same state, so like the CWH plant this is a
    function of (x, u, dt) only. gravity_deg >= 2 includes J2.
    """

    def __init__(self, altitude_km=500.0, inc_deg=51.6, length_unit_m=100.0,
                 gravity_deg=4, drag=False, mass_kg=100.0, data_zip=None):
        init_orekit(data_zip)
        from org.orekit.utils import Constants, IERSConventions
        from org.orekit.frames import FramesFactory
        from org.orekit.time import AbsoluteDate, TimeScalesFactory
        from org.orekit.orbits import KeplerianOrbit, PositionAngleType
        from org.orekit.bodies import OneAxisEllipsoid

        self.mu = Constants.WGS84_EARTH_MU
        self.Re = Constants.WGS84_EARTH_EQUATORIAL_RADIUS
        self.frame = FramesFactory.getEME2000()
        self.itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        self.epoch = AbsoluteDate(2026, 1, 1, 0, 0, 0.0, TimeScalesFactory.getUTC())
        a = self.Re + altitude_km * 1e3
        self.n = math.sqrt(self.mu / a ** 3)
        self.L = length_unit_m
        self.mass = mass_kg
        self.gravity_deg = gravity_deg
        self.drag = drag
        self.earth = OneAxisEllipsoid(self.Re, Constants.WGS84_EARTH_FLATTENING, self.itrf)
        self.chief_orbit = KeplerianOrbit(a, 0.0, math.radians(inc_deg), 0.0, 0.0, 0.0,
                                          PositionAngleType.TRUE, self.frame, self.epoch, self.mu)
        self._chief_cache = {}

    def _force_models(self):
        if getattr(self, "_fm_cache", None) is None:
            self._fm_cache = self._build_force_models()
        return self._fm_cache

    def _build_force_models(self):
        from org.orekit.forces.gravity.potential import GravityFieldFactory
        from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
        models = []
        if self.gravity_deg >= 2:
            prov = GravityFieldFactory.getNormalizedProvider(self.gravity_deg, self.gravity_deg)
            models.append(HolmesFeatherstoneAttractionModel(self.itrf, prov))
        if self.drag:
            from org.orekit.models.earth.atmosphere import HarrisPriester
            from org.orekit.forces.drag import DragForce, IsotropicDrag
            from org.orekit.bodies import CelestialBodyFactory
            atm = HarrisPriester(CelestialBodyFactory.getSun(), self.earth)
            models.append(DragForce(atm, IsotropicDrag(1.0, 2.2)))
        return models

    def _propagator(self, orbit, accel_vec=None, duration=None):
        from org.orekit.propagation import SpacecraftState
        from org.orekit.propagation.numerical import NumericalPropagator
        from org.orekit.orbits import OrbitType
        from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
        from org.orekit.attitudes import LofOffset
        from org.orekit.frames import LOFType
        from org.orekit.forces.maneuvers import ConstantThrustManeuver
        from org.hipparchus.geometry.euclidean.threed import Vector3D

        tol = NumericalPropagator.tolerances(1e-4, orbit, OrbitType.CARTESIAN)
        integ = DormandPrince853Integrator(1e-3, 60.0, tol[0], tol[1])
        prop = NumericalPropagator(integ)
        prop.setOrbitType(OrbitType.CARTESIAN)
        att = LofOffset(self.frame, LOFType.LVLH)
        prop.setAttitudeProvider(att)
        for fm in self._force_models():
            prop.addForceModel(fm)
        prop.setInitialState(SpacecraftState(orbit, att.getAttitude(orbit, orbit.getDate(), orbit.getFrame()), self.mass))
        if accel_vec is not None:
            mag = float(np.linalg.norm(accel_vec))
            if mag > 0:
                d = accel_vec / mag
                man = ConstantThrustManeuver(orbit.getDate(), float(duration), self.mass * mag, 1e7,
                                             Vector3D(float(d[0]), float(d[1]), float(d[2])))
                prop.addForceModel(man)
        return prop

    @staticmethod
    def _lvlh(r, v):
        """Hill frame rotation (columns radial, along-track, normal) and angular rate."""
        rh = r / np.linalg.norm(r)
        h = np.cross(r, v); hh = h / np.linalg.norm(h)
        th = np.cross(hh, rh)
        R = np.stack([rh, th, hh], axis=1)
        w = h / np.dot(r, r)
        return R, w

    @staticmethod
    def _pv(state):
        pv = state.getPVCoordinates()
        p, v = pv.getPosition(), pv.getVelocity()
        return (np.array([p.getX(), p.getY(), p.getZ()]),
                np.array([v.getX(), v.getY(), v.getZ()]))

    def _chief(self, dt_s):
        key = round(dt_s, 6)
        if key not in self._chief_cache:
            prop = self._propagator(self.chief_orbit)
            s1 = prop.propagate(self.epoch.shiftedBy(float(dt_s)))
            self._chief_cache[key] = self._pv(s1)
        return self._chief_cache[key]

    def rel_to_inertial(self, xi, rc, vc):
        R, w = self._lvlh(rc, vc)
        rho = self.L * xi[:3]; rhod = self.L * self.n * xi[3:]
        dr = R @ rho
        return rc + dr, vc + R @ rhod + np.cross(w, dr)

    def inertial_to_rel(self, rd, vd, rc, vc):
        R, w = self._lvlh(rc, vc)
        dr = rd - rc
        rho = R.T @ dr
        rhod = R.T @ (vd - vc - np.cross(w, dr))
        return np.concatenate([rho / self.L, rhod / (self.L * self.n)])

    def __call__(self, x, u, dt):
        from org.orekit.orbits import CartesianOrbit
        from org.orekit.utils import PVCoordinates
        from org.hipparchus.geometry.euclidean.threed import Vector3D

        X = x.detach().cpu().double().numpy(); U = u.detach().cpu().double().numpy()
        dt_s = float(dt) / self.n
        pv0 = self.chief_orbit.getPVCoordinates()
        rc0 = np.array([pv0.getPosition().getX(), pv0.getPosition().getY(), pv0.getPosition().getZ()])
        vc0 = np.array([pv0.getVelocity().getX(), pv0.getVelocity().getY(), pv0.getVelocity().getZ()])
        rc1, vc1 = self._chief(dt_s)
        acc_scale = self.L * self.n ** 2
        out = np.empty_like(X)
        for i in range(X.shape[0]):
            rd, vd = self.rel_to_inertial(X[i], rc0, vc0)
            orb = CartesianOrbit(PVCoordinates(Vector3D(*map(float, rd)), Vector3D(*map(float, vd))),
                                 self.frame, self.epoch, self.mu)
            prop = self._propagator(orb, U[i] * acc_scale, dt_s)
            s1 = prop.propagate(self.epoch.shiftedBy(dt_s))
            rd1, vd1 = self._pv(s1)
            out[i] = self.inertial_to_rel(rd1, vd1, rc1, vc1)
        return torch.as_tensor(out, dtype=x.dtype)


def make_plant(name: str, **kw):
    if name == "cwh":
        return cwh_step
    if name == "orekit":
        return OrekitPlant(**kw)
    raise ValueError(f"unknown plant '{name}' (cwh | orekit)")
