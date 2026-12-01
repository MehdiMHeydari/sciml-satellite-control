"""
orbitzoo_adapter.py -- closed-loop rollouts through the Orekit plant.

The scenario (build_dynamics) and the relative-state function come from
scripts/simulate.py, so edits to them there apply here too. A plain import would
run its demo, so only those two function definitions are loaded (see
_load_from_simulate). simulate.py itself is not modified. If either function
starts using another name defined in simulate.py, it must be supplied there too.

get_relative_state_rtn() here adds a correction to simulate.py's version: its
velocity is taken in the ROTATING RTN frame, which is what the CWH equations use.

Units: callers see nondimensional CWH variables. With length scale L and target
mean motion N: t_SI = t/N, r_SI = L r, v_SI = L N v, a_SI = L N^2 u.
"""
import ast
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]     # project root (this file is in src/controllers/)
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from src.dynamics.orekit.main import OrekitDynamics, OrekitBody   # keep first: starts the Java VM
from dynamics.constants import MU, INERTIAL_FRAME
from org.orekit.orbits import CartesianOrbit
from org.orekit.propagation import SpacecraftState
from org.orekit.utils import PVCoordinates
from org.hipparchus.geometry.euclidean.threed import Vector3D

L = 500.0                              # length scale, m
N = np.sqrt(MU / 6878e3**3)            # target mean motion, rad/s
SCALE = np.r_[[L] * 3, [L * N] * 3]    # nondimensional state -> SI
MAX_SUBSTEP = 5.0                      # longest Orekit step, s


def _load_from_simulate(*names):
    """Define the named functions from scripts/simulate.py without running the rest of it."""
    path = ROOT / "scripts" / "simulate.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    defs = [node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names]
    missing = set(names) - {node.name for node in defs}
    if missing:
        raise ImportError(f"{path} no longer defines: {', '.join(sorted(missing))}")
    # the names those two functions (and their annotations) use
    namespace = {"np": np, "OrekitDynamics": OrekitDynamics, "OrekitBody": OrekitBody}
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), "exec"), namespace)
    return [namespace[name] for name in names]


build_dynamics, _simulate_relative_state = _load_from_simulate(
    "build_dynamics", "get_relative_state_rtn")

DYN = build_dynamics(step_size=MAX_SUBSTEP)   # built once, reused by every rollout


def _rtn_frame(t_pos, t_vel):
    """Inertial-to-RTN rotation (rows R, T, N) and the frame's angular velocity in RTN."""
    h = np.cross(t_pos, t_vel)
    r_hat, n_hat = t_pos / np.linalg.norm(t_pos), h / np.linalg.norm(h)
    Q = np.vstack([r_hat, np.cross(n_hat, r_hat), n_hat])
    omega = np.array([0.0, 0.0, np.linalg.norm(h) / np.dot(t_pos, t_pos)])
    return Q, omega


def get_relative_state_rtn(chaser, target):
    """Chaser state relative to target in the rotating RTN frame, SI units."""
    x = _simulate_relative_state(chaser, target)     # velocity not yet frame-corrected
    _, omega = _rtn_frame(np.array(target.position), np.array(target.velocity))
    return np.concatenate([x[:3], x[3:] - np.cross(omega, x[:3])])


def _set_state(body, pv, mass):
    """Put a body at inertial state pv (float64, SI) at the initial epoch."""
    pv = [float(v) for v in pv]
    coords = PVCoordinates(Vector3D(*pv[:3]), Vector3D(*pv[3:]))
    body.orbit = CartesianOrbit(coords, INERTIAL_FRAME, DYN.initial_epoch, MU)
    body.current_state = SpacecraftState(body.orbit, float(mass))
    body.current_epoch = DYN.initial_epoch
    body.position, body.velocity = np.array(pv[:3]), np.array(pv[3:])
    body.thrust = None
    body.__create_propagator__()


def reset_to(x_si):
    """Reset the scenario with the chaser at relative state x_si (6,), SI units."""
    target, chaser = DYN.drifters[0], DYN.spacecrafts[0]
    DYN.current_epoch = DYN.initial_epoch
    t = np.array(target.initial_state, dtype=np.float64)
    Q, omega = _rtn_frame(t[:3], t[3:])
    pos, vel = x_si[:3], x_si[3:]
    # inverse of get_relative_state_rtn
    c = np.concatenate([t[:3] + Q.T @ pos, t[3:] + Q.T @ (vel + np.cross(omega, pos))])
    chaser.wet_mass = chaser.dry_mass + chaser.initial_fuel_mass
    _set_state(target, t, target.dry_mass)
    _set_state(chaser, c, chaser.wet_mass)
    return chaser, target


def advance(chaser, accel_si, duration):
    """Advance both bodies by `duration` s, holding the RSW acceleration accel_si."""
    n_sub = int(np.ceil(duration / MAX_SUBSTEP))
    h = duration / n_sub
    DYN.step_size = h                  # OrekitDynamics also uses this as thrust duration
    for _ in range(n_sub):
        thrust = (accel_si * chaser.get_mass()).tolist()    # newtons
        DYN.step(step_size=h, actions={"chaser": thrust})


@torch.no_grad()
def orbitzoo_rollout(policy, x0, H, dt, limit=50.0):
    """Closed-loop rollouts through Orekit, one trajectory at a time.

    Input
      policy : callable, x (1,6) float32 -> u (1,3); called once per control step
      x0     : (B,6) initial relative states, nondimensional
      H      : int, number of control steps
      dt     : float, control interval, nondimensional (u is held over it)
      limit  : a trajectory stops once any |state component| exceeds this
    Output
      X     : (B,H+1,6) float32 states
      U     : (B,H,3) float32 controls
      valid : (B,H) bool, True where step k succeeded. After a failure the
              remaining entries stay False and X, U there stay zero.
    """
    B = len(x0)
    X = torch.zeros(B, H + 1, 6)
    U = torch.zeros(B, H, 3)
    valid = torch.zeros(B, H, dtype=torch.bool)
    X[:, 0] = x0
    for i in range(B):
        chaser, target = reset_to(x0[i].double().numpy() * SCALE)
        for k in range(H):
            u = policy(X[i, k:k + 1])[0]
            if not torch.isfinite(u).all():
                break
            try:
                advance(chaser, u.double().numpy() * L * N**2, dt / N)
            except Exception as e:
                print(f"[orbitzoo] trajectory {i} failed at step {k}: {e}")
                break
            x = get_relative_state_rtn(chaser, target) / SCALE
            if not np.all(np.isfinite(x)) or np.abs(x).max() > limit:
                break                  # diverged: stop, do not clamp the plant
            X[i, k + 1] = torch.from_numpy(x).float()
            U[i, k] = u
            valid[i, k] = True
    return X, U, valid
