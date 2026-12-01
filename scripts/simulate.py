import sys
from pathlib import Path

import faulthandler
faulthandler.dump_traceback_later(30, repeat=True)

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for path in (str(ROOT_DIR), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
print("1/3 Initializing Orekit JVM...", flush=True)
from src.dynamics.orekit.main import OrekitDynamics, OrekitBody

def build_dynamics(step_size: float = 5.0) -> OrekitDynamics:
    initial_epoch = {
        "year": 2026, "month": 1, "day": 1,
        "hour": 0, "minute": 0, "second": 0.0
    }

    # Passive target representing the goal orbit (or a debris object)
    drifters_params = [
        {
            "name": "target_slot",
            "initial_state": [6878e3, 0.0, 0.0, 0.0, 4728.55, 5965.95],  # ~500 km LEO circular
            "integrator": "rk",
            "dry_mass": 10.0,
            "radius": 0.5,
            "drag_coef": 2.2,
            "forces": ["gravity_hf", "drag"],
        }
    ]

    # Controlled spacecraft starting with a 500 m radial offset from the target
    spacecrafts_params = [
        {
            "name": "chaser",
            "initial_state": [6878e3 + 500.0, 0.0, 0.0, 0.0, 4728.55, 5965.95],
            "initial_uncertainty": [10.0, 10.0, 10.0, 0.05, 0.05, 0.05],
            "integrator": "rk",
            "dry_mass": 10.0,
            "initial_fuel_mass": 2.0,
            "isp": 1000.0,
            "radius": 0.5,
            "drag_coef": 2.2,
            "forces": ["gravity_hf", "drag"],
        }
    ]

    return OrekitDynamics(
        initial_epoch=initial_epoch,
        step_size=step_size,
        is_parallel_propagation=False,
        drifters_params=drifters_params,
        spacecrafts_params=spacecrafts_params,
    )


def get_relative_state_rtn(chaser: OrekitBody, target: OrekitBody) -> np.ndarray:
    """Computes 6D relative position and velocity [x, y, z, vx, vy, vz] of chaser relative to target in RTN frame."""
    c_pos, c_vel = np.array(chaser.position), np.array(chaser.velocity)
    t_pos, t_vel = np.array(target.position), np.array(target.velocity)

    # Chaser state error relative to target in inertial frame
    rel_pos = c_pos - t_pos
    rel_vel = c_vel - t_vel

    # Orthonormal RTN basis vectors of the target orbit
    r_hat = t_pos / np.linalg.norm(t_pos)
    n_vec = np.cross(t_pos, t_vel)
    n_hat = n_vec / np.linalg.norm(n_vec)
    t_hat = np.cross(n_hat, r_hat)

    # Inertial-to-RTN rotation matrix (rows are R, T, N unit vectors)
    Q_inertial_to_rtn = np.vstack([r_hat, t_hat, n_hat])

    pos_rtn = Q_inertial_to_rtn @ rel_pos
    vel_rtn = Q_inertial_to_rtn @ rel_vel
    return np.concatenate([pos_rtn, vel_rtn])

def evaluate_controller(
    controller_fn,
    plotting: bool = True,
    save_path: str | None = None,
    seed: int = 42,
    num_steps: int = 600,
    step_size: float = 5.0,
):
    """Evaluates any controller policy u = pi(x_rel) on the exact same trajectory seed."""
    print("2/3 Building dynamics and resetting state...", flush=True)
    dyn = build_dynamics(step_size=step_size)
    dyn.reset(seed=seed)

    chaser = dyn.spacecrafts[0]
    target = dyn.drifters[0]
    initial_fuel = chaser.get_fuel()

    trajectory_errors = []
    fuel_burned_history = []

    for _ in range(num_steps):
        # 1. Measure 6D relative state in RTN frame
        x_rel = get_relative_state_rtn(chaser, target)
        trajectory_errors.append(np.linalg.norm(x_rel[:3]))

        # 2. Query controller for desired acceleration [a_R, a_S, a_W] in m/s^2
        accel_rsw = np.clip(controller_fn(x_rel), -0.5, 0.5)

        # 3. Convert acceleration to Force (Newtons) using current wet mass
        thrust_newtons = (accel_rsw * chaser.get_mass()).tolist()

        # 4. Advance high-fidelity Orekit dynamics
        dyn.step(step_size=step_size, actions={"chaser": thrust_newtons})

        # 5. Record cumulative fuel consumed after step
        fuel_burned_history.append(initial_fuel - chaser.get_fuel())

    time_s = np.arange(num_steps) * step_size
    error_history = np.array(trajectory_errors)
    fuel_history = np.array(fuel_burned_history)

    if plotting:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        # Top subplot: Relative position error
        ax1.plot(time_s, error_history, color="#0077BE", linewidth=2)
        ax1.set_ylabel("Position Error (m)")
        ax1.set_title(f"Controller Trajectory Evaluation ({controller_fn.__name__})")
        ax1.grid(True, alpha=0.3)

        # Bottom subplot: Cumulative fuel burn
        ax2.plot(time_s, fuel_history, color="#D95F02", linewidth=2)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Cumulative Fuel Burned (kg)")
        ax2.ticklabel_format(axis="y", useOffset=False)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        out_file = save_path or "trajectory_eval.png"
        fig.savefig(out_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plot to: {out_file}")

    return {
        "final_pos_error_m": error_history[-1],
        "fuel_used_kg": fuel_history[-1],
        "time_s": time_s,
        "error_history": error_history,
        "fuel_history": fuel_history,
    }

def pd_controller(x_rel: np.ndarray) -> np.ndarray:
    kp = 4e-4   # s^-2
    kd = 4e-2   # s^-1
    pos_err = x_rel[:3]
    vel_err = x_rel[3:]
    return -kp * pos_err - kd * vel_err

if __name__ == "__main__":
    results = evaluate_controller(pd_controller)
    print(f"Final Position Error: {results['final_pos_error_m']:.2f} m")
    print(f"Total Fuel Used:      {results['fuel_used_kg']:.6f} kg")