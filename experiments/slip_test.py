"""Find the minimum grip force that holds the object, and compare it with m(g+a)/(2*mu)."""
from pathlib import Path

import mujoco
import numpy as np

H, T_LIFT, T_CLOSE, T_HOLD = 0.10, 1.0, 0.5, 3.0
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "gripper.xml"
SLIP_LIMIT = 0.005  # m
G = 9.81
A_PEAK = 5.7735 * H / T_LIFT**2  # peak acceleration of a minimum-jerk profile


def trial(force, mass, mu):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    body = model.body("object").id
    geom = model.geom("object_geom").id
    model.body_inertia[body] *= mass / model.body_mass[body]
    model.body_mass[body] = mass
    model.geom_friction[geom, 0] = mu
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)

    dt = model.opt.timestep
    start = None
    for i in range(int((T_CLOSE + T_LIFT + T_HOLD) / dt)):
        t = i * dt
        s = np.clip((t - T_CLOSE) / T_LIFT, 0, 1)
        data.ctrl[0] = force
        data.ctrl[1] = H * (10 * s**3 - 15 * s**4 + 6 * s**5)
        mujoco.mj_step(model, data)
        rel = data.body("object").xpos[2] - data.body("base").xpos[2]
        if start is None and t >= T_CLOSE:
            start = rel
    return start - rel  # total downward slip


def min_force(mass, mu, lo=0.05, hi=20.0):
    if trial(hi, mass, mu) > SLIP_LIMIT:
        return float("nan")
    for _ in range(12):
        mid = (lo + hi) / 2
        if trial(mid, mass, mu) > SLIP_LIMIT:
            lo = mid
        else:
            hi = mid
    return hi


if __name__ == "__main__":
    print(" mass    mu   theory_N    sim_N   sim/theory")
    for mass in (0.05, 0.1, 0.3):
        for mu in (0.2, 0.5, 1.0):
            theory = mass * (G + A_PEAK) / (2 * mu)
            sim = min_force(mass, mu)
            print(f"{mass:5.2f} {mu:5.2f} {theory:9.3f} {sim:9.3f} {sim / theory:10.2f}")