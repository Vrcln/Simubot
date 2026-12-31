"""Compare baseline controllers on the same randomly drawn objects."""
import csv
import sys
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulation"))
from controllers import FixedForce, SlipReactive  # noqa: E402

H, T_CLOSE, T_LIFT, T_HOLD = 0.10, 0.5, 1.0, 3.0
SUCCESS_SLIP = 0.010   # m
NOISE_STD = 0.002      # m/s, slip sensor noise
DELAY_STEPS = 10       # 20 ms sensor latency
N_OBJECTS = 200
G, A_PEAK = 9.81, 5.7735 * H / T_LIFT**2


def trial(model, controller, mass, mu, seed):
    body, geom = model.body("object").id, model.geom("object_geom").id
    model.body_inertia[body] *= mass / model.body_mass[body]
    model.body_mass[body] = mass
    model.geom_friction[geom, 0] = mu
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)

    rng = np.random.default_rng(seed)
    controller.reset()
    dt = model.opt.timestep
    delay = deque([0.0] * DELAY_STEPS, maxlen=DELAY_STEPS + 1)
    prev_rel = start = None
    forces = []
    for i in range(int((T_CLOSE + T_LIFT + T_HOLD) / dt)):
        t = i * dt
        rel = data.body("object").xpos[2] - data.body("base").xpos[2]
        speed = 0.0 if prev_rel is None else (prev_rel - rel) / dt  # positive = sliding down
        prev_rel = rel
        delay.append(speed + rng.normal(0, NOISE_STD))
        # the slip sensor is only meaningful once the pads are on the object
        force = controller(delay[0] if t >= T_CLOSE else 0.0, dt)
        if start is None and t >= T_CLOSE:
            start = rel
        s = np.clip((t - T_CLOSE) / T_LIFT, 0, 1)
        data.ctrl[0] = force
        data.ctrl[1] = H * (10 * s**3 - 15 * s**4 + 6 * s**5)
        mujoco.mj_step(model, data)
        if t >= T_CLOSE:
            forces.append(force)
    slip = start - (data.body("object").xpos[2] - data.body("base").xpos[2])
    return slip, float(np.mean(forces))


def main():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "gripper.xml"))
    rng = np.random.default_rng(0)
    objects = [(rng.uniform(0.05, 0.3), rng.uniform(0.2, 1.0)) for _ in range(N_OBJECTS)]
    controllers = {f"fixed_{f}N": FixedForce(f) for f in (1, 2, 4, 8)}
    controllers["slip_reactive"] = SlipReactive()

    rows = []
    print(f"{'controller':15s}{'success':>9s}{'median force/min':>18s}{'median slip mm':>16s}")
    for name, controller in controllers.items():
        results = []
        for i, (mass, mu) in enumerate(objects):
            slip, force = trial(model, controller, mass, mu, seed=i)
            ratio = force / (mass * (G + A_PEAK) / (2 * mu))
            ok = slip < SUCCESS_SLIP
            results.append((ok, ratio, slip))
            rows.append([name, i, mass, mu, int(ok), slip, force, ratio])
        ok, ratio, slip = map(np.array, zip(*results))
        med_ratio = np.median(ratio[ok]) if ok.any() else float("nan")
        print(f"{name:15s}{ok.mean():9.1%}{med_ratio:18.2f}{1000 * np.median(slip):16.1f}")

    out = ROOT / "data" / "baselines.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["controller", "object", "mass", "mu", "success", "slip_m", "mean_force_N", "force_ratio"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
