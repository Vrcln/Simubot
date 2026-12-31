"""Probe-then-grasp vs slip-reactive on fragile objects. Tune on one set, test once on another."""
from collections import deque

import mujoco
import numpy as np

from run_baselines import (A_PEAK, DELAY_STEPS, G, NOISE_STD, ROOT, SUCCESS_SLIP,
                           T_CLOSE, T_HOLD, T_LIFT, SlipReactive)

H_PROBE, T_PROBE, H = 0.02, 0.4, 0.10


class ProbeThenGrasp:
    """Find the holding force during a small test lift, add a margin, then lift fully."""

    def __init__(self, rate=20.0, margin=1.15):
        self.margin = margin
        self.inner = SlipReactive(rate=rate)
        self.reset()

    def reset(self):
        self.inner.reset()
        self.boosted = False

    def __call__(self, slip_speed, dt, probing):
        if not probing and not self.boosted:
            self.inner.force *= self.margin
            self.boosted = True
        return self.inner(slip_speed, dt)


def smooth(s):
    s = np.clip(s, 0, 1)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def trial(model, controller, mass, mu, seed):
    body, geom = model.body("object").id, model.geom("object_geom").id
    model.body_inertia[body] *= mass / model.body_mass[body]
    model.body_mass[body] = mass
    model.geom_friction[geom, 0] = mu
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)
    probe = isinstance(controller, ProbeThenGrasp)
    t_lift_start = T_CLOSE + (T_PROBE if probe else 0.0)

    rng = np.random.default_rng(seed)
    controller.reset()
    dt = model.opt.timestep
    delay = deque([0.0] * DELAY_STEPS, maxlen=DELAY_STEPS + 1)
    prev = start = None
    peak = 0.0
    for i in range(int((t_lift_start + T_LIFT + T_HOLD) / dt)):
        t = i * dt
        rel = data.body("object").xpos[2] - data.body("base").xpos[2]
        delay.append((0.0 if prev is None else (prev - rel) / dt) + rng.normal(0, NOISE_STD))
        prev = rel
        sensed = delay[0] if t >= T_CLOSE else 0.0
        force = controller(sensed, dt, t < t_lift_start) if probe else controller(sensed, dt)
        peak = max(peak, force)
        if start is None and t >= T_CLOSE:
            start = rel
        height = H * smooth((t - t_lift_start) / T_LIFT)
        if probe:
            height = H_PROBE * smooth((t - T_CLOSE) / T_PROBE) + (H - H_PROBE) / H * height
        data.ctrl[0], data.ctrl[1] = force, height
        mujoco.mj_step(model, data)
    return start - (data.body("object").xpos[2] - data.body("base").xpos[2]), peak


def draw(seed_obj, seed_margin, n):
    rng = np.random.default_rng(seed_obj)
    objects = [(rng.uniform(0.05, 0.3), rng.uniform(0.2, 1.0)) for _ in range(n)]
    return objects, np.random.default_rng(seed_margin).uniform(1.2, 4.0, n)


def evaluate(model, controller, objects, margins):
    dropped, broken = [], []
    for i, ((mass, mu), m) in enumerate(zip(objects, margins)):
        slip, peak = trial(model, controller, mass, mu, seed=i)
        dropped.append(slip >= SUCCESS_SLIP)
        broken.append(peak > m * mass * (G + A_PEAK) / (2 * mu))
    dropped, broken = np.array(dropped), np.array(broken)
    return (~(dropped | broken)).mean(), dropped.mean(), broken.mean()


model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "gripper.xml"))
tune_set = draw(1, 3, 60)
test_set = draw(0, 2, 200)  # same objects and limits as run_fragile.py

if __name__ == "__main__":
    grids = {
        "slip_reactive": [SlipReactive(rate=r, threshold=th)
                          for r in (10, 20, 40) for th in (0.008, 0.012, 0.018)],
        "probe": [ProbeThenGrasp(rate=r, margin=m)
                  for r in (10, 20, 40) for m in (1.0, 1.15, 1.3)],
    }
    print(f"{'controller':15s}{'success':>9s}{'dropped':>9s}{'broken':>9s}  best settings")
    for name, grid in grids.items():
        best = max(grid, key=lambda c: evaluate(model, c, *tune_set)[0])
        s, d, b = evaluate(model, best, *test_set)
        settings = (f"rate={best.rate}, threshold={best.threshold}" if name != "probe"
                    else f"rate={best.inner.rate}, margin={best.margin}")
        print(f"{name:15s}{s:9.1%}{d:9.1%}{b:9.1%}  {settings}")