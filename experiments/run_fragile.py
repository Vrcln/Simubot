"""Same test objects, but each one also breaks if squeezed too hard."""
import mujoco
import numpy as np

from run_baselines import (A_PEAK, G, N_OBJECTS, ROOT, SUCCESS_SLIP,
                           FixedForce, SlipReactive, trial)


class PeakRecorder:
    """Wraps a controller and remembers the hardest squeeze it asked for."""

    def __init__(self, controller):
        self.controller, self.peak = controller, 0.0

    def reset(self):
        self.controller.reset()
        self.peak = 0.0

    def __call__(self, slip_speed, dt):
        force = self.controller(slip_speed, dt)
        self.peak = max(self.peak, force)
        return force


model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "gripper.xml"))
rng = np.random.default_rng(0)
objects = [(rng.uniform(0.05, 0.3), rng.uniform(0.2, 1.0)) for _ in range(N_OBJECTS)]
# breaking force = 1.2 to 4 times the minimum force needed (controllers never see it)
margins = np.random.default_rng(2).uniform(1.2, 4.0, N_OBJECTS)

controllers = {f"fixed_{f}N": FixedForce(f) for f in (1, 2, 4, 8)}
controllers["slip_reactive"] = SlipReactive()

print(f"{'controller':15s}{'success':>9s}{'dropped':>9s}{'broken':>9s}")
for name, base in controllers.items():
    controller = PeakRecorder(base)
    dropped, broken = [], []
    for i, (mass, mu) in enumerate(objects):
        slip, _ = trial(model, controller, mass, mu, seed=i)
        limit = margins[i] * mass * (G + A_PEAK) / (2 * mu)
        broken.append(controller.peak > limit)
        dropped.append(slip >= SUCCESS_SLIP)
    dropped, broken = np.array(dropped), np.array(broken)
    success = ~(dropped | broken)
    print(f"{name:15s}{success.mean():9.1%}{dropped.mean():9.1%}{broken.mean():9.1%}")