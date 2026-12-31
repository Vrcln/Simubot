"""Tune SlipReactive on objects that are NOT in the test set."""
import mujoco
import numpy as np

from run_baselines import A_PEAK, G, ROOT, SUCCESS_SLIP, SlipReactive, trial

model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "gripper.xml"))
rng = np.random.default_rng(1)  # test set uses 0
objects = [(rng.uniform(0.05, 0.3), rng.uniform(0.2, 1.0)) for _ in range(50)]

print(" rate  threshold  success  force/min")
for rate in (10.0, 20.0, 40.0):
    for threshold in (0.005, 0.008, 0.012):
        ok, ratio = [], []
        for i, (mass, mu) in enumerate(objects):
            slip, force = trial(model, SlipReactive(rate=rate, threshold=threshold), mass, mu, seed=1000 + i)
            ok.append(slip < SUCCESS_SLIP)
            ratio.append(force / (mass * (G + A_PEAK) / (2 * mu)))
        print(f"{rate:5.0f} {threshold:10.3f} {np.mean(ok):8.0%} {np.median(ratio):10.2f}")
