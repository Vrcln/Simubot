"""Why do blocks break? And does a gentler starting force help?"""
import contextlib
import io

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):  # importing reruns run_probe; hide its table
    from run_probe import A_PEAK, G, SlipReactive, evaluate, model, test_set, tune_set

objects, margins = test_set
limit = np.array([k * m * (G + A_PEAK) / (2 * mu) for (m, mu), k in zip(objects, margins)])
print("running...", flush=True)
print(f"blocks that cannot survive the 0.5 N starting force: {(limit < 0.5).mean():.1%}")

print("tuning set:  initial  success  dropped  broken")
for initial in (0.5, 0.3, 0.2, 0.1):
    s, d, b = evaluate(model, SlipReactive(initial=initial), *tune_set)
    print(f"             {initial:5.1f} {s:9.1%} {d:8.1%} {b:7.1%}")