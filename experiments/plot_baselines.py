"""Success rate against force used, one point per controller."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"

rows = defaultdict(list)
with (DATA / "baselines.csv").open() as f:
    for r in csv.DictReader(f):
        rows[r["controller"]].append((int(r["success"]), float(r["force_ratio"])))

plt.figure(figsize=(7, 4.5))
fixed_x, fixed_y = [], []
for name, values in rows.items():
    ok, ratio = map(np.array, zip(*values))
    x, y = np.median(ratio[ok == 1]), 100 * ok.mean()
    if name.startswith("fixed"):
        fixed_x.append(x)
        fixed_y.append(y)
    else:
        plt.scatter(x, y, s=80, color="tab:red", label="slip-reactive", zorder=3)
    plt.annotate(name, (x, y), textcoords="offset points", xytext=(6, -12))

plt.plot(fixed_x, fixed_y, "o-", color="tab:blue", label="fixed force")
plt.xlabel("Median force used / minimum needed (successful trials)")
plt.ylabel("Success rate (%)")
plt.xlim(1, 6)
plt.ylim(20, 105)
plt.grid(alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(DATA / "baselines.png", dpi=200)