"""Figure for the VaR/ES study (reads results/var_es_results.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.loads(Path("results/var_es_results.json").read_text(encoding="utf-8"))
out = Path("results/figures"); out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
names, methods = list(R["tab"]), [("normal", "Normal"), ("t", "Student-t"), ("fhs", "FHS"), ("hist", "HS")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, c in zip(ax, ("0.95", "0.99")):
    for j, (m, lab) in enumerate(methods):
        x = np.arange(len(names)) + (j - 1.5) * .2
        v, e = np.array([R["tab"][k][c][m] for k in names]).T
        a.bar(x, e, .18, color=f"C{j}", alpha=.35); a.bar(x, v, .18, color=f"C{j}", label=lab)
    a.set_xticks(range(len(names))); a.set_xticklabels(["Portfolio" if k == "PORT" else k for k in names])
    a.set_title(f"{float(c):.0%} confidence: VaR (solid) and ES (light)")
ax[0].set_ylabel("One-week loss, % of value"); ax[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(out / "fig1_var_es.png", dpi=170)
