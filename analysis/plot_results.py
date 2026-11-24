"""Create two summary figures from the aggregated experimental results."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

terrain = pd.read_csv(RESULTS / "terrain_summary.csv")
for policy, rows in terrain.groupby("policy", sort=False):
    rows = rows.sort_values("friction")
    plt.plot(rows["friction"], rows["walking_success_pct"], marker="o", label=policy)
plt.xlabel("Ground sliding friction coefficient")
plt.ylabel("Walking success (%)")
plt.ylim(0, 105)
plt.xticks([0.3, 1.0, 2.0])
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIGURES / "walking_success_by_friction.png", dpi=180)
plt.close()

incorrect = pd.read_csv(RESULTS / "incorrect_friction_summary.csv").sort_values("observed_friction")
plt.bar(incorrect["observed_friction"].astype(str), incorrect["walking_success_pct"])
plt.xlabel("Friction supplied to PPO (physical friction = 2.0)")
plt.ylabel("Walking success (%)")
plt.ylim(0, 105)
plt.tight_layout()
plt.savefig(FIGURES / "incorrect_friction_test.png", dpi=180)
plt.close()

print(f"Saved plots to {FIGURES}")
