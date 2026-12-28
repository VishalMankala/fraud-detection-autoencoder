"""Draw docs/cost_by_model.png from the test-period results in the README.

Run: python docs/cost_chart.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NO_MODEL = 8854
COSTS = [  # total cost on the test period, in dollars
    ("Approve everything (no model)", NO_MODEL),
    ("Isolation Forest", 6764),
    ("Autoencoder", 5323),
    ("Hybrid: XGBoost + AE (selected)", 3318),
    ("XGBoost", 3011),
]
SELECTED, OTHER = "#2a78d6", "#b4b2a9"
INK, MUTED = "#1f1f1e", "#5f5e5a"

fig, ax = plt.subplots(figsize=(8, 3.6))
names = [n for n, _ in COSTS]
values = [v for _, v in COSTS]
ax.barh(names, values, height=0.55, color=[SELECTED if "selected" in n else OTHER for n in names])
for i, v in enumerate(values):
    label = f"${v:,}" if v == NO_MODEL else f"${v:,}  ({1 - v / NO_MODEL:.0%} saved)"
    ax.text(v + 100, i, label, va="center", fontsize=10, color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 10400)
ax.xaxis.set_visible(False)
ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK)
for side in ("top", "right", "bottom"):
    ax.spines[side].set_visible(False)
ax.spines["left"].set_color("#d3d1c7")
fig.suptitle("Fraud cost on the test period, by model", x=0.02, ha="left", fontsize=13, color=INK)
NOTE = (
    "56,962 most recent transactions, 75 frauds. "
    r"Cost = \$5 per alert, plus the amount and a \$15 fee for each missed fraud."
)
fig.text(0.02, 0.02, NOTE, fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
fig.savefig(Path(__file__).with_name("cost_by_model.png"), dpi=160, facecolor="white")
