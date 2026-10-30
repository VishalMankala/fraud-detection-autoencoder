"""Human-readable results: report.md + PR curves + cost curve."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from fraud.config import CostModel  # noqa: E402
from fraud.evaluation import at_threshold, candidate_thresholds  # noqa: E402

LABELS = {
    "isolation_forest": "Isolation Forest (unsupervised)",
    "autoencoder": "Autoencoder (unsupervised)",
    "xgboost": "XGBoost (supervised)",
    "hybrid_xgb_ae": "Hybrid: XGBoost + AE error",
}
COLORS = {"isolation_forest": "#9aa0a6", "autoencoder": "#1a73e8", "xgboost": "#e8710a",
          "hybrid_xgb_ae": "#188038"}


def _money(x: float) -> str:
    return f"${x:,.0f}"


def plot_pr_curves(y, scores: dict, path: Path, results: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=f"{LABELS[name]}  (PR-AUC {results[name]['test']['pr_auc']:.2f})",
                color=COLORS[name], lw=2)
    ax.axhline(np.mean(y), ls=":", color="#5f6368", label=f"Random ({np.mean(y):.4f})")
    ax.set(xlabel="Recall (share of frauds caught)", ylabel="Precision (share of alerts that are fraud)",
           title="Precision-recall on the test period", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cost_curve(scores, y, amounts, costs: CostModel, chosen: float, path: Path, name: str) -> None:
    ts = candidate_thresholds(scores, 600)
    res = [at_threshold(scores, y, amounts, t, costs) for t in ts]
    alerts = np.array([r.alerts for r in res])
    cost = np.array([r.cost for r in res])
    order = np.argsort(alerts)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(alerts[order], cost[order], color=COLORS[name], lw=2)
    best = at_threshold(scores, y, amounts, chosen, costs)
    ax.scatter([best.alerts], [best.cost], color="black", zorder=3,
               label=f"Chosen: {best.alerts} alerts, {_money(best.cost)}")
    ax.set_xscale("symlog", linthresh=10)
    ax.set(xlabel="Alerts sent to review (validation period)", ylabel="Total cost ($)",
           title=f"Cost vs. number of alerts: {LABELS[name]}")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(summary: dict, y_test, test_scores: dict, out: Path, cost_curve, costs: CostModel) -> None:
    results, champ = summary["models"], summary["champion"]
    plot_pr_curves(y_test, test_scores, out / "pr_curves.png", results)
    plot_cost_curve(*cost_curve, costs, results[champ]["threshold"], out / "cost_curve.png", champ)

    t, base = summary["split"]["test"], summary["baselines_test"]
    lines = [
        "# Fraud detection results",
        "",
        f"Data: `{summary['data_source']}` (fingerprint `{summary['data_fingerprint']}`). "
        f"Chronological split. Test = most recent {t['rows']:,} transactions, {t['frauds']} frauds.  ",
        f"Costs: {_money(summary['costs']['review_cost'])} per reviewed alert; missed fraud = amount + "
        f"{_money(summary['costs']['chargeback_fee'])} chargeback fee.  ",
        f"**Champion: {LABELS[champ]}**, chosen by {summary['selection_rule']}.",
        "",
        "## Ranking quality (test period)",
        "",
        "| Model | PR-AUC (95% CI) | ROC-AUC | Recall @ 80% precision |",
        "|---|---|---:|---:|",
    ]
    for name, r in results.items():
        lo, hi = r["test"]["pr_auc_ci95"]
        lines.append(f"| {LABELS[name]} | {r['test']['pr_auc']:.3f} ({lo:.3f} to {hi:.3f}) | "
                     f"{r['test']['roc_auc']:.3f} | {r['test']['recall_at_p80']:.2f} |")
    lines += [
        "",
        "## Business impact at the cost-optimal threshold (test period)",
        "",
        f"No model (approve everything): **{_money(base['no_model_cost'])}** in fraud losses + fees.",
        "",
        "| Model | Alerts | Frauds caught | Precision | Fraud $ caught | Total cost | Saved vs no model |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        c = r["test_at_cost_threshold"]
        lines.append(
            f"| {LABELS[name]} | {c['alerts']:,} | {c['frauds_caught']}/{c['frauds_total']} | "
            f"{c['precision']:.2f} | {_money(c['fraud_dollars_caught'])} of {_money(c['fraud_dollars_total'])} | "
            f"{_money(c['cost'])} | {_money(base['no_model_cost'] - c['cost'])} |")
    f1c, cc = results[champ]["test_at_f1_threshold"], results[champ]["test_at_cost_threshold"]
    lines += [
        "",
        f"Threshold choice matters: for the champion, the usual *max-F1* threshold costs "
        f"{_money(f1c['cost'])} on test vs {_money(cc['cost'])} for the cost-optimal one.",
        "",
        "![PR curves](pr_curves.png)",
        "",
        "![Cost curve](cost_curve.png)",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))
