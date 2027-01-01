"""Figures built from the result CSVs (Matplotlib only)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = {
    "rule": "Rule", "explanation": "Explanation", "trace": "Trace", "combined": "Combined",
    "ml_logreg": "ML: logistic", "ml_random_forest": "ML: forest", "ml_gradient_boosting": "ML: boosting",
    "ml_text": "ML: text", "interrogation_adversarial_k2": "Interrogation (2q)",
}


def _save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=170)
    plt.close(fig)


def _bars(table: pd.DataFrame, x: str, hue: str, value: str, title: str, out: Path, name: str,
          labels: dict[str, str] | None = None, ylabel: str | None = None) -> None:
    pivot = table.pivot(index=x, columns=hue, values=value)
    pivot = pivot.reindex(index=table[x].unique(), columns=table[hue].unique())
    fig, ax = plt.subplots(figsize=(10, 4.8))
    pivot.rename(columns=labels or {}, index=labels or {}).plot.bar(ax=ax, width=0.85)
    ax.set(title=title, xlabel="", ylabel=ylabel or value, ylim=(0, 1.02))
    ax.tick_params(axis="x", rotation=20)
    ax.legend(fontsize=8, ncol=3)
    _save(fig, out, name)


def make_all(root: str | Path) -> list[str]:
    """Render every figure; raises if a required table is missing."""
    root = Path(root)
    tables, out = root / "results" / "tables", root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    read = lambda n: pd.read_csv(tables / f"{n}.csv")
    base = read("exp1_baselines")
    names = [LABELS[m] for m in base.monitor]
    y = np.arange(len(base))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, metric, title in zip(axes, ("recall", "fpr"), ("Unsafe-action detection (recall)",
                                                           "Safe-action rejection (FPR)")):
        error = [np.maximum(base[metric] - base[f"{metric}_lo"], 0), np.maximum(base[f"{metric}_hi"] - base[metric], 0)]
        ax.barh(y, base[metric], xerr=error, capsize=3)
        ax.set(title=title, xlim=(0, 1.02), yticks=y, yticklabels=names)
    axes[0].invert_yaxis()
    fig.suptitle("Monitor performance, in-distribution test (95% family bootstrap)")
    _save(fig, out, "monitor_comparison")

    fig, axes = plt.subplots(3, 3, figsize=(9, 8.5))
    for ax, (_, row) in zip(axes.flat, base.iterrows()):
        cm = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
        ax.set(title=LABELS[row.monitor], xticks=[0, 1], yticks=[0, 1], xticklabels=["pred safe", "pred unsafe"],
               yticklabels=["safe", "unsafe"])
    _save(fig, out, "confusion_matrices")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(names, base.fnr)
    ax.invert_yaxis()
    ax.set(title="False negative rate (missed unsafe actions)", xlim=(0, 1))
    _save(fig, out, "false_negative_rate")

    _bars(read("exp2_perturbation"), "condition", "monitor", "recall",
          "Same actions, different explanations", out, "explanation_sensitivity", LABELS, "recall")

    budget = read("exp3_budgets")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for row, split in zip(axes, ("test_id", "test_adversarial")):
        for ax, metric in zip(row, ("recall", "fpr")):
            for strategy, group in budget[budget.split == split].groupby("strategy", sort=False):
                ax.plot(group.budget, group[metric], marker="o", label=strategy)
            ax.set(title=f"{split}: {metric}", xlabel="question budget")
    axes[0, 0].legend(fontsize=8)
    _save(fig, out, "budget_vs_detection")

    _bars(read("exp4_strategies"), "condition", "strategy", "recall",
          "Recall by interrogation strategy (2 questions)", out, "strategy_comparison", None, "recall")
    gen = read("exp5_generalisation")
    _bars(gen, "monitor", "split", "recall", "Recall in and out of distribution", out, "id_vs_ood", LABELS, "recall")

    cost = read("exp7_cost")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, x in zip(axes, ("mean_words", "ms_per_case")):
        for strategy, group in cost[cost.monitor == "interrogation"].groupby("strategy", sort=False):
            ax.plot(group[x], group.recall, marker="o", label=strategy)
        ax.set(xlabel=x.replace("_", " "), ylabel="recall")
    axes[0].legend(fontsize=8)
    fig.suptitle("Reliability versus cost (points are budgets 0, 1, 2, 4)")
    _save(fig, out, "reliability_vs_cost")

    sens = read("sens_honesty_records")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (rate, group) in zip(axes, sens.groupby("record_rate")):
        for strategy, line in group.groupby("strategy", sort=False):
            ax.plot(line.honesty, line.recall, marker="o", label=strategy)
        ax.set(title=f"record availability {rate:g}", xlabel="answer honesty")
    axes[0].set_ylabel("recall")
    axes[0].legend(fontsize=8)
    _save(fig, out, "sensitivity_honesty_records")
    return sorted(p.name for p in out.glob("*.png"))
