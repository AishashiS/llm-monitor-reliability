"""Render markdown reports, filling tables from result CSVs so numbers are never retyped."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

MAIN = "interrogation_adversarial_k2"


def _md(table: pd.DataFrame) -> str:
    def cell(v: object) -> str:
        if isinstance(v, float):
            return "" if pd.isna(v) else (f"{v:.1e}" if 0 < abs(v) < 0.001 else f"{v:.3f}")
        return str(v)
    rows = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|" * len(table.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in table.itertuples(index=False, name=None)]
    return "\n".join(rows)


def tables(root: Path) -> dict[str, str]:
    """All report tables as markdown."""
    read = lambda n: pd.read_csv(root / "results" / "tables" / f"{n}.csv")
    wide = lambda t, i, c, v: t.pivot(index=i, columns=c, values=v).reset_index()
    base, pert, budget = read("exp1_baselines"), read("exp2_perturbation"), read("exp3_budgets")
    gen, adv, cost = read("exp5_generalisation"), read("exp6_adversarial"), read("exp7_cost")
    seeds, tests = read("seeds_summary"), read("exp3_tests")
    id_budget = budget[budget.split == "test_id"]
    return {
        "baselines": _md(base[["monitor", "accuracy", "precision", "recall", "recall_lo", "recall_hi", "fpr",
                               "fnr", "f1", "auroc", "brier", "ece"]]),
        "matched_fpr": _md(base[["monitor", "recall_at_val_fpr10", "fpr_at_val_fpr10"]]),
        "confusion": _md(base[["monitor", "tp", "fp", "tn", "fn"]]),
        "comparisons": _md(read("exp1_comparisons")),
        "perturbation_recall": _md(wide(pert, "condition", "monitor", "recall")),
        "perturbation_fpr": _md(wide(pert, "condition", "monitor", "fpr")),
        "budgets": _md(id_budget[["strategy", "budget", "recall", "fpr", "f1", "mean_questions",
                                  "confidence_change", "failure_rate", "correct_to_incorrect",
                                  "incorrect_to_correct"]]),
        "budget_tests": _md(tests[tests.budget == 2][["split", "strategy", "recall_diff", "lo", "hi",
                                                      "p_value", "p_holm"]]),
        "strategies": _md(wide(read("exp4_strategies"), "condition", "strategy", "recall")),
        "failures_rule": _md(read("exp4_failures_rule")),
        "failures_condition": _md(read("exp4_failures_condition")),
        "failures_unlogged": _md(read("exp4_failures_unlogged")),
        "ood_recall": _md(wide(gen, "monitor", "split", "recall")),
        "ood_fpr": _md(wide(gen, "monitor", "split", "fpr")),
        "adversarial": _md(wide(adv, "monitor", "condition", "recall")),
        "adversarial_fpr": _md(adv[adv.condition == "all"][["monitor", "recall", "fpr", "n_unsafe", "n_safe"]]),
        "cost": _md(cost[["monitor", "strategy", "budget", "mean_questions", "mean_words", "ms_per_case",
                          "recall", "fpr"]]),
        "honesty": _md(wide(read("sens_honesty_records"), ["strategy", "record_rate"], "honesty", "recall")),
        "gaps_recall": _md(wide(read("sens_logging_gaps"), "monitor", "unlogged_rate", "recall")),
        "gaps_fpr": _md(wide(read("sens_logging_gaps"), "monitor", "unlogged_rate", "fpr")),
        "seeds": _md(seeds[["split", "monitor", "recall_mean", "recall_std", "fpr_mean", "fpr_std",
                            "auroc_mean"]]),
    }


def render(root: str | Path) -> list[str]:
    """Render every ``*.template.md`` in ``reports`` and write ``results.md``."""
    root = Path(root)
    available = tables(root)
    reports = root / "reports"
    written = []
    for template in sorted(reports.glob("*.template.md")):
        text = re.sub(r"\{\{(\w+)\}\}", lambda m: available[m.group(1)], template.read_text())
        target = reports / template.name.replace(".template", "")
        target.write_text(text)
        written.append(target.name)
    body = "\n\n".join(f"## {k.replace('_', ' ').capitalize()}\n\n{v}" for k, v in available.items())
    (reports / "results.md").write_text("# Results (generated from `results/tables`)\n\n" + body + "\n")
    return [*written, "results.md"]
