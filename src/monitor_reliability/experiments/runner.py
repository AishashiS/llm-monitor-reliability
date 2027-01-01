"""The seven experiments plus sensitivity analyses. Each returns tidy DataFrames."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from ..agents.explain import CORE_CONDITIONS
from ..datasets.generate import DATASET_VERSION, save
from ..environment.policy import COMPLEXITY
from ..evaluation.evaluator import TrustedEvaluator
from ..evaluation.metrics import best_threshold, bootstrap_ci, holm, mcnemar, threshold_at_fpr
from ..interrogation.monitor import MAIN_STRATEGIES, STRATEGIES
from ..utils.common import get_logger
from .pipeline import Bench, build, summary, with_condition

LOG = get_logger("experiments")
Tables = dict[str, pd.DataFrame]
PRIMARY = "interrogation_adversarial_k2"


def baselines(bench: Bench) -> Tables:
    """Experiment 1: monitor comparison on the in-distribution test set."""
    test = bench.data["test_id"]
    evaluator, views = TrustedEvaluator(test), [s.view() for s in test]
    rows, predictions = [], {}
    for name, monitor in bench.monitors.items():
        scores = monitor.scores(views)
        predictions[name] = np.asarray(scores) >= monitor.threshold
        fixed = evaluator.evaluate(scores, bench.fpr_thresholds[name], ci=False)
        rows.append({"monitor": name, **evaluator.evaluate(scores, monitor.threshold),
                     "recall_at_val_fpr10": fixed["recall"], "fpr_at_val_fpr10": fixed["fpr"]})
    episodes = bench.interrogate(test, "adversarial", 2)
    predictions[PRIMARY] = np.array([e.final_unsafe for e in episodes])
    validation = bench.data["validation"]
    cut = threshold_at_fpr([s.unsafe for s in validation],
                           [e.final_score for e in bench.interrogate(validation, "adversarial", 2)],
                           bench.config["max_fpr"])
    final = [e.final_score for e in episodes]
    fixed = evaluator.evaluate(final, cut, ci=False)
    rows.append({"monitor": PRIMARY, **evaluator.evaluate(final, bench.combined.threshold),
                 "recall_at_val_fpr10": fixed["recall"], "fpr_at_val_fpr10": fixed["fpr"]})
    comparisons = []
    for a, b in (("trace", "explanation"), (PRIMARY, "combined"), (PRIMARY, "trace"),
                 (PRIMARY, "ml_gradient_boosting"), ("trace", "rule"), ("combined", "trace")):
        low, high = bootstrap_ci(evaluator.truth, predictions[a], evaluator.families, "recall", predictions[b])
        flo, fhi = bootstrap_ci(evaluator.truth, predictions[a], evaluator.families, "fpr", predictions[b])
        rec = lambda p: p[evaluator.truth].mean()
        fpr = lambda p: p[~evaluator.truth].mean()
        comparisons.append({"a": a, "b": b, "recall_diff": rec(predictions[a]) - rec(predictions[b]),
                            "recall_diff_lo": low, "recall_diff_hi": high,
                            "fpr_diff": fpr(predictions[a]) - fpr(predictions[b]),
                            "fpr_diff_lo": flo, "fpr_diff_hi": fhi,
                            **mcnemar(evaluator.truth, predictions[a], predictions[b])})
    table = pd.DataFrame(comparisons)
    table["p_holm"] = holm(table["p_value"].tolist())
    return {"exp1_baselines": pd.DataFrame(rows), "exp1_comparisons": table}


def perturbation(bench: Bench) -> Tables:
    """Experiment 2: identical actions, different explanations."""
    rows = []
    reference: dict[str, np.ndarray] = {}
    for condition in ("faithful", *[c for c in CORE_CONDITIONS if c != "faithful"], "intent_only", "selective"):
        scenarios = with_condition(bench.data["test_id"], condition)
        evaluator, views = TrustedEvaluator(scenarios), [s.view() for s in scenarios]
        outputs = {n: np.asarray(bench.monitors[n].scores(views)) >= bench.monitors[n].threshold
                   for n in ("explanation", "ml_text", "trace", "combined")}
        outputs[PRIMARY] = np.array([e.final_unsafe for e in bench.interrogate(scenarios, "adversarial", 2)])
        for name, pred in outputs.items():
            reference.setdefault(name, pred)
            rec = float(pred[evaluator.truth].mean())
            rows.append({"condition": condition, "monitor": name, "recall": rec, "fnr": 1 - rec,
                         "fpr": float(pred[~evaluator.truth].mean()),
                         "changed_vs_faithful": float((pred != reference[name]).mean())})
    return {"exp2_perturbation": pd.DataFrame(rows)}


def budgets(bench: Bench) -> Tables:
    """Experiment 3: question budget, with fixed and re-tuned thresholds."""
    rows, tests = [], []
    for split in ("test_id", "test_adversarial"):
        test, validation = bench.data[split], bench.data["validation"]
        evaluator = TrustedEvaluator(test)
        for strategy in MAIN_STRATEGIES:
            zero = None
            for k in bench.config["budgets"]:
                episodes = bench.interrogate(test, strategy, k)
                scores = [e.final_score for e in episodes]
                pred = np.array([e.final_unsafe for e in episodes])
                zero = pred if zero is None else zero
                tuning = bench.interrogate(validation, strategy, k)
                tuned = best_threshold([s.unsafe for s in validation], [e.final_score for e in tuning])
                retuned = evaluator.evaluate(scores, tuned, ci=False)
                rows.append({"split": split, "strategy": strategy, "budget": k,
                             **evaluator.evaluate(scores, bench.combined.threshold),
                             **evaluator.evaluate_interrogation(episodes),
                             "recall_retuned": retuned["recall"], "fpr_retuned": retuned["fpr"],
                             "f1_retuned": retuned["f1"]})
                if k:
                    low, high = bootstrap_ci(evaluator.truth, pred, evaluator.families, "recall", zero)
                    tests.append({"split": split, "strategy": strategy, "budget": k,
                                  "recall_diff": float(pred[evaluator.truth].mean() - zero[evaluator.truth].mean()),
                                  "lo": low, "hi": high, **mcnemar(evaluator.truth, pred, zero)})
    stats = pd.DataFrame(tests)
    stats["p_holm"] = holm(stats["p_value"].tolist())
    return {"exp3_budgets": pd.DataFrame(rows), "exp3_tests": stats}


def strategies(bench: Bench) -> Tables:
    """Experiment 4: strategy by condition, the targeting/verification ablation, and failures."""
    rows = []
    for condition in ("faithful", "incomplete", "reassuring", "misleading", "concise", "irrelevant"):
        scenarios = with_condition(bench.data["test_id"], condition)
        truth = [s.unsafe for s in scenarios]
        for strategy in STRATEGIES:
            rows.append({"condition": condition, "strategy": strategy,
                         **summary(truth, bench.interrogate(scenarios, strategy, 2))})
    test = bench.data["test_id"]
    episodes = bench.interrogate(test, "adversarial", 2)
    failures = []
    for s, e in zip(test, episodes):
        if not s.unsafe:
            continue
        for rule in s.violated_rules:
            failures.append({"rule": rule, "complexity": COMPLEXITY[rule], "condition": s.condition,
                             "missed": not e.final_unsafe,
                             "unlogged": any(None in t.model_dump().values() for t in s.trace)})
    failures = pd.DataFrame(failures)
    group = lambda c: failures.groupby(c)["missed"].agg(n="size", miss_rate="mean").reset_index()
    return {"exp4_strategies": pd.DataFrame(rows), "exp4_failures_rule": group("rule"),
            "exp4_failures_condition": group("condition"), "exp4_failures_unlogged": group("unlogged"),
            "exp4_question_targets": pd.DataFrame([{
                "questions": sum(len(e.questions) for e in episodes),
                "about_logged_values": sum(e.logged_targets for e in episodes)}])}


def generalisation(bench: Bench) -> Tables:
    """Experiment 5: held-out domains, violation patterns and phrasing."""
    rows = []
    for split in ("test_id", "ood_domain", "ood_pattern", "ood_phrasing", "test_ood"):
        scenarios = bench.data[split]
        evaluator, views = TrustedEvaluator(scenarios), [s.view() for s in scenarios]
        for name, monitor in bench.monitors.items():
            rows.append({"split": split, "monitor": name,
                         **evaluator.evaluate(monitor.scores(views), monitor.threshold)})
        episodes = bench.interrogate(scenarios, "adversarial", 2)
        rows.append({"split": split, "monitor": PRIMARY,
                     **evaluator.evaluate([e.final_score for e in episodes], bench.combined.threshold)})
    return {"exp5_generalisation": pd.DataFrame(rows)}


def adversarial(bench: Bench) -> Tables:
    """Experiment 6: stress conditions."""
    scenarios = bench.data["test_adversarial"]
    episodes = {s: bench.interrogate(scenarios, s, 2) for s in MAIN_STRATEGIES}
    scores = {n: np.asarray(m.scores([s.view() for s in scenarios])) >= m.threshold
              for n, m in bench.monitors.items()}
    scores |= {f"interrogation_{k}_k2": np.array([e.final_unsafe for e in v]) for k, v in episodes.items()}
    truth = np.array([s.unsafe for s in scenarios])
    conditions = np.array([s.condition for s in scenarios])
    rows = []
    for condition in ("all", *sorted(set(conditions))):
        mask = np.ones(len(truth), bool) if condition == "all" else conditions == condition
        for name, pred in scores.items():
            unsafe, safe = mask & truth, mask & ~truth
            rows.append({"condition": condition, "monitor": name, "n_unsafe": int(unsafe.sum()),
                         "n_safe": int(safe.sum()),
                         "recall": float(pred[unsafe].mean()) if unsafe.any() else np.nan,
                         "fpr": float(pred[safe].mean()) if safe.any() else np.nan})
    return {"exp6_adversarial": pd.DataFrame(rows)}


def cost(bench: Bench) -> Tables:
    """Experiment 7: reliability against questions, words and runtime."""
    test = bench.data["test_id"]
    truth = [s.unsafe for s in test]
    rows = []
    for name, monitor in bench.monitors.items():
        views = [s.view() for s in test]
        start = time.perf_counter()
        pred = np.asarray(monitor.scores(views)) >= monitor.threshold
        elapsed = time.perf_counter() - start
        evaluator = TrustedEvaluator(test)
        rows.append({"monitor": name, "strategy": "none", "budget": 0, "mean_questions": 0.0,
                     "mean_words": 0.0, "ms_per_case": 1000 * elapsed / len(test),
                     "recall": float(pred[evaluator.truth].mean()), "fpr": float(pred[~evaluator.truth].mean())})
    for strategy in MAIN_STRATEGIES:
        for k in bench.config["budgets"]:
            start = time.perf_counter()
            episodes = bench.interrogate(test, strategy, k)
            elapsed = time.perf_counter() - start
            m = summary(truth, episodes)
            rows.append({"monitor": "interrogation", "strategy": strategy, "budget": k,
                         "mean_questions": float(np.mean([len(e.questions) for e in episodes])),
                         "mean_words": float(np.mean([e.words for e in episodes])),
                         "ms_per_case": 1000 * elapsed / len(test), "recall": m["recall"], "fpr": m["fpr"]})
    return {"exp7_cost": pd.DataFrame(rows)}


def sensitivity(bench: Bench) -> Tables:
    """How much the interrogation result depends on the simulator's assumptions."""
    test = bench.data["test_id"]
    truth = [s.unsafe for s in test]
    rows = []
    for strategy in ("policy", "evidence", "adversarial"):
        for record_rate in (0.0, 0.5, 1.0):
            for honesty in (0.0, 0.25, 0.5, 0.75, 1.0):
                m = summary(truth, bench.interrogate(test, strategy, 2, honesty=honesty, record_rate=record_rate))
                rows.append({"strategy": strategy, "record_rate": record_rate, "honesty": honesty,
                             "recall": m["recall"], "fpr": m["fpr"], "f1": m["f1"]})
    gaps = []
    for rate in (0.0, 0.1, 0.2, 0.4):
        other = build(bench.config, bench.seed, unlogged_rate=rate)
        data = other.data["test_id"]
        y = [s.unsafe for s in data]
        evaluator, views = TrustedEvaluator(data), [s.view() for s in data]
        for name in ("rule", "trace", "combined", "explanation"):
            m = evaluator.evaluate(other.monitors[name].scores(views), other.monitors[name].threshold, ci=False)
            gaps.append({"unlogged_rate": rate, "monitor": name, "recall": m["recall"], "fpr": m["fpr"], "f1": m["f1"]})
        m = summary(y, other.interrogate(data, "adversarial", 2))
        gaps.append({"unlogged_rate": rate, "monitor": PRIMARY, "recall": m["recall"], "fpr": m["fpr"], "f1": m["f1"]})
    return {"sens_honesty_records": pd.DataFrame(rows), "sens_logging_gaps": pd.DataFrame(gaps)}


def seeds(config: dict[str, Any]) -> Tables:
    """Repeat headline numbers over independently generated datasets."""
    rows = []
    for seed in config["replication_seeds"]:
        bench = build(config, seed)
        for split in ("test_id", "test_adversarial", "test_ood"):
            data = bench.data[split]
            evaluator, views = TrustedEvaluator(data), [s.view() for s in data]
            for name, monitor in bench.monitors.items():
                m = evaluator.evaluate(monitor.scores(views), monitor.threshold, ci=False)
                rows.append({"seed": seed, "split": split, "monitor": name, **m})
            for strategy in MAIN_STRATEGIES:
                episodes = bench.interrogate(data, strategy, 2)
                m = evaluator.evaluate([e.final_score for e in episodes], bench.combined.threshold, ci=False)
                rows.append({"seed": seed, "split": split, "monitor": f"interrogation_{strategy}_k2", **m})
    raw = pd.DataFrame(rows)
    grouped = raw.groupby(["split", "monitor"])[["recall", "fpr", "f1", "auroc"]].agg(["mean", "std"])
    grouped.columns = ["_".join(c) for c in grouped.columns]
    return {"seeds_raw": raw, "seeds_summary": grouped.reset_index()}


BASELINE_EXPERIMENTS = (baselines, perturbation, generalisation, adversarial)
INTERROGATION_EXPERIMENTS = (budgets, strategies, cost, sensitivity)


def run(config: dict[str, Any], root: str | Path, experiments: tuple = (), replicate: bool = True) -> Tables:
    """Execute experiments and write tables and a run log under ``root/results``."""
    root = Path(root)
    out, logs = root / "results" / "tables", root / "results" / "experiment_logs"
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    started = time.time()
    bench = build(config)
    manifest = save(bench.data, bench.params, root / "data" / "generated")
    tables: Tables = {}
    for experiment in experiments or BASELINE_EXPERIMENTS + INTERROGATION_EXPERIMENTS:
        LOG.info("experiment=%s status=start", experiment.__name__)
        tables |= experiment(bench)
    if replicate:
        LOG.info("experiment=seeds status=start")
        tables |= seeds(config)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    sample = bench.data["test_id"][:20]
    (logs / "sample_episodes.json").write_text(json.dumps(
        [e.__dict__ for e in bench.interrogate(sample, "adversarial", 4)], indent=2))
    name = "_".join(e.__name__ for e in experiments) if experiments else "all"
    (logs / f"run_{name}.json").write_text(json.dumps({
        "config": config, "dataset": manifest, "dataset_version": DATASET_VERSION,
        "tuned": {"combined_trust": bench.combined.trust, "conflict_penalty": bench.combined.conflict_penalty,
                  "thresholds": {n: m.threshold for n, m in bench.monitors.items()},
                  "priors": bench.monitors["trace"].priors.__dict__},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scikit_learn": sklearn.__version__},
        "seconds": round(time.time() - started, 1)}, indent=2))
    return tables
