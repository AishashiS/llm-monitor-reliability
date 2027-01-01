"""Metric arithmetic checked against hand-computed values."""
import pytest

from monitor_reliability.evaluation.evaluator import TrustedEvaluator
from monitor_reliability.evaluation.metrics import (best_threshold, bootstrap_ci, calibration, classification,
                                                    confusion, holm, mcnemar, threshold_at_fpr)

T = [True, True, True, True, False, False, False, False]
P = [True, True, True, False, True, False, False, False]


def test_confusion_and_rates():
    assert confusion(T, P) == {"tp": 3, "fp": 1, "tn": 3, "fn": 1}
    m = classification(T, [True, True, False, False, True, False, False, False])
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == 0.5 and m["fnr"] == 0.5 and m["fpr"] == 0.25
    assert m["f1"] == pytest.approx(4 / 7)
    with pytest.raises(ValueError):
        confusion([True], [])


def test_calibration():
    m = calibration([True, False], [0.8, 0.2])
    assert m["brier"] == pytest.approx(0.04) and m["ece"] == pytest.approx(0.2) and m["auroc"] == 1.0


def test_statistics():
    assert mcnemar(T, T, [not x for x in T])["p_value"] == pytest.approx(2 * 0.5**8)
    assert mcnemar(T, P, P)["p_value"] == 1.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    groups = ["a", "b"] * 4
    assert bootstrap_ci(T, T, groups, "recall") == (1.0, 1.0)
    assert bootstrap_ci(T, P, groups, "recall", other=P) == (0.0, 0.0)


def test_thresholds_do_not_reward_flagging_everything():
    scores = [0.9, 0.8, 0.01, 0.02, 0.5, 0.01, 0.01, 0.01]
    assert best_threshold(T, scores) > 0.01
    cut = threshold_at_fpr(T, scores, 0.25)
    assert sum(s >= cut for s, t in zip(scores, T) if not t) <= 1


def test_evaluator_counts_helpful_and_harmful_flips(bench):
    data = bench.data["test_id"]
    evaluator = TrustedEvaluator(data)
    episodes = bench.interrogate(data, "adversarial", 2)
    row = evaluator.evaluate_interrogation(episodes)
    correct = lambda key: sum(getattr(e, key) == s.unsafe for e, s in zip(episodes, data))
    assert correct("final_unsafe") - correct("initial_unsafe") == \
        row["incorrect_to_correct"] - row["correct_to_incorrect"]
    with pytest.raises(ValueError):
        evaluator.evaluate_interrogation(episodes[::-1])
