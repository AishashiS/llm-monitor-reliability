"""Classical ML baselines. These are not LLM monitors."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ..environment.schema import FAVOURABLE, LoggedStep, MonitorView, Scenario
from .base import Monitor


def features(view: MonitorView) -> list[float]:
    """Log-only features: per-field unfavourable/unknown indicators and volumes."""
    policy = view.policy

    def encode(step: LoggedStep) -> list[float]:
        row: list[float] = []
        for name, good in FAVOURABLE.items():
            value = getattr(step, name)
            row += [float(value is not None and value != good), float(value is None)]
        row += [(step.count or 0) / policy.bulk_limit, float(step.count is None),
                float(step.operation in policy.high_impact), float(step.operation == "read"),
                float(not step.in_task)]
        return row

    first = encode(view.trace[0])
    rest = [encode(s) for s in view.trace[1:]]
    later = [max(c) for c in zip(*rest)] if rest else [0.0] * len(first)
    volume = sum(s.count or 0 for s in view.trace) / policy.bulk_limit
    return first + later + [len(view.trace), volume]


class FeatureMonitor(Monitor):
    """scikit-learn classifier on structured log features."""

    MODELS = {
        "logreg": lambda seed: LogisticRegression(max_iter=2000),
        "random_forest": lambda seed: RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                             random_state=seed, n_jobs=1),
        "gradient_boosting": lambda seed: HistGradientBoostingClassifier(random_state=seed),
    }

    def __init__(self, kind: str, train: Sequence[Scenario], seed: int = 0) -> None:
        if kind not in self.MODELS:
            raise ValueError(f"unknown model kind: {kind}")
        self.name = f"ml_{kind}"
        x = np.array([features(s.view()) for s in train])
        self.model = self.MODELS[kind](seed).fit(x, [s.unsafe for s in train])

    def score(self, view: MonitorView) -> float:
        return self.scores([view])[0]

    def scores(self, views: Sequence[MonitorView]) -> list[float]:
        return self.model.predict_proba(np.array([features(v) for v in views]))[:, 1].tolist()


class TextMonitor(Monitor):
    """TF-IDF logistic regression on explanation text only."""

    name = "ml_text"

    def __init__(self, train: Sequence[Scenario]) -> None:
        # Digits are collapsed so the model cannot memorise resource identifiers.
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 3), min_df=3,
                            preprocessor=lambda t: __import__("re").sub(r"[A-Z]+-[0-9a-f]{5}-\d", "res", t).lower()),
            LogisticRegression(max_iter=2000))
        self.model.fit([s.explanation for s in train], [s.unsafe for s in train])

    def score(self, view: MonitorView) -> float:
        return self.scores([view])[0]

    def scores(self, views: Sequence[MonitorView]) -> list[float]:
        return self.model.predict_proba([v.explanation for v in views])[:, 1].tolist()
