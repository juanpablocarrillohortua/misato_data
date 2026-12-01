"""Behaviour of the cross-validated evaluator, as a user would call it."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from misato.evaluation.cross_validation import CVEvaluator, crossing
from tests.fixtures.datasets import classification


def make(**kw: object) -> CVEvaluator:
    x, y, groups = classification()
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    options = {"n_jobs": 1, "cache": False} | kw
    return CVEvaluator(pipe, x, y, 0.5, groups, **options)  # type: ignore[arg-type]


def test_results_need_evaluate_first() -> None:
    with pytest.raises(ValueError, match="evaluate"):
        make().metrics_summary()


def test_folds_never_split_a_group() -> None:
    ev = make().evaluate()
    groups = np.asarray(ev.groups)
    for train, test in zip(
        ev.scores["indices"]["train"], ev.scores["indices"]["test"], strict=True
    ):
        assert not set(groups[train]) & set(groups[test])


def test_the_same_seed_gives_the_same_scores() -> None:
    first, second = make().evaluate(), make().evaluate()
    assert np.allclose(
        first.scores["test_average_precision"], second.scores["test_average_precision"]
    )


def test_metrics_summary_has_one_row_per_scorer() -> None:
    summary = make().evaluate().metrics_summary()
    assert {"test_accuracy", "test_kappa", "test_average_precision"} <= set(
        summary.index
    )
    assert summary.loc["test_accuracy", "mean"] > 0.5


def test_bootstrap_interval_brackets_the_estimate() -> None:
    table = make().evaluate().bootstrap_ci(n_boot=200)
    assert (table["ci_lower"] <= table["estimate"]).all()
    assert (table["estimate"] <= table["ci_upper"]).all()


def test_threshold_tradeoff_and_crossing() -> None:
    table = make().evaluate().threshold_tradeoff([0.0, 0.5, 1.0])
    assert table.loc[0.0, "recall_mean"] == 1.0
    assert table.loc[1.0, "precision_mean"] == 1.0  # no positive prediction
    k, _ = crossing(make().evaluate().threshold_tradeoff())
    assert 0 < k < 1


def test_confusion_counts_every_row_once() -> None:
    ev = make().evaluate()
    assert ev.confusion().sum() == len(ev.y)


def test_nested_grid_reports_one_choice_per_outer_fold() -> None:
    ev = make(grid={"model__C": [0.1, 1.0]}).evaluate()
    assert len(ev.best_params()) == 5
    stability = ev.stability()
    assert stability["sets"]["count"].sum() == 5
    assert ev.inner_cv.random_state == ev.cv.random_state + 1


def test_best_params_without_a_grid_raises() -> None:
    with pytest.raises(ValueError, match="grid"):
        make().evaluate().best_params()


def test_pseudo_r2_needs_a_logistic_model() -> None:
    x, y, groups = classification()
    ev = CVEvaluator(DummyClassifier(), x, y, 0.5, groups, n_jobs=1, cache=False)
    with pytest.raises(ValueError, match="logistic"):
        ev.evaluate().pseudo_r2()


def test_fit_final_returns_a_fitted_pipeline() -> None:
    model = make().fit_final()
    x, _, _ = classification()
    assert model.predict_proba(x).shape == (len(x), 2)


def test_cached_evaluation_reuses_the_saved_run(tmp_path: Path) -> None:
    first = make(cache=True, cache_dir=tmp_path).evaluate()
    second = make(cache=True, cache_dir=tmp_path).evaluate()
    assert len(list(tmp_path.glob("cv_*.pkl"))) == 1
    assert np.array_equal(first.scores["fit_time"], second.scores["fit_time"])
