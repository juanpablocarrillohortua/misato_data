"""Cross-validated evaluation of a binary classification pipeline.

Layer: computation. Requires the ``ml`` extra (scikit-learn). Charts of an
evaluated :class:`CVEvaluator` live in :mod:`misato.plots.evaluation`.

Folds are stratified and grouped (rows of one group never split across
train and test), the decision threshold is explicit, and with ``grid`` the
hyper-parameter search runs inside each outer fold (nested CV). Groups also
reach inner CV steps through scikit-learn metadata routing, enabled only
for the duration of each call.

Usage::

    ev = CVEvaluator(pipeline, x_train, y_train, 0.5, groups).evaluate()
    ev.metrics_summary()
    ev.bootstrap_ci()
    model = ev.fit_final()
"""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from misato._core.optional import require
from misato.cache import cached
from misato.config.defaults import ALPHA, CV_FOLDS, CV_SEED, N_BOOT

sklearn = require("sklearn")
_base = require("sklearn.base")
_linear = require("sklearn.linear_model")
_metrics = require("sklearn.metrics")
_selection = require("sklearn.model_selection")

METRICS = ("accuracy", "precision", "recall", "kappa", "average_precision")


# ------------------------------------------------------------------ scorers
def _accuracy(y_true: Any, y_proba: Any, threshold: float) -> float:
    return float(_metrics.accuracy_score(y_true, y_proba >= threshold))


def _precision(y_true: Any, y_proba: Any, threshold: float) -> float:
    return float(
        _metrics.precision_score(y_true, y_proba >= threshold, zero_division=0)
    )


def _recall(y_true: Any, y_proba: Any, threshold: float) -> float:
    return float(_metrics.recall_score(y_true, y_proba >= threshold, zero_division=0))


def _kappa(y_true: Any, y_proba: Any, threshold: float) -> float:
    return float(_metrics.cohen_kappa_score(y_true, y_proba >= threshold))


def scoring(threshold: float) -> dict[str, Any]:
    """The five scorers, threshold metrics using ``threshold`` on probabilities."""

    def at_threshold(fn: Any) -> Any:
        return _metrics.make_scorer(
            fn, response_method="predict_proba", threshold=threshold
        )

    return {
        "accuracy": at_threshold(_accuracy),
        "precision": at_threshold(_precision),
        "recall": at_threshold(_recall),
        "kappa": at_threshold(_kappa),
        "average_precision": "average_precision",
    }


def _scorer_source() -> str:
    """Source of the scorers: part of the cache key, so editing them invalidates."""
    return "".join(
        inspect.getsource(f) for f in (_accuracy, _precision, _recall, _kappa, scoring)
    )


def _cross_validate(
    estimator: Any,
    x: pd.DataFrame,
    y: pd.Series,
    groups: Any,
    threshold: float,
    cv: Any,
    sklearn_version: str,
    scorer_source: str,
) -> dict[str, Any]:
    """Cross-validation plus out-of-fold probabilities: the slow, cached part.

    ``sklearn_version`` and ``scorer_source`` are unused here: they only
    enter the cache key.
    """
    with sklearn.config_context(enable_metadata_routing=True):
        scores = _selection.cross_validate(
            estimator=estimator,
            X=x,
            y=y,
            params={"groups": groups},
            cv=cv,
            scoring=scoring(threshold),
            return_estimator=True,
            return_indices=True,
        )
    probas = [
        (y.iloc[test], model.predict_proba(x.iloc[test])[:, 1])
        for model, test in zip(
            scores["estimator"], scores["indices"]["test"], strict=True
        )
    ]
    return {"scores": scores, "probas": probas}


# --------------------------------------------------------------- pseudo R²
def _null_log_likelihood(y: Any) -> float:
    p = np.mean(y)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def cox_snell_r2(model: Any, x: Any, y: Any) -> float:
    """Cox & Snell R² of a probabilistic classifier on ``(x, y)``."""
    n = len(y)
    ll_model = -_metrics.log_loss(y, model.predict_proba(x), normalize=False)
    return float(1 - np.exp((2 / n) * (_null_log_likelihood(y) - ll_model)))


def nagelkerke_r2(model: Any, x: Any, y: Any) -> float:
    """Nagelkerke R²: Cox & Snell rescaled to reach 1."""
    n = len(y)
    max_r2 = float(1 - np.exp((2 / n) * _null_log_likelihood(y)))
    return cox_snell_r2(model, x, y) / max_r2


def crossing(tradeoff: pd.DataFrame) -> tuple[float, float]:
    """Threshold where mean precision and mean recall meet, and their value there.

    Takes :meth:`CVEvaluator.threshold_tradeoff`.
    """
    gap = (tradeoff["precision_mean"] - tradeoff["recall_mean"]).abs().to_numpy()
    i = int(np.argmin(gap))
    return float(tradeoff.index[i]), float(tradeoff["precision_mean"].iloc[i])


# ------------------------------------------------------------- stability
def _value_label(value: Any) -> Any:
    """Numbers and text as they are; anything else (``None``, objects) by repr."""
    if isinstance(value, bool | int | float | str):
        return value
    return repr(value)


class CVEvaluator:
    """Cross-validation and diagnostics of a binary classification pipeline.

    Parameters
    ----------
    pipeline : estimator with ``predict_proba`` (usually a ``Pipeline``).
    x, y : training features and binary (0/1) target.
    threshold : decision threshold of accuracy, precision, recall, kappa
        and the confusion matrix.
    groups : group of each row (e.g. a sampling segment).
    cv : outer splitter; default ``StratifiedGroupKFold(CV_FOLDS, shuffle=True)``
        seeded with ``random_state``.
    grid : ``param_grid`` for a ``GridSearchCV`` run inside each outer fold,
        with an inner splitter seeded ``random_state + 1``.
    target_score : metric the grid search maximises.
    n_jobs : processes of the grid search.
    cache : reuse :meth:`evaluate` results from disk while nothing that
        determines them changed (pipeline, grid, data by content, groups,
        threshold, folds, scikit-learn version, scorer code).
    cache_dir : folder of the cache files; default the ``cache_dir`` option.
        Only load your own files: a joblib file can run code when opened.
    """

    def __init__(
        self,
        pipeline: Any,
        x: pd.DataFrame,
        y: pd.Series,
        threshold: float,
        groups: Any,
        *,
        cv: Any = None,
        grid: Mapping[str, Sequence[Any]] | None = None,
        target_score: str = "average_precision",
        n_jobs: int = -1,
        random_state: int = CV_SEED,
        cache: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.x = x
        self.y = y
        self.threshold = threshold
        self.groups = groups
        self.cv = cv or _selection.StratifiedGroupKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=random_state
        )
        self.inner_cv = _selection.StratifiedGroupKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=random_state + 1
        )
        self.grid = grid
        self.target_score = target_score
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.cache = cache
        self.cache_dir = cache_dir
        self.scores: dict[str, Any] | None = None
        self.probas: list[tuple[pd.Series, np.ndarray]] | None = None

    # ------------------------------------------------------------- core
    def _require_cv(self) -> dict[str, Any]:
        if self.scores is None or self.probas is None:
            raise ValueError("call evaluate() first")
        return self.scores

    def _estimator(self) -> Any:
        """The pipeline, wrapped in a grid search when there is a grid."""
        if self.grid is None:
            return self.pipeline
        return _selection.GridSearchCV(
            estimator=self.pipeline,
            param_grid=self.grid,
            cv=self.inner_cv,
            scoring=self.target_score,
            n_jobs=self.n_jobs,
        )

    @staticmethod
    def fitted_pipeline(estimator: Any) -> Any:
        """A fold's pipeline: the grid search's best one when there was a grid."""
        return getattr(estimator, "best_estimator_", estimator)

    def evaluate(self, refit: bool = False) -> CVEvaluator:
        """Run the cross-validation and keep out-of-fold probabilities.

        Loads cached results when available; ``refit=True`` recomputes and
        overwrites. Returns ``self`` so calls chain.
        """
        run = _cross_validate
        options: dict[str, Any] = {}
        if self.cache:
            run = cached(cache_dir=self.cache_dir, label="cv")(run)
            options = {"force_rerun": refit}
        result = run(
            _base.clone(self._estimator()),
            self.x,
            self.y,
            self.groups,
            self.threshold,
            self.cv,
            sklearn.__version__,
            _scorer_source(),
            **options,
        )
        self.scores, self.probas = result["scores"], result["probas"]
        return self

    def fit_final(self) -> Any:
        """Fit a copy of the pipeline (or the grid search) on all the data."""
        model = _base.clone(self._estimator())
        with sklearn.config_context(enable_metadata_routing=True):
            try:
                model.fit(self.x, self.y, groups=self.groups)
            except TypeError as error:
                # No step consumes the groups (e.g. a dummy model).
                if "not routed to any object" not in str(error):
                    raise
                model.fit(self.x, self.y)
        return model

    # ---------------------------------------------------------- metrics
    def metrics_summary(self) -> pd.DataFrame:
        """Mean and standard deviation (ddof=0) of every score across folds."""
        scores = self._require_cv()
        rows = {
            name: {"mean": np.mean(values), "std": np.std(values)}
            for name, values in scores.items()
            if name not in ("estimator", "indices")
        }
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("metric")

    def bootstrap_ci(
        self,
        threshold: float | None = None,
        n_boot: int = N_BOOT,
        alpha: float | None = None,
        random_state: int | None = None,
    ) -> pd.DataFrame:
        """Cluster-bootstrap confidence interval of each metric.

        Pools the out-of-fold predictions and resamples whole groups with
        replacement (no refitting), recomputing every metric per replicate;
        the interval is the ``alpha/2`` and ``1 - alpha/2`` percentiles.
        The same seed, groups and folds give every model the same replicates.

        Returns
        -------
        DataFrame indexed by ``metric`` with ``estimate`` (on all pooled
        predictions), ``ci_lower`` and ``ci_upper``.
        """
        scores = self._require_cv()
        assert self.probas is not None
        threshold = self.threshold if threshold is None else threshold
        alpha = ALPHA if alpha is None else alpha
        random_state = self.random_state if random_state is None else random_state
        y = np.concatenate([np.asarray(y_te) for y_te, _ in self.probas]).astype(int)
        proba = np.concatenate([p for _, p in self.probas])
        cell = 2 * y + (proba >= threshold).astype(int)  # 0=TN 1=FP 2=FN 3=TP
        positions = np.concatenate(scores["indices"]["test"])
        codes, unique = pd.factorize(np.asarray(self.groups)[positions])

        def metrics(weights: np.ndarray) -> dict[str, float]:
            tn, fp, fn, tp = np.bincount(cell, weights=weights, minlength=4)
            n = tn + fp + fn + tp
            p_o = (tp + tn) / n
            p_e = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
            used = weights > 0
            return {
                "accuracy": p_o,
                "precision": tp / (tp + fp) if tp + fp > 0 else 0.0,
                "recall": tp / (tp + fn) if tp + fn > 0 else 0.0,
                "kappa": (p_o - p_e) / (1 - p_e) if p_e < 1 else 0.0,
                "average_precision": _metrics.average_precision_score(
                    y[used], proba[used], sample_weight=weights[used]
                ),
            }

        rng = np.random.default_rng(random_state)
        n_groups = len(unique)
        replicates = pd.DataFrame(
            [
                metrics(
                    np.bincount(
                        rng.integers(0, n_groups, n_groups), minlength=n_groups
                    )[codes].astype(float)
                )
                for _ in range(n_boot)
            ]
        )
        return pd.DataFrame(
            {
                "estimate": pd.Series(metrics(np.ones(len(y)))),
                "ci_lower": replicates.quantile(alpha / 2),
                "ci_upper": replicates.quantile(1 - alpha / 2),
            }
        ).rename_axis("metric")

    def pseudo_r2(self) -> pd.DataFrame:
        """Out-of-fold Cox & Snell and Nagelkerke R² per fold (logistic models only)."""
        scores = self._require_cv()
        final = (
            self.pipeline[-1]
            if hasattr(self.pipeline, "named_steps")
            else self.pipeline
        )
        if not isinstance(final, _linear.LogisticRegression):
            raise ValueError("pseudo-R² only applies to a logistic regression")
        rows = []
        for model, test in zip(
            scores["estimator"], scores["indices"]["test"], strict=True
        ):
            x_te, y_te = self.x.iloc[test], self.y.iloc[test]
            rows.append(
                {
                    "cox_snell": cox_snell_r2(model, x_te, y_te),
                    "nagelkerke": nagelkerke_r2(model, x_te, y_te),
                }
            )
        return pd.DataFrame(rows).rename_axis("fold")

    def train_test(self) -> pd.DataFrame:
        """Mean and std of each metric on each fold's train and test rows.

        Train scores reuse the fitted fold models on the rows they were fitted
        on (samplers only act during fit). ``gap`` is train minus test.
        """
        scores = self._require_cv()
        scorers = scoring(self.threshold)
        train = pd.DataFrame(
            [
                {
                    m: _metrics.get_scorer(s)(
                        model, self.x.iloc[rows], self.y.iloc[rows]
                    )
                    for m, s in scorers.items()
                }
                for model, rows in zip(
                    scores["estimator"], scores["indices"]["train"], strict=True
                )
            ]
        )
        test = {m: np.asarray(scores[f"test_{m}"]) for m in scorers}
        table = pd.DataFrame(
            {
                "train_mean": [train[m].mean() for m in scorers],
                "train_std": [np.std(train[m]) for m in scorers],
                "test_mean": [test[m].mean() for m in scorers],
                "test_std": [np.std(test[m]) for m in scorers],
            },
            index=pd.Index(list(scorers), name="metric"),
        )
        table["gap"] = table["train_mean"] - table["test_mean"]
        return table

    def threshold_tradeoff(
        self, thresholds: Sequence[float] | None = None
    ) -> pd.DataFrame:
        """Precision and recall (mean and std across folds) at each threshold k.

        With no positive prediction, precision counts as 1.
        """
        self._require_cv()
        assert self.probas is not None
        ks = (
            np.linspace(0.01, 0.99, 100)
            if thresholds is None
            else np.asarray(thresholds)
        )
        precision, recall = [], []
        for y_te, proba in self.probas:
            fold_p, fold_r = [], []
            for k in ks:
                pred = (proba >= k).astype(int)
                tp = np.sum((y_te == 1) & (pred == 1))
                fp = np.sum((y_te == 0) & (pred == 1))
                fn = np.sum((y_te == 1) & (pred == 0))
                fold_p.append(tp / (tp + fp) if (tp + fp) > 0 else 1.0)
                fold_r.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            precision.append(fold_p)
            recall.append(fold_r)
        return pd.DataFrame(
            {
                "precision_mean": np.mean(precision, axis=0),
                "precision_std": np.std(precision, axis=0),
                "recall_mean": np.mean(recall, axis=0),
                "recall_std": np.std(recall, axis=0),
            },
            index=pd.Index(ks, name="k"),
        )

    def confusion(self) -> np.ndarray:
        """Confusion matrix of the pooled out-of-fold predictions at the threshold."""
        self._require_cv()
        assert self.probas is not None
        y_true = np.concatenate([y_te for y_te, _ in self.probas])
        y_pred = np.concatenate([p >= self.threshold for _, p in self.probas]).astype(
            int
        )
        return np.asarray(_metrics.confusion_matrix(y_true, y_pred))

    # ----------------------------------------------------------- features
    def _steps(self, *required: str) -> dict[str, Any]:
        steps = dict(getattr(self.pipeline, "named_steps", {}))
        missing = [s for s in required if s not in steps]
        if missing:
            raise ValueError(f"the pipeline needs steps named {list(required)}")
        return steps

    def selected_features(self, estimator: Any) -> np.ndarray:
        """Features kept by the ``select_vars`` step of a fitted fold pipeline.

        Names pass through every earlier step that has
        ``get_feature_names_out``, so the selector's mask applies to the
        columns it actually received.
        """
        pipeline = self.fitted_pipeline(estimator)
        steps = list(pipeline.named_steps)
        names = np.asarray(self.x.columns, dtype=object)
        for name in steps[: steps.index("select_vars")]:
            step = pipeline.named_steps[name]
            if hasattr(step, "get_feature_names_out"):
                names = step.get_feature_names_out(names)
        mask = np.asarray(pipeline.named_steps["select_vars"].get_support(), dtype=bool)
        return np.asarray(names)[mask]

    def feature_frequency(self) -> pd.DataFrame:
        """How often each feature was selected across folds (``count``, ``pct``)."""
        scores = self._require_cv()
        self._steps("imputer", "select_vars")
        counts: Counter[str] = Counter()
        for estimator in scores["estimator"]:
            counts.update(self.selected_features(estimator))
        n_folds = len(scores["estimator"])
        table = (
            pd.DataFrame(counts.items(), columns=["variable", "count"])
            .sort_values(by="count", ascending=False)
            .reset_index(drop=True)
        )
        table["pct"] = (table["count"] / n_folds) * 100
        return table

    def coefficients(self) -> pd.DataFrame:
        """Mean, std and selection count of each selected feature's coefficient.

        Needs ``imputer``, ``select_vars`` and ``model`` steps and a linear
        model. For a logistic regression adds the adjusted odds ratio
        ``aor = exp(mean coefficient)`` and its range across folds.
        """
        scores = self._require_cv()
        steps = self._steps("imputer", "select_vars", "model")
        if not hasattr(self.fitted_pipeline(scores["estimator"][0])["model"], "coef_"):
            raise ValueError("the model has no coef_: only linear models apply")
        records = [
            {"fold": i, "feature": name, "coefficient": coef}
            for i, estimator in enumerate(scores["estimator"])
            for name, coef in zip(
                self.selected_features(estimator),
                self.fitted_pipeline(estimator).named_steps["model"].coef_[0],
                strict=False,
            )
        ]
        per_fold = pd.DataFrame(records).groupby("feature")["coefficient"]
        table = pd.DataFrame(
            {
                "coef_mean": per_fold.mean(),
                "coef_std": per_fold.std(),
                "times_selected": per_fold.count(),
            }
        ).sort_values(by="times_selected", ascending=False)
        table["pct"] = (table["times_selected"] / len(scores["estimator"])) * 100
        if isinstance(steps["model"], _linear.LogisticRegression):
            table["aor"] = np.exp(table["coef_mean"])
            table["aor_min"] = np.exp(per_fold.min())
            table["aor_max"] = np.exp(per_fold.max())
        return table

    # ------------------------------------------------------- grid search
    def best_params(self) -> pd.DataFrame:
        """Hyper-parameters the grid search chose in each outer fold."""
        scores = self._require_cv()
        if self.grid is None:
            raise ValueError("there was no hyper-parameter search: pass grid=")
        return pd.DataFrame(
            [estimator.best_params_ for estimator in scores["estimator"]]
        ).rename_axis("fold")

    def stability(self) -> dict[str, pd.DataFrame]:
        """How consistently the grid search chose each set and each value.

        Returns
        -------
        dict
            ``per_fold`` (one row per fold); ``sets`` (each distinct full
            combination with ``count``, ``folds`` and ``pct``, most chosen
            first: its ``pct`` is the set's stability); ``values`` (each
            value of each parameter with ``count`` and ``pct``);
            ``parameters`` (per parameter: ``modal_value``, ``modal_count``,
            ``stability`` and ``n_distinct``); ``labels`` (per-fold values
            as compared: non-scalar values by repr, missing as NaN).
        """
        per_fold = self.best_params()
        scores = self._require_cv()
        params = list(per_fold.columns)
        labels = pd.DataFrame(
            [
                {k: _value_label(v) for k, v in estimator.best_params_.items()}
                for estimator in scores["estimator"]
            ],
            columns=params,
            dtype=object,
        ).rename_axis("fold")
        n_folds = len(labels)
        sets = (
            labels.reset_index()
            .groupby(params, dropna=False, sort=False)["fold"]
            .agg(count="count", folds=list)
            .reset_index()
            .sort_values("count", ascending=False, kind="stable")
            .reset_index(drop=True)
        )
        sets["pct"] = sets["count"] / n_folds * 100
        values = (
            labels.melt(var_name="parameter", value_name="value")
            .groupby(["parameter", "value"], dropna=False, sort=False)
            .size()
            .rename("count")
            .reset_index()
            .sort_values(["parameter", "count"], ascending=[True, False], kind="stable")
            .reset_index(drop=True)
        )
        values["pct"] = values["count"] / n_folds * 100
        modal = values.groupby("parameter", sort=False).head(1).set_index("parameter")
        parameters = pd.DataFrame(
            {
                "modal_value": modal["value"],
                "modal_count": modal["count"],
                "stability": modal["pct"],
                "n_distinct": values.groupby("parameter").size(),
            }
        ).reindex(params)
        parameters.index.name = "parameter"
        return {
            "per_fold": per_fold,
            "sets": sets,
            "values": values,
            "parameters": parameters,
            "labels": labels,
        }
