"""Parity: misato.evaluation.cross_validation + plots.evaluation against
evaluador_cv.EvaluadorCV.
"""

import copy
from typing import Any

import pandas as pd
import pytest

from misato.evaluation.cross_validation import CVEvaluator
from misato.plots import evaluation as plots
from tests.parity.cases import classification, pipeline, selecting_pipeline
from tests.parity.check import assert_parity, case_names, golden
from tests.parity.fingerprint import assert_same, run

UNIT = "evaluation"
GRID = {"model__C": [0.1, 1.0]}


def evaluated(pipe: Any = None, **kw: Any) -> CVEvaluator:
    x, y, groups = classification()
    return CVEvaluator(
        pipe if pipe is not None else pipeline(),
        x,
        y,
        0.5,
        groups,
        n_jobs=1,
        cache=False,
        **kw,
    ).evaluate()


def without_timing(result: dict[str, Any]) -> dict[str, Any]:
    """Legacy-volatile: sklearn fit and score times differ on every run."""
    out = copy.deepcopy(result)
    if isinstance(out["result"], dict):
        for key in ("fit_time", "score_time"):
            out["result"].pop(key, None)
    return out


STABILITY_COLUMNS = {
    "sets": {"count": "Pliegues", "folds": "Folds", "pct": "Porcentaje"},
    "values": {
        "parameter": "Parametro",
        "value": "Valor",
        "count": "Pliegues",
        "pct": "Porcentaje",
    },
    "parameters": {
        "modal_value": "Valor_modal",
        "modal_count": "Pliegues_modal",
        "stability": "Estabilidad",
        "n_distinct": "Valores_distintos",
    },
}
LEGACY_STABILITY_KEYS = {
    "per_fold": "por_pliegue",
    "sets": "conjuntos",
    "values": "valores",
    "parameters": "parametros",
}


def legacy_stability() -> dict[str, pd.DataFrame]:
    tables = evaluated(grid=GRID).stability()
    out = {}
    for new, old in LEGACY_STABILITY_KEYS.items():
        table = tables[new].rename(columns=STABILITY_COLUMNS.get(new, {}))
        if new == "parameters":
            table = table.rename_axis("Parametro")
        out[old] = table
    return out


CALLS: dict[str, tuple[Any, tuple[str, ...]]] = {
    "evaluate": (lambda: evaluated().scores, ("result", "error")),
    "variable_frequency": (
        lambda: (
            evaluated(selecting_pipeline())
            .feature_frequency()
            .rename(
                columns={
                    "variable": "Variable",
                    "count": "Frecuencia",
                    "pct": "Porcentaje",
                }
            )
        ),
        ("result", "error"),
    ),
    "coefficients": (
        lambda: (
            evaluated(selecting_pipeline())
            .coefficients()
            .rename(
                columns={
                    "coef_mean": "Coef_Promedio",
                    "coef_std": "Coef_Std",
                    "times_selected": "Veces_Seleccionada",
                    "pct": "Porcentaje",
                    "aor": "AOR",
                    "aor_min": "AOR_Min",
                    "aor_max": "AOR_Max",
                }
            )
            .rename_axis("Característica")
        ),
        ("result", "error"),
    ),
    "pseudo_r2": (
        lambda: (
            evaluated()
            .pseudo_r2()
            .rename(columns={"cox_snell": "Cox_Snell", "nagelkerke": "Nagelkerke"})
        ),
        ("result", "error"),
    ),
    "bootstrap": (
        lambda: (
            evaluated()
            .bootstrap_ci(n_boot=200)
            .rename(
                columns={
                    "estimate": "estimacion",
                    "ci_lower": "ic_inf",
                    "ci_upper": "ic_sup",
                }
            )
            .rename_axis("metrica")
        ),
        ("result", "error"),
    ),
    "pr_curves": (lambda: plots.pr_curves(evaluated()), ("result", "figures", "error")),
    "threshold_curve": (
        lambda: plots.threshold_curve(evaluated()),
        ("result", "figures", "error"),
    ),
    "train_test": (
        lambda: plots.train_test_chart(evaluated()),
        ("result", "figures", "error"),
    ),
    "confusion": (
        lambda: plots.confusion_chart(evaluated()),
        ("result", "figures", "error"),
    ),
    "sets_plot": (
        lambda: plots.sets_chart(evaluated(grid=GRID)),
        ("result", "figures", "error"),
    ),
    "grid_params_plot": (
        lambda: plots.params_chart(evaluated(grid=GRID)),
        ("result", "figures", "error"),
    ),
    "final_fit": (lambda: evaluated().fit_final(), ("result", "error")),
    "grid_best_params": (
        lambda: evaluated(grid=GRID).best_params(),
        ("result", "error"),
    ),
    "grid_stability": (legacy_stability, ("result", "error")),
}


def test_every_case_is_covered() -> None:
    assert set(CALLS) | {"metrics_summary"} == case_names(UNIT)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_parity(name: str) -> None:
    call, keys = CALLS[name]
    assert_parity(UNIT, name, call, keys=keys, normalize=without_timing)


def test_metrics_summary_parity() -> None:
    """Legacy printed ``metric: mean ± std``; misato returns the table.

    The table, formatted the legacy way, must reproduce the printed lines
    (timing lines excluded: they are volatile).
    """
    expected = [
        line
        for line in golden(UNIT, "metrics_summary")["stdout"].splitlines()
        if line.startswith("test_")
    ]
    assert len(expected) == 5, expected  # one line per scorer
    summary = run(lambda: evaluated().metrics_summary())["result"]
    actual = [
        f"{metric}: {row['mean']:.3f} ± {row['std']:.3f}"
        for metric, row in summary.iterrows()
        if metric.startswith("test_")
    ]
    assert_same(actual, expected)
