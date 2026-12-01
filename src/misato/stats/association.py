"""Dependence between variables, one row per tested pair.

Layer: computation. Three entry points:

- :func:`categorical` — chi-square of a categorical target against
  categorical features, with Cochran's rule and Bonferroni-adjusted
  residuals as post-hoc.
- :func:`numeric_by_category` — a numeric target compared across the
  levels of categorical features (t / Welch / Mann-Whitney / ANOVA /
  Kruskal-Wallis, with Tukey or Bonferroni Mann-Whitney post-hoc).
- :func:`against_target` — any features against any target, choosing the
  test from the kind of both (:func:`misato._core.kinds.infer_kind`).

Text values (test names, decisions, conclusions) come from the active
locale; statistics are rounded as reported.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from misato._core.i18n import t
from misato._core.kinds import KINDS, Kind, infer_kind
from misato._core.validation import require_columns
from misato.config.defaults import (
    ALPHA,
    COCHRAN_MAX_PCT,
    GROUP_SHAPIRO_MAX_N,
    MAX_CATEGORIES,
    MAX_POSTHOC_CELLS,
    MIN_EXPECTED,
    N_MIN,
    RESIDUAL_MIN,
)

Row = dict[str, Any]
#: ``(statistic, p-value, test name, post-hoc text)``.
GroupTest = tuple[float, float, str, str]


# ----------------------------------------------------------------- shared text
def _yes_no(flag: bool) -> str:
    return t("association.yes" if flag else "association.no")


def _decision(reject: bool) -> str:
    return t("association.rejected" if reject else "association.not_rejected")


def _features(features: Hashable | Iterable[Hashable]) -> list[Hashable]:
    if isinstance(features, str) or not isinstance(features, Iterable):
        return [features]
    return list(features)


# ------------------------------------------------------ numeric across groups
def _group_normality_p(values: np.ndarray) -> float:
    """Shapiro-Wilk p below ``GROUP_SHAPIRO_MAX_N``, else D'Agostino-Pearson.

    Too few or constant values count as not normal (p = 0).
    """
    if len(values) < 3 or np.ptp(values) == 0:
        return 0.0
    try:
        if len(values) < GROUP_SHAPIRO_MAX_N:
            return float(stats.shapiro(values).pvalue)
        return float(stats.normaltest(values).pvalue)
    except ValueError:
        return 0.0


def _pairs_text(pairs: list[str]) -> str:
    return "; ".join(pairs) if pairs else t("association.no_significant_pairs")


def _tukey(groups: list[np.ndarray], levels: list[str], alpha: float) -> str:
    p = stats.tukey_hsd(*groups).pvalue
    return _pairs_text(
        [
            f"{levels[i]} vs {levels[j]} (p={p[i, j]:.4f})"
            for i, j in combinations(range(len(groups)), 2)
            if p[i, j] < alpha
        ]
    )


def _bonferroni_mann_whitney(
    groups: list[np.ndarray], levels: list[str], alpha: float
) -> str:
    index_pairs = list(combinations(range(len(groups)), 2))
    m = len(index_pairs)
    pairs = []
    for i, j in index_pairs:
        p = min(stats.mannwhitneyu(groups[i], groups[j]).pvalue * m, 1.0)
        if p < alpha:
            pairs.append(f"{levels[i]} vs {levels[j]} (p={p:.4f})")
    return _pairs_text(pairs)


def _groups(
    values: pd.Series, categories: pd.Series, n_min: int
) -> tuple[pd.DataFrame, list[str], list[np.ndarray]]:
    sub = pd.DataFrame({"value": values, "group": categories}).dropna()
    data = [
        (str(level), g["value"].astype(float).to_numpy())
        for level, g in sub.groupby("group", observed=True)
    ]
    data = [(level, g) for level, g in data if len(g) >= n_min]
    return sub, [d[0] for d in data], [d[1] for d in data]


def _two_groups(groups: list[np.ndarray], normal: bool, equal_var: bool) -> GroupTest:
    if normal:
        statistic, p = stats.ttest_ind(groups[0], groups[1], equal_var=equal_var)
        return (
            statistic,
            p,
            t("association.student" if equal_var else "association.welch"),
            "",
        )
    statistic, p = stats.mannwhitneyu(groups[0], groups[1])
    return statistic, p, t("association.mann_whitney"), ""


def _many_groups(
    groups: list[np.ndarray], levels: list[str], normal: bool, alpha: float
) -> GroupTest:
    if normal:
        statistic, p = stats.f_oneway(*groups)
        post_hoc = _tukey(groups, levels, alpha) if p < alpha else ""
        return statistic, p, t("association.anova"), post_hoc
    statistic, p = stats.kruskal(*groups)
    post_hoc = _bonferroni_mann_whitney(groups, levels, alpha) if p < alpha else ""
    return statistic, p, t("association.kruskal"), post_hoc


def _compare_groups(
    values: pd.Series, categories: pd.Series, alpha: float, n_min: int
) -> Row:
    """Numeric values compared across category levels with at least ``n_min`` rows."""
    sub, levels, groups = _groups(values, categories, n_min)
    if len(groups) < 2:
        return {
            "n_groups": len(groups),
            "applicable": False,
            "reason": t("association.too_few_groups", n_min=n_min),
        }
    normal = all(_group_normality_p(g) > alpha for g in groups)
    equal_var = stats.levene(*groups, center="median").pvalue > alpha
    if len(groups) == 2:
        statistic, p, name, post_hoc = _two_groups(groups, normal, equal_var)
    else:
        statistic, p, name, post_hoc = _many_groups(groups, levels, normal, alpha)
    reject = p < alpha
    return {
        "n_groups": len(groups),
        "applicable": True,
        "n": len(sub),
        "test": name,
        "statistic": round(float(statistic), 4),
        "p_value": round(float(p), 6),
        "normality": _yes_no(normal),
        "homoscedasticity": _yes_no(equal_var),
        "decision": _decision(reject),
        "conclusion": t(
            "association.dependent_numeric"
            if reject
            else "association.independent_numeric"
        ),
        "post_hoc": post_hoc,
    }


def numeric_by_category(
    df: pd.DataFrame,
    target: Hashable,
    features: Hashable | Iterable[Hashable],
    *,
    alpha: float | None = None,
    n_min: int = N_MIN,
) -> pd.DataFrame:
    """Test whether numeric ``target`` differs across each categorical feature's levels.

    Two groups: Student / Welch t when every group is normal (Welch when
    variances differ by Levene), else Mann-Whitney U. More groups: ANOVA
    with Tukey HSD, else Kruskal-Wallis with Bonferroni Mann-Whitney.
    Groups smaller than ``n_min`` are left out.

    Returns
    -------
    DataFrame, one row per feature, sorted by p-value.
    """
    alpha = ALPHA if alpha is None else alpha
    names = _features(features)
    require_columns(df, target, *names)
    rows = []
    for feature in names:
        sub = df[[target, feature]].dropna()
        result = _compare_groups(sub[target], sub[feature], alpha, n_min)
        row: Row = {
            "target": target,
            "feature": feature,
            "n_groups": result["n_groups"],
        }
        if result["applicable"]:
            row |= {k: result[k] for k in _GROUP_FIELDS}
        else:
            row |= _not_applicable_groups(result["reason"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


_GROUP_FIELDS = (
    "test",
    "statistic",
    "p_value",
    "normality",
    "homoscedasticity",
    "decision",
    "conclusion",
    "post_hoc",
)


def _not_applicable_groups(reason: str) -> Row:
    return {
        "test": t("association.not_applicable"),
        "statistic": np.nan,
        "p_value": np.nan,
        "normality": np.nan,
        "homoscedasticity": np.nan,
        "decision": t("association.not_evaluated"),
        "conclusion": reason,
        "post_hoc": "",
    }


# ------------------------------------------------- categorical, Cochran rule
def _cochran(expected: np.ndarray) -> tuple[bool, float, str]:
    """Cochran's rule: ``(holds, % cells expecting < 5, detail)``."""
    cells = expected.ravel()
    below_5 = int((cells < MIN_EXPECTED).sum())
    below_1 = int((cells < 1).sum())
    pct_5 = 100 * below_5 / cells.size
    failures = []
    if expected.shape == (2, 2):
        if below_5:
            failures.append(t("association.cochran_2x2", n=below_5))
    else:
        if below_1:
            failures.append(t("association.cochran_below_1", n=below_1))
        if pct_5 > COCHRAN_MAX_PCT:
            failures.append(t("association.cochran_below_5", n=below_5, pct=pct_5))
    if not failures:
        return True, pct_5, t("association.cochran_ok")
    failures.append(t("association.cochran_advice"))
    return False, pct_5, "; ".join(failures)


def cramers_v(chi2: float, n: float, shape: tuple[int, int]) -> float:
    """Cramér's V from a chi-square statistic."""
    return float(np.sqrt(chi2 / (n * (min(shape) - 1))))


def _adjusted_residual_cells(
    table: pd.DataFrame, expected: np.ndarray, alpha: float
) -> str:
    """Cells whose adjusted standardised residual is significant (Bonferroni).

    ``+``: more cases than independence predicts; ``-``: fewer.
    """
    observed = table.to_numpy(dtype=float)
    n = observed.sum()
    p_row = observed.sum(axis=1, keepdims=True) / n
    p_col = observed.sum(axis=0, keepdims=True) / n
    residuals = (observed - expected) / np.sqrt(expected * (1 - p_row) * (1 - p_col))
    z_critical = stats.norm.ppf(1 - alpha / (2 * observed.size))
    cells = [
        (abs(r), f"{row} × {col} ({'+' if r > 0 else '-'}, r={r:.2f})")
        for i, row in enumerate(table.index)
        for j, col in enumerate(table.columns)
        if abs(r := residuals[i, j]) > z_critical
    ]
    cells.sort(reverse=True)
    if not cells:
        return t("association.no_significant_cells")
    return "; ".join(text for _, text in cells)


def _chi2_cochran_row(table: pd.DataFrame, alpha: float) -> Row:
    result = stats.chi2_contingency(table)
    expected = result.expected_freq
    holds, pct_5, detail = _cochran(expected)
    observed = table.to_numpy(dtype=float)
    uncorrected = float(((observed - expected) ** 2 / expected).sum())
    reject = result.pvalue < alpha
    return {
        "test": t("association.chi2_yates" if result.dof == 1 else "association.chi2"),
        "statistic": round(float(result.statistic), 4),
        "dof": int(result.dof),
        "p_value": round(float(result.pvalue), 6),
        "cramers_v": round(
            cramers_v(uncorrected, float(observed.sum()), table.shape), 4
        ),
        "min_expected": round(float(expected.min()), 2),
        "pct_expected_below_5": round(pct_5, 1),
        "frequency_assumption": _yes_no(holds),
        "independence_assumption": t("association.independence_unverifiable"),
        "assumption_detail": detail,
        "decision": _decision(reject),
        "conclusion": t(
            "association.dependent_categorical" if reject else "association.independent"
        ),
        "post_hoc": _adjusted_residual_cells(table, expected, alpha) if reject else "",
    }


def _chi2_not_applicable() -> Row:
    return {
        "test": t("association.not_applicable"),
        "statistic": np.nan,
        "dof": np.nan,
        "p_value": np.nan,
        "cramers_v": np.nan,
        "min_expected": np.nan,
        "pct_expected_below_5": np.nan,
        "frequency_assumption": np.nan,
        "independence_assumption": np.nan,
        "assumption_detail": t("association.needs_2x2"),
        "decision": t("association.not_evaluated"),
        "conclusion": t("association.single_level"),
        "post_hoc": "",
    }


def categorical(
    df: pd.DataFrame,
    target: Hashable,
    features: Hashable | Iterable[Hashable],
    *,
    alpha: float | None = None,
) -> pd.DataFrame:
    """Chi-square test of independence of ``target`` against each categorical feature.

    Reports Cramér's V, Cochran's rule on expected frequencies, and for a
    rejected H0 the cells with significant adjusted residuals (Bonferroni).
    Works on raw counts: weighted or clustered samples make p-values optimistic.

    Returns
    -------
    DataFrame, one row per feature, sorted by p-value.
    """
    alpha = ALPHA if alpha is None else alpha
    names = _features(features)
    require_columns(df, target, *names)
    rows = []
    for feature in names:
        sub = df[[feature, target]].dropna()
        table = pd.crosstab(sub[feature], sub[target])
        r, c = table.shape
        row: Row = {
            "target": target,
            "feature": feature,
            "table": f"{r}x{c}",
            "n": len(sub),
        }
        row |= (
            _chi2_not_applicable()
            if r < 2 or c < 2
            else _chi2_cochran_row(table, alpha)
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)


# --------------------------------------------------- any against any target
_AGAINST_COLUMNS = [
    "feature",
    "feature_kind",
    "target",
    "target_kind",
    "n",
    "n_groups",
    "test",
    "statistic",
    "p_value",
    "normality",
    "homoscedasticity",
    "assumption_ok",
    "cramers_v",
    "decision",
    "conclusion",
    "post_hoc",
]


def _not_applicable(row: Row, reason: str) -> Row:
    row |= {
        "test": t("association.not_applicable"),
        "decision": t("association.not_evaluated"),
        "conclusion": reason,
    }
    return row


def _residual_cells(table: pd.DataFrame, expected: np.ndarray) -> str:
    """Cells whose Pearson residual exceeds ``RESIDUAL_MIN``, largest first."""
    residuals = (table.to_numpy() - expected) / np.sqrt(expected)
    hits = list(zip(*np.where(np.abs(residuals) > RESIDUAL_MIN), strict=True))
    if not hits:
        return t("association.no_notable_cells")
    cells = [
        f"{table.index[i]}|{table.columns[j]} (r={residuals[i, j]:+.2f})"
        for i, j in hits
    ]
    keys = [-abs(float(f"{residuals[i, j]:+.2f}")) for i, j in hits]
    return "; ".join(cells[i] for i in np.argsort(keys)[:MAX_POSTHOC_CELLS])


def _against_categorical(
    row: Row, x: pd.Series, y: pd.Series, alpha: float, n_min: int
) -> Row:
    """Chi-square, or Fisher's exact test on a 2x2 with small expected counts."""
    table = pd.crosstab(x, y)
    table = table.loc[table.sum(axis=1) >= n_min, table.sum(axis=0) >= n_min]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return _not_applicable(row, t("association.too_few_levels", n_min=n_min))
    chi2, p, _, expected = stats.chi2_contingency(table)
    assumption = bool((expected >= MIN_EXPECTED).all())
    n = int(table.to_numpy().sum())
    name, statistic = t("association.chi2_pearson"), chi2
    if not assumption and table.shape == (2, 2):
        statistic, p = stats.fisher_exact(table)
        name = t("association.fisher")
    reject = p < alpha
    row |= {
        "n": n,
        "n_groups": table.shape[0] * table.shape[1],
        "test": name,
        "statistic": round(float(statistic), 4),
        "p_value": round(float(p), 6),
        "assumption_ok": _yes_no(assumption),
        "cramers_v": round(cramers_v(chi2, n, table.shape), 4),
        "decision": _decision(reject),
        "conclusion": t(
            "association.dependent_categories" if reject else "association.independent"
        ),
        "post_hoc": _residual_cells(table, expected) if reject else "",
    }
    return row


def _against_groups(
    row: Row, values: pd.Series, categories: pd.Series, alpha: float, n_min: int
) -> Row:
    result = _compare_groups(values, categories, alpha, n_min)
    row["n_groups"] = result["n_groups"]
    if not result["applicable"]:
        return _not_applicable(row, result["reason"])
    row |= {k: result[k] for k in ("n", *_GROUP_FIELDS)}
    return row


def _against_numeric(
    row: Row, x: pd.Series, y: pd.Series, kinds: tuple[Kind, Kind], alpha: float
) -> Row:
    """Kendall's tau-b with a discrete side, Pearson when both normal, else Spearman."""
    sub = pd.DataFrame({"x": x, "y": y}).dropna().astype(float)
    if len(sub) < 3 or sub["x"].nunique() < 2 or sub["y"].nunique() < 2:
        return _not_applicable(row, t("association.too_small"))
    a, b = sub["x"].to_numpy(), sub["y"].to_numpy()
    normal = _group_normality_p(a) > alpha and _group_normality_p(b) > alpha
    if "discrete" in kinds:
        result, name = stats.kendalltau(a, b), t("association.kendall")
    elif normal:
        result, name = stats.pearsonr(a, b), t("association.pearson")
    else:
        result, name = stats.spearmanr(a, b), t("association.spearman")
    statistic, p = float(result.statistic), float(result.pvalue)
    reject = p < alpha
    row |= {
        "n": len(sub),
        "test": name,
        "statistic": round(statistic, 4),
        "p_value": round(p, 6),
        "normality": _yes_no(normal),
        "decision": _decision(reject),
        "conclusion": (
            t("association.dependent_monotonic", value=statistic)
            if reject
            else t("association.independent")
        ),
    }
    return row


def _check_kinds(kinds: Mapping[Hashable, str]) -> None:
    bad = [k for k in kinds.values() if k not in KINDS]
    if bad:
        raise ValueError(f"kinds must use {list(KINDS)}; got {bad}")


def against_target(
    df: pd.DataFrame,
    target: Hashable,
    features: Hashable | Iterable[Hashable],
    *,
    alpha: float | None = None,
    n_min: int = N_MIN,
    max_categories: int = MAX_CATEGORIES,
    kinds: Mapping[Hashable, Kind] | None = None,
) -> pd.DataFrame:
    """Test each feature against ``target``, choosing the test from both kinds.

    categorical vs categorical: chi-square (Fisher on a 2x2 with expected
    counts below ``MIN_EXPECTED``) with Cramér's V. numeric vs categorical
    (either way round): as :func:`numeric_by_category`. numeric vs numeric:
    Kendall's tau-b if either side is discrete, Pearson if both are normal,
    else Spearman. ``kinds`` forces the kind of named columns.

    Returns
    -------
    DataFrame, one row per feature, sorted by p-value; columns that do not
    apply to the test used are NaN.
    """
    alpha = ALPHA if alpha is None else alpha
    names = _features(features)
    forced = dict(kinds or {})
    _check_kinds(forced)
    require_columns(df, target, *names)
    if target in names:
        raise ValueError(f"{target!r} is the target and cannot also be a feature")

    def kind_of(column: Hashable) -> Kind:
        return forced.get(column) or infer_kind(df[column], max_categories)

    target_kind = kind_of(target)
    rows = []
    for feature in names:
        feature_kind = kind_of(feature)
        sub = df[[feature, target]].dropna()
        row: Row = dict.fromkeys(_AGAINST_COLUMNS, np.nan) | {
            "feature": feature,
            "feature_kind": feature_kind,
            "target": target,
            "target_kind": target_kind,
            "n": len(sub),
            "post_hoc": "",
        }
        if sub.empty or sub[feature].nunique() < 2:
            rows.append(_not_applicable(row, t("association.no_data")))
            continue
        x, y = sub[feature], sub[target]
        rows.append(_dispatch(row, x, y, (feature_kind, target_kind), alpha, n_min))
    return (
        pd.DataFrame(rows, columns=_AGAINST_COLUMNS)
        .sort_values("p_value")
        .reset_index(drop=True)
    )


def _dispatch(
    row: Row,
    x: pd.Series,
    y: pd.Series,
    kinds: tuple[Kind, Kind],
    alpha: float,
    n_min: int,
) -> Row:
    x_categorical, y_categorical = (k == "categorical" for k in kinds)
    if x_categorical and y_categorical:
        return _against_categorical(row, x, y, alpha, n_min)
    if x_categorical:
        return _against_groups(row, y, x, alpha, n_min)
    if y_categorical:
        return _against_groups(row, x, y, alpha, n_min)
    return _against_numeric(row, x, y, kinds, alpha)
