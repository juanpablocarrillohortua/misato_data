"""Behaviour of the named palettes, as a user would switch them."""

from dataclasses import FrozenInstanceError

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex, to_rgb
from matplotlib.text import Text

import misato as ms
from misato.config import palettes

NAMES = ("rei", "misato", "asuka")


def luminance(colour: str) -> float:
    """WCAG relative luminance."""

    def channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in to_rgb(colour))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {"value": rng.normal(size=60), "group": np.repeat(["a", "b", "c"], 20)}
    )


def test_the_three_palettes_are_named_after_eva_pilots() -> None:
    assert tuple(palettes.PALETTES) == NAMES


def test_rei_is_the_default_and_keeps_todays_colours() -> None:
    assert ms.get_option("palette") == "rei"
    rei = palettes.current()
    assert rei.ink == "#1F2E3D" and rei.background == "white"
    assert rei.categorical[:3] == ("#5BA7DE", "#E28585", "#7FC4A0")


def test_switching_the_palette_option_changes_the_current_palette() -> None:
    with ms.option_context(palette="misato"):
        assert palettes.current() is palettes.PALETTES["misato"]
    assert palettes.current() is palettes.PALETTES["rei"]


def test_an_unknown_palette_is_rejected_with_the_names() -> None:
    with pytest.raises(ValueError, match="rei.*misato.*asuka"):
        ms.set_option("palette", "shinji")


@pytest.mark.parametrize("name", NAMES)
def test_every_palette_text_is_readable_on_its_background(name: str) -> None:
    p = palettes.PALETTES[name]
    assert contrast(p.ink, p.background) >= 4.5
    assert contrast(p.text, p.background) >= 4.5
    assert contrast(p.plain, p.background) >= 4.5
    assert contrast(p.subtle, p.background) >= 3


@pytest.mark.parametrize("name", NAMES)
def test_every_palette_has_the_same_series_shape_as_rei(name: str) -> None:
    p, rei = palettes.PALETTES[name], palettes.PALETTES["rei"]
    assert len(set(p.categorical)) == len(rei.categorical) == 8
    assert len(p.sets) == len(rei.sets) and len(p.value_ramp) == len(rei.value_ramp)
    assert set(p.intervals) == set(rei.intervals)


def test_misato_paints_the_figure_dark(frame: pd.DataFrame) -> None:
    misato = palettes.PALETTES["misato"]
    with ms.option_context(palette="misato"):
        ax = ms.plots.boxplot(frame, "value", "group")
    assert to_hex(ax.figure.get_facecolor()) == misato.background.lower()
    assert to_hex(ax.get_facecolor()) == misato.background.lower()
    assert to_hex(ax.yaxis.label.get_color()) == misato.text.lower()
    ticks = {to_hex(t.get_color()) for t in ax.get_yticklabels()}
    assert ticks == {misato.plain.lower()}


def test_rei_leaves_matplotlibs_surfaces_alone(frame: pd.DataFrame) -> None:
    ax = ms.plots.boxplot(frame, "value", "group")
    assert to_hex(ax.figure.get_facecolor()) == "#ffffff"
    assert {to_hex(t.get_color()) for t in ax.get_yticklabels()} == {"#000000"}


def test_a_palette_name_as_palette_argument_colours_the_groups(
    frame: pd.DataFrame,
) -> None:
    ax = ms.plots.hist(frame, "value", "group", palette="asuka")
    first = ax.patches[0].get_facecolor()
    assert to_hex(first) == palettes.PALETTES["asuka"].categorical[0].lower()
    assert to_hex(ax.figure.get_facecolor()) == "#ffffff"  # surfaces stay rei's


def test_painting_does_not_leak_into_the_next_plain_figure(frame: pd.DataFrame) -> None:
    with ms.option_context(palette="misato"):
        ms.plots.boxplot(frame, "value", "group")
    fig, ax = plt.subplots()
    assert to_hex(fig.get_facecolor()) == "#ffffff"
    assert to_hex(ax.get_facecolor()) == "#ffffff"


def colour_of(ax: plt.Axes, text: str) -> str:
    """Colour of the text artist showing ``text`` in the axes' figure."""
    (found,) = [a for a in ax.figure.findobj(Text) if a.get_text() == text]
    return to_hex(found.get_color())


def test_misato_paints_spines_legends_and_default_text(frame: pd.DataFrame) -> None:
    misato = palettes.PALETTES["misato"]
    with ms.option_context(palette="misato", locale="en"):
        ax = ms.plots.hist(frame, "value", "group")
        drawn = ms.plots.boxplot(frame, "value", "group")
    assert to_hex(ax.spines["bottom"].get_edgecolor()) == misato.frame.lower()
    legend = ax.get_legend()
    assert to_hex(legend.get_frame().get_facecolor()) == misato.background.lower()
    assert {to_hex(t.get_color()) for t in legend.get_texts()} == {misato.plain.lower()}
    # A colour the chart chose itself is kept: the title is in ink, not plain.
    assert colour_of(drawn, "Distribution of Value by Group") == misato.ink.lower()


def test_misato_keeps_tick_labels_a_chart_coloured_itself() -> None:
    misato = palettes.PALETTES["misato"]
    data = pd.DataFrame(
        {"y": [1.0, 2, 3, 4, 5], "a": [2.0, 4, 5, 4, 5], "b": [5.0, 3, 2, 2, 1]}
    )
    with ms.option_context(palette="misato"):
        ax = ms.plots.target_correlation(data, "y", ["a", "b"])
    assert {to_hex(t.get_color()) for t in ax.get_yticklabels()} == {
        misato.value_text.lower()
    }


def test_misato_paints_charts_that_return_several_panels(frame: pd.DataFrame) -> None:
    misato = palettes.PALETTES["misato"]
    with ms.option_context(palette="misato"):
        panels = ms.plots.faceted_hist(frame, "value", "group", kde=False)
    assert to_hex(panels[0].figure.get_facecolor()) == misato.background.lower()


def test_painted_charts_keep_their_name_and_help() -> None:
    assert ms.plots.hist.__name__ == "hist"
    assert "Histogram" in (ms.plots.hist.__doc__ or "")


def test_a_palette_cannot_be_changed_in_place() -> None:
    with pytest.raises(FrozenInstanceError):
        palettes.PALETTES["rei"].ink = "#000000"  # type: ignore[misc]


def test_misato_paints_tick_marks_in_the_frame_colour(frame: pd.DataFrame) -> None:
    misato = palettes.PALETTES["misato"]
    with ms.option_context(palette="misato"):
        ax = ms.plots.boxplot(frame, "value", "group")
    mark = ax.yaxis.get_major_ticks()[0].tick1line
    assert to_hex(mark.get_color()) == misato.frame.lower()


def test_misato_paints_a_default_legend_frame() -> None:
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from misato.evaluation import CVEvaluator
    from misato.plots import evaluation
    from tests.fixtures.datasets import classification

    x, y, groups = classification()
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    evaluator = CVEvaluator(pipe, x, y, 0.5, groups, n_jobs=1, cache=False).evaluate()
    misato = palettes.PALETTES["misato"]
    with ms.option_context(palette="misato"):
        ax = evaluation.threshold_curve(evaluator)
    legend = ax.get_legend()
    assert to_hex(legend.get_frame().get_facecolor()) == misato.background.lower()
