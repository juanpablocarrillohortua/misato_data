# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`misato` is a pip package (`pip install misato`, `import misato`) for EDA, statistical tests and model diagnostics on pandas DataFrames. Python ≥3.11. It uses a src layout under `src/misato/` and is built with hatchling. The version lives in `src/misato/__init__.py`.

Right now it is a **skeleton**: every module holds only a docstring saying what it will contain and which reference file it absorbs. Functionality is ported from the **untracked** folder `initial_set_(intended_to_discard)/`, the original notebook helpers. Port and refactor from that folder. Never import from it, and do not commit it.

## Commands

```sh
pip install -e ".[dev]"           # dev install incl. all extras
pytest                            # all tests
pytest tests/test_stats/test_normality.py::test_name   # single test
ruff check src tests              # lint (numpy docstring convention)
mypy                              # strict type check of src/misato
python -m build                   # sdist + wheel
```

## Architecture rules

These rules are why the layout looks the way it does. Keep them when adding code.

1. **Layers with one-way dependencies:** `config` → `_core` → computation (`stats`, `diagnostics`, `evaluation`, `geo.regions/checks/distances`) → rendering (`plots`, `interactive`, `geo.maps`). Lower layers never import higher ones.
2. **Computation never imports matplotlib or plotly.** It returns DataFrames or result dataclasses (base type in `_core/types.py`). Every chart lives in `plots/` (static) or `interactive/` (plotly) and consumes those results. A test is written once in `stats/` and reused by any chart.
3. **Settings have exclusive files:**
   - Hex colours go **only** in `config/palettes.py` (including text, ink and grid colours).
   - Font sizes, spacing and which palette colour plays which role go only in `config/theme.py`, which references `palettes`.
   - Numeric thresholds and caps go only in `config/defaults.py`.
   - User-facing text goes only in `config/locales/{es,en}.toml`, read via `_core/i18n.py`. Spanish is the default and English the fallback.
   - Identifiers and docstrings are English; only rendered text is localised.
4. **Runtime options** use a pandas-style registry in `config/options.py`: `get_option`, `set_option`, `option_context`. Charts style their own artists from `THEME` (no `rcParams`, no `sns.set_theme`), so importing or calling misato never changes global state.
5. **Interchangeable algorithms register by name** in `_core/registry.py`. This covers normality tests, dependence tests and correlation methods. `test="auto"` resolves there.
6. **Calling contract:**
   - Plots: `func(df, x, hue=None, *, title=None, palette=None, ax=None, figsize=None) -> Axes`
   - Stats: `func(df, target, features=None, *, alpha=None) -> DataFrame | Result`
   - A `None` default means "read from config".
7. **Shared logic goes in `_core/`.** Column validation, variable-kind resolution, frequency tables (`tables.shares`), transforms, subsampling and formatting each live there once. Chart plumbing shared by renderers (palette resolution, axes creation, bar drawing, axis styling) lives in `plots/_base.py`. Before writing a helper in a public module, check `_core/`.
8. **Optional dependencies:**
   - The extras are `interactive` (plotly), `geo` (folium, IPython) and `ml` (scikit-learn).
   - Import them lazily through `_core/optional.py` so a missing extra raises an install hint.
   - Only `cache.py` uses joblib, and joblib is a core dependency. missingno is also a core dependency, used only by `plots/missing.py`.

## Parity tests

`tests/parity/` holds goldens captured from the legacy code (`tools/parity/capture.py`) and one `test_<unit>.py` per unit that calls the new API on the same case inputs (`tests/parity/cases.py`) and compares fingerprints: same data and same text, not colours. Intentional differences are listed in `tests/parity/DIFFERENCES.md`; old → new names in `docs/glossary.md`.

## Porting from the reference folder

Each module docstring names the reference functions it absorbs. Several reference files duplicate each other:
- The same palette and helpers are repeated across `fancy_barplot`, `fancy_hist` and `segmented_bars`.
- `join_plots` and `joint_plots` are near-duplicates.
- Normality, correlation and dependence tests are spread over several files.

Merge each concept into its single home rather than porting files one-to-one. Rename `fancy_*` and Spanish identifiers to English. The reference `README.md` in that folder documents the behaviour of `triple_plot`, `geo` and `map_graph`, including the edge cases to keep:
- `log_scale` and `log_transformation` cannot be used together.
- A missing coordinate counts as neither inside nor outside the box.
