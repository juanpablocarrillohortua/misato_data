# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`misato` is a pip package (`pip install misato`, `import misato`) for EDA, statistical tests and model diagnostics on pandas DataFrames. Python ≥3.11. It uses a src layout under `src/misato/` and is built with hatchling. The version lives in `src/misato/__init__.py`.

Every helper of the original notebooks has been ported and is checked against their output by `tests/parity/`. Public entry points: `misato.plots`, `misato.stats` (modules: `normality.analyze`, `association`, `correlation`, `relevance.score`, `intervals`, `probability`), `misato.diagnostics`, `misato.evaluation` (`CVEvaluator`), `misato.interactive`, `misato.geo`, `misato.cache`, and `misato.set_option` / `option_context`. Subpackages load lazily, so `import misato` does not import matplotlib.

## Commands

```sh
pip install -e ".[dev]"           # dev install incl. all extras
pytest                            # all tests (behaviour, parity, architecture)
pytest tests/parity               # parity against the original helpers only
pytest tests/test_stats/test_normality.py::test_name   # single test
ruff check src tests              # lint (numpy docstring convention)
mypy                              # strict type check of src/misato
python -m build                   # sdist + wheel
```

Quality gates (ub-mode), all run from the dev environment:

```sh
# CRAP < 10 for every function (complexity x missing coverage)
pytest --cov=misato --cov-report=json:coverage.json -q
python tools/quality/crap.py coverage.json

# no duplicated blocks
pylint --disable=all --enable=duplicate-code --min-similarity-lines=4 --ignore-imports=y src/misato

# mutation testing: run `cosmic-ray baseline` first, see tools/quality/cosmic-ray.toml
cosmic-ray init tools/quality/cosmic-ray.toml session.sqlite
cosmic-ray baseline tools/quality/cosmic-ray.toml
cosmic-ray exec tools/quality/cosmic-ray.toml session.sqlite
cr-report session.sqlite --show-pending
```

## Releasing

Bump `__version__` in `src/misato/__init__.py`, move the changelog's Unreleased items under the new version, then push a `vX.Y.Z` tag on `main`. `.github/workflows/publish.yml` tests, builds, checks that the tag matches the version, and publishes to TestPyPI and then PyPI through trusted publishing (no tokens). A version can never be re-uploaded to PyPI.

## Commits

Messages follow [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<optional scope>): <imperative summary>`, with `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, `chore` or `style`; mark a breaking change with `!` or a `BREAKING CHANGE:` footer. One type per commit: split mixed work. The body gives Why / What / Proof in a few lines.

## Architecture rules

These rules are why the layout looks the way it does. Keep them when adding code.

1. **Layers with one-way dependencies:** `config` → `_core` → computation (`stats`, `diagnostics`, `evaluation`, `geo.regions/checks/distances`) → rendering (`plots`, `interactive`, `geo.maps`). Lower layers never import higher ones at module level; the one exception is the lazy bridge of rule 2.
2. **Computation never imports matplotlib or plotly.** It returns DataFrames, tuples or small frozen result dataclasses (e.g. `NormalityReport`). Every chart lives in `plots/` (static) or `interactive/` (plotly) and consumes those results. A test is written once in `stats/` and reused by any chart.
   - **Lazy bridge (pandas `.plot` pattern):** a computation class may offer drawing methods (`OLSDiagnostics.report(plot=True)`, `PCADiagnostics.scree`) that import `misato.plots` / `misato.interactive` *inside* the method and delegate to the chart there. Never at module level: importing computation must not load rendering (and `plots.diagnostics` imports `diagnostics.pca`, so a top-level import would be a cycle). `tests/test_architecture.py` enforces both.
3. **Settings have exclusive files:**
   - Hex colours go **only** in `config/palettes.py` (including text, ink and grid colours). Each named palette (`rei`, the default; `misato`, dark; `asuka`, warm) is a frozen `Palette` with every colour role. Code reads colours at draw time through `palettes.current()` (or `THEME.ink` and the other `THEME` surface properties), never at import, so `set_option("palette", ...)` applies to the next chart. A new role is added to every palette at once.
   - Font sizes, spacing and which palette colour plays which role go only in `config/theme.py`, which references `palettes`.
   - Numeric thresholds and caps go only in `config/defaults.py`.
   - User-facing text goes only in `config/locales/{es,en}.toml`, read via `_core/i18n.py`. Spanish is the default and English the fallback.
   - Identifiers and docstrings are English; only rendered text is localised.
4. **Runtime options** use a pandas-style registry in `config/options.py`: `get_option`, `set_option`, `option_context`. Charts style their own artists from `THEME` (no `rcParams`, no `sns.set_theme`), so importing or calling misato never changes global state. Every public static chart is decorated with `@painted` (`plots/_base.py`), which gives the parts left at matplotlib's defaults (white faces, black frame and text) the palette's colours; under `rei` that changes nothing.
5. **Interchangeable algorithms register by name** in `_core/registry.py` (today: the normality tests, where `test="auto"` resolves). Add new interchangeable tests the same way rather than with `if` chains.
6. **Calling contract:**
   - Plots: `func(df, x, hue=None, *, title=None, palette=None, ax=None, figsize=None) -> Axes`
   - Stats: `func(df, target, features=None, *, alpha=None) -> DataFrame | Result`
   - Multi-output charts return an array of Axes or the `Figure`; plotly / folium charts return their figure or map. Nothing calls `show()`, `print()` or `display()`; reports that draw store their Axes / figures on the result.
   - A `None` default means "read from config".
7. **Shared logic goes in `_core/`.** Column validation, variable-kind resolution, frequency tables (`tables.shares`), transforms, subsampling and formatting each live there once. Chart plumbing shared by renderers (palette resolution, axes creation, bar drawing, axis styling) lives in `plots/_base.py`. Before writing a helper in a public module, check `_core/`.
8. **Optional dependencies:**
   - The extras are `interactive` (plotly), `geo` (folium) and `ml` (scikit-learn). IPython is never a dependency: `show_map` uses the notebook's own, and pinning it breaks Colab (which pins `ipython==7.34.0`).
   - Import them lazily through `_core/optional.py` so a missing extra raises an install hint.
   - Only `cache.py` uses joblib, and joblib is a core dependency. missingno is also a core dependency, used only by `plots/missing.py`.

## Parity tests

`tests/parity/` holds goldens captured from the legacy code (`tools/parity/capture.py`) and one `test_<unit>.py` per unit that calls the new API on the same case inputs (`tests/parity/cases.py`) and compares fingerprints: same data and same text, not colours. Intentional differences are listed in `tests/parity/DIFFERENCES.md`; old → new names in `docs/glossary.md`. Comparisons are by value so they hold on Linux and Windows and across supported dependency versions (see the ledger's header); never loosen `RTOL` globally to make a platform pass.

## History

misato 0.1.0 is a port of a set of notebook helpers that were deleted once every function matched their output. Each original function's new name is in `docs/glossary.md`; every intentional difference (and the legacy bugs fixed) is in `tests/parity/DIFFERENCES.md`. The goldens in `tests/parity/golden/` are the only record of the original output: never regenerate them (`tools/parity/capture.py` needs the deleted code and is kept only as a record of how they were made). Edge cases the original documented and misato keeps:
- `log_scale` and `log_transformation` cannot be used together.
- A missing coordinate counts as neither inside nor outside the box.
