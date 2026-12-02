# Contributing to misato

Thanks for helping. This page covers how to set up, how to shape a change
and what it has to pass before it is merged.

## Set up

```sh
git clone https://github.com/juanpablocarrillohortua/misato_data.git
cd misato_data
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

`[dev]` installs every extra plus the test and quality tools.

## Workflow

1. Open an issue first for anything larger than a small fix, so the
   approach can be agreed before you write it.
2. Branch off `main`.
3. Write the failing test first, see it fail for the reason you expect, then
   make the smallest change that passes. Tests call the code the way a user
   does and check what that user would see.
4. Keep commits small and ordered. Each one says why, what changed and how
   you checked it.

### Commit messages

[Conventional Commits](https://www.conventionalcommits.org/):
`<type>(<optional scope>): <imperative summary>`, with one type per commit.

| Type | For |
|---|---|
| `feat` | A new capability |
| `fix` | A bug fix |
| `docs` | Documentation only |
| `test` | Tests only |
| `refactor` | Structure changes that keep behaviour |
| `perf` | Speed |
| `build`, `ci`, `chore` | Packaging, workflows, housekeeping |
| `style` | Formatting |

Mark a breaking change with `!` (`feat(plots)!: ...`) or a
`BREAKING CHANGE:` footer. Split mixed work into separate commits, for
example a feature and an unrelated test.

```text
fix(plots): rotate only the category labels of a boxplot

Why: a horizontal boxplot turned its value-axis numbers by 45 degrees.
What: rot applies to the category axis; level by default when horizontal.
Proof: new tests for both orientations; full suite green.
```

## Before opening a pull request

Every check below must pass:

```sh
pytest                       # behaviour, parity and architecture tests
ruff check src tests examples
ruff format --check src tests
mypy                         # strict, on src/misato
```

The quality gates:

```sh
# CRAP < 10 for every function (complexity x missing coverage)
pytest --cov=misato --cov-report=json:coverage.json -q
python tools/quality/crap.py coverage.json

# no duplicated blocks
pylint --disable=all --enable=duplicate-code --min-similarity-lines=4 --ignore-imports=y src/misato
```

**Mutation testing** applies to changed computation code; see
`tools/quality/cosmic-ray.toml` and `tools/quality/MUTATION.md`.

- Always run `cosmic-ray baseline` first. If the test command can't start,
  every mutant looks killed (or "incompetent") and the run proves nothing.
- Kill the survivors with tests. List the equivalent ones in `MUTATION.md`.

## Architecture rules

The full rules are in [`CLAUDE.md`](CLAUDE.md). In short:

- **Layers** depend one way: `config` → `_core` → computation (`stats`,
  `diagnostics`, `evaluation`) → rendering (`plots`, `interactive`,
  `geo.maps`). Computation never imports matplotlib or plotly.
- **Settings live in exclusive files.**
  - Hex colours: `config/palettes.py`.
  - Sizes: `config/theme.py`.
  - Thresholds: `config/defaults.py`.
  - Figure text: `config/locales/{es,en}.toml`, with the same keys in
    both.
- **Charts never change global state.** No `rcParams`, no
  `sns.set_theme`, no `show()`. Every public static chart is decorated
  with `@painted`.
- **Shared logic goes in `_core/`.** Shared chart plumbing goes in
  `plots/_base.py`.
- **Optional dependencies** (`plotly`, `folium`, `scikit-learn`) are
  imported lazily through `_core/optional.py`. IPython is never a
  dependency.

### Adding a palette

Add a `Palette(...)` to `config/palettes.py` and register it in `PALETTES`.
The dataclass makes every role required. `tests/test_config/test_palettes.py`
checks the text contrast and the series shapes. The chart tests in
`tests/test_plots`, `tests/test_interactive` and `tests/test_diagnostics`
then run under the new palette automatically.

### Adding figure text

Add the key to both `config/locales/es.toml` and `en.toml` and read it with
`misato._core.i18n.t`. A test fails if the two files disagree.

## Parity with the original helpers

`tests/parity/` compares misato with the output captured from the original
notebook helpers.

- **Never regenerate the goldens** in `tests/parity/golden/`: the code that
  produced them is gone.
- If a change makes misato differ on purpose, record the difference in
  `tests/parity/DIFFERENCES.md`. Adjust only that case's comparison; never
  loosen the tolerances globally.

## Releasing

Maintainers only: see the Releasing section of [`CLAUDE.md`](CLAUDE.md).
A version can never be re-uploaded to PyPI.
