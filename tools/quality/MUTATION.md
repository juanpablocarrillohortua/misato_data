# Mutation testing report

Last run: 0.1.0, cosmic-ray 8.9, six sessions over the core computation
modules (`_core/*`, `config/options.py`, `cache.py`, `geo/checks.py`,
`geo/distances.py`), each with the tests that exercise it.

| Run | Mutants | Survivors | Notes |
|---|---|---|---|
| 1 (invalid) | 753 | 0 | The test command used the system `python`, which cannot import the dependencies: every mutant "died" at import. Caught by applying three mutants by hand. Always run `cosmic-ray baseline` first. |
| 2 | 753 | 140 (of which 99 equivalent) | New tests written to kill the real survivors (`tests/test_core/*`, edge and empty cases in `tests/test_geo`, `tests/test_cache.py`). |
| 3 | 753 | 99 | Same sessions with the new tests: all 99 are equivalent (below). |

## Equivalent mutants (cannot be killed: behaviour is identical)

- **Annotations** (`str | Path | None`, `int | None`, ...): with
  `from __future__ import annotations` they are never evaluated.
- **Boolean masks**: `&`→`*`, `|`→`+`, `~`→`-` on boolean Series give the
  same values and dtype in pandas (checked).
- **Unreachable comparisons**: `iqr <= 0`→`== 0`, `spread <= 0`→`< 0`,
  `size == 0`→`<= 0` (never negative); `low == 0`→`>= 0` where `low <= 0`
  is guaranteed; string `==`→`is`/`<=`/`>=` over the only reachable
  literals (`"shift"`/`"signed"`/`"drop"`, `"rows"`/`"columns"`/`"all"`).
- **No behaviour**: removing `@cache` on the locale loader (speed only),
  `frozen=False` on the private `_Option` dataclass, `or`→`and` in
  `infer_kind` (the other branch reaches the same kind).

## OLS report and PCADiagnostics (`diagnostics/regression.py`, `diagnostics/pca.py`)

Session on a working-tree copy, scoped to the two modules: 370 mutants,
111 survivors on that copy. Tests written afterwards kill every killable one
(each kill confirmed by applying the mutant by hand): the strict
significance bound, `p == alpha`, the alpha percentage, both constructor
checks (`or`→`and`), the names-length check (`shape[1]`, `!=`), keyword-only
options, the scree default (now `SCREE_THRESHOLD`), `kaiser_count`'s `> 1`,
`PCAReport` frozen, and the Q-Q `fit=True` (both entry points). Equivalent:

- **Annotations** (91): `float | None`, `InfluenceCheck | None`, ... are
  never evaluated.
- **Ties on continuous limits** (6): `>`→`>=` against the studentized,
  leverage and Cook limits; a measure never equals its limit exactly.
- **`review`'s `|`→`^` on the studentized term**: `^` binds tighter, so it
  only differs for a row that is high-leverage, has |r| > 2 and is not
  influential. Cook = r²/p · h/(1-h) > (4/p)·(2p/n) = 8/n > 4/n rules it out.
- **`!=`→`is not`** on the names count: small ints are cached in CPython.

## Boxplot outliers and `hist(kde=)` (`plots/comparison.py`, `plots/distribution.py`)

Session on a working-tree copy, scoped to the two modules: 634 mutants.
The first run was void: the test command used a Git Bash path (`/d/...`)
that Windows cannot launch, so every mutant was "incompetent" and none
survived. Rerun with a Windows interpreter path, and outcomes counted by
type. Also, cosmic-ray marks a mutant "incompetent" when it cannot decode
pytest's output (a Spanish console is not UTF-8). Those mutants were
killed, so they are counted as kills.

Survivors were then re-applied by hand against the unit tests **and** the
parity tests, which the cosmic-ray command had left out. New tests kill
every killable one:

- outlier placement on a later box, in both orientations;
- jitter on both sides of the box;
- a single draw of each outlier;
- curve shape per level;
- the area rule near zero (`edges[1] % edges[0]` equals the width for
  positive data);
- a two-value level;
- the KDE sample cap;
- default figure sizes;
- tick rotation;
- an empty bin under `norm="x"`;
- per-panel y scales;
- keyword-only options;
- the report's default colour.

48 remain, all equivalent or cosmetic:

- **Annotations** (165): never evaluated.
- **Equivalent**:
  - `strict=True`→`False` on zips of equal length;
  - `[0]`→`[-1]` on one-element lists;
  - `orient >= "v"` and `is "v"` on a validated `"v"`/`"h"`;
  - the jitter's sign and default seed (uniform and symmetric);
  - `fliersize` 0→-1 (both draw nothing);
  - `colors(1)` vs `colors(2)` first colour.
- **KDE sample cap**: `>`→`>=` (a full permutation fits the same KDE),
  `==`, `is`, the seed and `replace=True` change only which rows feed a
  curve above `KDE_MAX_N` rows. It is a speed cap, so no honest test sees it.
- **Cosmetic**: `zorder`, `despine`, grid on/off, `set_axisbelow`, halo
  width arithmetic, `tight_layout`, suptitle `x`, facet line width and tick
  labels, `hist`'s default `rot` of 0 vs ±1°.
