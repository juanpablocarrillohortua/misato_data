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
