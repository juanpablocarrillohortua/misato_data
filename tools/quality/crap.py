"""CRAP score per function: cyclomatic complexity weighted by missing coverage.

Usage (from the repo root)::

    pytest --cov=misato --cov-report=json:coverage.json -q
    python tools/quality/crap.py [coverage.json] [--limit 10]

``CRAP = cc² · (1 - coverage)³ + cc`` with ``cc`` from radon and the line
coverage of the function's body from coverage.py. Lists every function at
or above the limit (default 10), worst first, and exits 1 when any is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from radon.complexity import cc_visit
from radon.visitors import Function

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "misato"


def _functions(path: Path) -> list[Function]:
    blocks = cc_visit(path.read_text(encoding="utf-8"))
    out: list[Function] = []
    for block in blocks:
        if isinstance(block, Function):
            out.append(block)
        else:  # a class: its methods
            out.extend(block.methods)
    return out


def _coverage(report: dict, path: Path) -> tuple[set[int], set[int]]:
    for name, data in report["files"].items():
        if Path(name).resolve() == path.resolve() or name.replace("\\", "/").endswith(
            path.relative_to(ROOT).as_posix()
        ):
            return set(data["executed_lines"]), set(data["missing_lines"])
    return set(), set()


def crap_scores(report: dict) -> list[tuple[float, int, float, str]]:
    """``(crap, cc, coverage, location)`` for every function in the package."""
    rows = []
    for path in sorted(SRC.rglob("*.py")):
        executed, missing = _coverage(report, path)
        for fn in _functions(path):
            lines = set(range(fn.lineno, fn.endline + 1))
            run, miss = len(lines & executed), len(lines & missing)
            cov = run / (run + miss) if run + miss else 1.0
            crap = fn.complexity**2 * (1 - cov) ** 3 + fn.complexity
            where = f"{path.relative_to(ROOT).as_posix()}:{fn.lineno} {fn.fullname}"
            rows.append((crap, fn.complexity, cov, where))
    return sorted(rows, reverse=True)


def main() -> int:
    """Print functions at or above the limit; exit 1 when there are any."""
    parser = argparse.ArgumentParser()
    parser.add_argument("coverage", nargs="?", default="coverage.json")
    parser.add_argument("--limit", type=float, default=10.0)
    args = parser.parse_args()
    report = json.loads(Path(args.coverage).read_text(encoding="utf-8"))
    rows = crap_scores(report)
    bad = [r for r in rows if r[0] >= args.limit]
    for crap, cc, cov, where in bad:
        print(f"CRAP {crap:6.1f}  cc {cc:3d}  cov {cov:6.1%}  {where}")
    worst = rows[0] if rows else None
    print(
        f"{len(rows)} functions, {len(bad)} at CRAP >= {args.limit:g}"
        + (f"; worst {worst[0]:.1f} ({worst[3]})" if worst else "")
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
