"""Behaviour of the disk cache, as a user would use it."""

from pathlib import Path

import pandas as pd

from misato import config
from misato.cache import cached, content_hash


def test_equal_frames_hash_equal_however_they_were_built(tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    frame.to_pickle(tmp_path / "f.pkl")
    reloaded = pd.read_pickle(tmp_path / "f.pkl")
    assert content_hash(frame) == content_hash(reloaded)
    assert content_hash(frame) != content_hash(frame.assign(a=[1.0, 3.0]))


def test_second_call_is_loaded_not_recomputed(tmp_path: Path) -> None:
    calls: list[int] = []

    @cached(cache_dir=tmp_path)
    def slow(x: int) -> int:
        calls.append(x)
        return x * 2

    assert slow(3) == 6 and slow(3) == 6
    assert calls == [3]
    assert slow(4) == 8 and calls == [3, 4]


def test_force_rerun_recomputes_and_overwrites(tmp_path: Path) -> None:
    calls: list[int] = []

    @cached(cache_dir=tmp_path)
    def slow(x: int) -> int:
        calls.append(x)
        return x

    slow(1)
    slow(1, force_rerun=True)
    assert calls == [1, 1]
    assert len(list(tmp_path.glob("slow_*.pkl"))) == 1


def test_editing_a_watched_file_invalidates(tmp_path: Path) -> None:
    watched = tmp_path / "step.py"
    watched.write_text("v1")
    calls: list[int] = []

    @cached(cache_dir=tmp_path / "c", watch=[watched])
    def slow(x: int) -> int:
        calls.append(x)
        return x

    slow(1)
    watched.write_text("v2")
    slow(1)
    assert calls == [1, 1]


def test_cache_dir_defaults_to_the_option(tmp_path: Path) -> None:
    with config.option_context(cache_dir=str(tmp_path / "opt")):

        @cached()
        def value() -> str:
            return "ok"

        assert value() == "ok"
    assert list((tmp_path / "opt").glob("value_*.pkl"))


def test_a_function_without_source_is_keyed_by_its_name(tmp_path: Path) -> None:
    namespace: dict[str, object] = {}
    exec("def generated(x):\n    return x + 1\n", namespace)  # noqa: S102 - no source file
    fast = cached(cache_dir=tmp_path)(namespace["generated"])  # type: ignore[arg-type]
    assert fast(1) == 2 and fast(1) == 2
    assert len(list(tmp_path.glob("generated_*.pkl"))) == 1


def test_the_cached_function_keeps_its_name_and_docs(tmp_path: Path) -> None:
    @cached(cache_dir=tmp_path)
    def documented() -> int:
        """Return one."""
        return 1

    assert documented.__name__ == "documented"
    assert documented.__doc__ == "Return one."


def test_missing_parent_folders_are_created(tmp_path: Path) -> None:
    @cached(cache_dir=tmp_path / "a" / "b" / "c")
    def value() -> int:
        return 3

    assert value() == 3
    assert list((tmp_path / "a" / "b" / "c").glob("value_*.pkl"))
