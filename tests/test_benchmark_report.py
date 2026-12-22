"""The comparison of benchmarks that is posted on pull requests."""

import importlib.util
import json
from pathlib import Path

import pytest

FILE = Path(__file__).parent.parent / "benchmarks" / "compare.py"
spec = importlib.util.spec_from_file_location("compare", FILE)
assert spec is not None and spec.loader is not None
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


@pytest.mark.parametrize(
    ("before", "after", "title"),
    [
        ({"a": 1.0}, {"a": 1.1}, "No significant change"),
        ({"a": 1.0}, {"a": 3.0}, "got slower"),
        ({"a": 3.0}, {"a": 1.0}, "got faster"),
        ({"a": 3.0, "b": 1.0}, {"a": 1.0, "b": 2.0}, "some slower"),
        ({}, {"a": 1.0}, "No significant change"),
    ],
)
def test_headline(before: dict[str, float], after: dict[str, float], title: str) -> None:
    assert title in compare.report(before, after)


def test_rows() -> None:
    assert "| 🐌 | `a` | 1.00 s | 3.00 s | 3.0x slower |" in compare.table([("a", 1.0, 3.0)])
    assert "| 🚀 | `a` | 3.00 s | 1.00 s | 3.0x faster |" in compare.table([("a", 3.0, 1.0)])
    assert "|  | `a` | 1.00 s | 1.10 s |  |" in compare.table([("a", 1.0, 1.1)])
    assert "| 🆕 | `a` | | 1.00 s | |" in compare.table([("a", None, 1.0)])


def test_only_plain_names_and_numbers_are_read(tmp_path: Path) -> None:
    # the results of a pull request come from its own code
    names = ["test_fine[4-4-True]", "[click](https://example.org)", "@someone", "a|b"]
    results = {"benchmarks": [{"name": name, "stats": {"min": 1}} for name in names]}
    (tmp_path / "0001_before.json").write_text(json.dumps(results))
    assert compare.times(tmp_path, "before") == {"fine[4-4-True]": 1.0}
    assert compare.times(tmp_path, "after") == {}
    results["benchmarks"][0]["stats"]["min"] = "<b>1</b>"  # ty: ignore[invalid-assignment]
    (tmp_path / "0002_before.json").write_text(json.dumps(results))
    with pytest.raises(ValueError):
        compare.times(tmp_path, "before")
