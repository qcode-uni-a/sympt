"""
Compares the saved results `before` and `after` as Markdown: `python compare.py <folder of the results>`.

Only needs Python, and trusts nothing in the results but numbers and plain names: the comment on a pull request is made
from what its own code measured.
"""

import json
import re
import sys
from pathlib import Path

# A change by less than this factor is noise: the machines of the CI are uneven.
FACTOR = 1.25


def times(folder: Path, name: str) -> dict[str, float]:
    """The shortest time of each benchmark, in seconds; empty if there are no results."""
    results = {}
    for file in folder.rglob(f"*_{name}.json"):
        for benchmark in json.loads(file.read_text())["benchmarks"]:
            if re.fullmatch(r"[\w\[\].-]{1,100}", benchmark["name"]):
                results[benchmark["name"].removeprefix("test_")] = float(benchmark["stats"]["min"])
    return results


def table(rows: list[tuple[str, float | None, float]]) -> str:
    """The benchmarks with their times before and after."""
    lines = ["| | Benchmark | before | after | |", "|---|---|---|---|---|"]
    for name, old, new in rows:
        if old is None:
            lines.append(f"| 🆕 | `{name}` | | {new:.2f} s | |")
            continue
        faster = old > new
        ratio = old / new if faster else new / old
        icon = "" if ratio < FACTOR else "🚀" if faster else "🐌"
        change = "" if ratio < FACTOR else f"{ratio:.1f}x {'faster' if faster else 'slower'}"
        lines.append(f"| {icon} | `{name}` | {old:.2f} s | {new:.2f} s | {change} |")
    return "\n".join(lines)


def report(before: dict[str, float], after: dict[str, float]) -> str:
    """A headline, what changed, and all results to fold out."""
    rows = [(name, before.get(name), new) for name, new in after.items()]
    slower = [row for row in rows if row[1] is not None and row[2] > FACTOR * row[1]]
    faster = [row for row in rows if row[1] is not None and row[1] > FACTOR * row[2]]
    added = [row for row in rows if row[1] is None]
    if slower and faster:
        title = "🎢 Some benchmarks got faster, some slower"
    elif slower:
        title = "🐌 Some benchmarks got slower"
    elif faster:
        title = "🚀 Some benchmarks got faster"
    else:
        title = "😴 No significant change in the benchmarks"
    parts = ["<!-- benchmarks -->", f"## {title}", ""]
    if slower or faster or added:
        parts += [table(slower + faster + added), ""]
    parts += ["<details><summary>All benchmarks</summary>", "", table(rows), "", "</details>", ""]
    parts.append(f"Changes by less than a factor of {FACTOR} are not marked.")
    return "\n".join(parts)


if __name__ == "__main__":
    results = Path(sys.argv[1])
    print(report(times(results, "before"), times(results, "after")))
