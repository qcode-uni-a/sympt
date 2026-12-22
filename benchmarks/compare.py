"""Prints the saved results `before` and `after` as a Markdown table: `python compare.py <folder of the results>`."""

import json
import sys
from pathlib import Path


def times(folder: Path, name: str) -> dict[str, float]:
    """The shortest time of each benchmark, in seconds."""
    (file,) = folder.rglob(f"*_{name}.json")
    return {benchmark["name"]: benchmark["stats"]["min"] for benchmark in json.loads(file.read_text())["benchmarks"]}


def table(before: dict[str, float], after: dict[str, float]) -> str:
    """Compares the times; a change of more than 15 % is marked."""
    rows = ["| Benchmark | before | after | |", "|---|---|---|---|"]
    for name, new in after.items():
        old = before.get(name)
        if old is None:
            rows.append(f"| {name} | | {new:.2f} s | new |")
            continue
        ratio = new / old
        note = f"**{ratio:.1f}x slower**" if ratio > 1.15 else f"{1 / ratio:.1f}x faster" if ratio < 0.85 else ""
        rows.append(f"| {name} | {old:.2f} s | {new:.2f} s | {note} |")
    return "\n".join(rows)


if __name__ == "__main__":
    results = Path(sys.argv[1])
    print(table(times(results, "before"), times(results, "after")))
