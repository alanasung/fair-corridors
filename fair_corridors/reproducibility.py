"""Check that two experiment runs produced numerically identical results.

Usage: python -m fair_corridors.reproducibility RESULTS_A.json RESULTS_B.json

Every value must match exactly, except the fields listed in VOLATILE_META, which
record wall-clock time, CPU time, machine load and the worker count rather than results.
"""

import argparse
import json
import sys
from pathlib import Path

VOLATILE_META = frozenset(
    {"runtime_seconds", "training_cpu_seconds", "total_cpu_seconds", "load_average", "workers"}
)


def differences(first, second, path: str = "") -> list[str]:
    """Paths at which two JSON-like values differ, ignoring volatile metadata."""
    if isinstance(first, dict) and isinstance(second, dict):
        found = []
        for key in sorted(set(first) | set(second)):
            child = f"{path}.{key}" if path else key
            if path == "meta" and key in VOLATILE_META:
                continue
            if key not in first or key not in second:
                found.append(f"{child}: present in only one run")
            else:
                found += differences(first[key], second[key], child)
        return found
    if isinstance(first, list) and isinstance(second, list):
        if len(first) != len(second):
            return [f"{path}: lengths {len(first)} and {len(second)}"]
        found = []
        for index, (a, b) in enumerate(zip(first, second)):
            found += differences(a, b, f"{path}[{index}]")
        return found
    if first != second or type(first) is not type(second):
        return [f"{path}: {first!r} != {second!r}"]
    return []


def count_values(value) -> int:
    if isinstance(value, dict):
        return sum(count_values(v) for v in value.values())
    if isinstance(value, list):
        return sum(count_values(v) for v in value)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()

    first = json.loads(args.first.read_text())
    second = json.loads(args.second.read_text())
    compared = count_values(first["methods"])
    # Guard against a vacuous pass on an empty or truncated results file.
    if compared == 0:
        sys.exit("no method results to compare")
    found = differences(first, second)
    for line in found[:20]:
        print(line)
    if found:
        sys.exit(f"{len(found)} values differ")
    print(f"identical: {compared} method values and all other fields match")


if __name__ == "__main__":
    main()
