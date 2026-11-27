"""Summarize residual-, error-, bound- and gain-like values in each replayed record."""
import json
import re
import sys
from pathlib import Path

replay = Path(sys.argv[1])
pattern = re.compile(r"resid|error|defect|discrep|bound|margin|gain|sigma|singular|min|lower|upper|tol|ratio|cert|ok|pass|holds", re.I)


def leaves(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from leaves(value, f"{path}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from leaves(value, f"{path}[{index}]")
    else:
        yield path, node


summary = {}
for file in sorted(replay.glob("*.json")):
    if file.name == "SUMMARY.json":
        continue
    data = json.loads(file.read_text())
    groups = {}
    for path, value in leaves(data):
        name = re.sub(r"\[\d+\]", "[]", path)
        last = name.rsplit("/", 1)[-1]
        if not pattern.search(last):
            continue
        groups.setdefault(name, []).append(value)
    rows = []
    for name, values in groups.items():
        nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        bools = [v for v in values if isinstance(v, bool)]
        if bools:
            rows.append((name, f"bool all_true={all(bools)} n={len(bools)}"))
        elif nums:
            mags = [abs(v) for v in nums]
            rows.append((name, f"n={len(nums)} min|v|={min(mags):.3e} max|v|={max(mags):.3e}"))
    summary[file.name] = rows
    print(f"== {file.name} ({len(rows)} matching fields)")
    for name, text in rows[:14]:
        print(f"   {name[:90]:90} {text}")
    if len(rows) > 14:
        print(f"   ... {len(rows) - 14} more")
(Path(sys.argv[2])).write_text(json.dumps(summary, indent=1) + "\n")
