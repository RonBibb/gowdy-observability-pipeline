"""Compare replayed evidence under build/replay with the committed JSON.

Usage: python -B compare_baseline.py <continued_investigation dir> <output json>
"""
import json
import math
import sys
from pathlib import Path

ci = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2])
replay = ci / "build" / "replay"
summary = json.loads((replay / "SUMMARY.json").read_text())
pairs = []
for entry in summary:
    driver = Path(entry["driver"])
    name = entry["evidence"]
    if name.startswith("parent_"):
        reference = (ci / driver).parent / name[len("parent_"):]
    else:
        reference = ci / name
    pairs.append((entry["driver"], replay / name, reference, entry))
pairs.append(("check_long_delay_metric.py", replay / "long_delay_metric_checks.json",
              ci / "long_delay_metric_checks.json", {}))


def leaves(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from leaves(value, f"{path}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from leaves(value, f"{path}[{index}]")
    else:
        yield path, node


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


report = []
for driver, new_path, ref_path, entry in pairs:
    row = {"driver": driver, "replayed": str(new_path.relative_to(ci)),
           "reference": str(ref_path.resolve().relative_to(ci.parents[3])),
           "runner": {k: entry.get(k) for k in ("seconds", "linux_json", "exit_code")}}
    if not new_path.exists() or not ref_path.exists():
        row["status"] = "missing " + ("replay" if not new_path.exists() else "reference")
        report.append(row)
        continue
    new = dict(leaves(json.loads(new_path.read_text())))
    ref = dict(leaves(json.loads(ref_path.read_text())))
    only_new = sorted(set(new) - set(ref))
    only_ref = sorted(set(ref) - set(new))
    numeric_equal = numeric_diff = other_equal = 0
    other_diff = []
    max_abs = max_rel = 0.0
    worst = None
    for key in sorted(set(new) & set(ref)):
        a, b = new[key], ref[key]
        if number(a) and number(b):
            if a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
                numeric_equal += 1
                continue
            numeric_diff += 1
            diff = abs(a - b)
            rel = diff / max(abs(a), abs(b))
            if rel > max_rel:
                max_rel, worst = rel, key
            max_abs = max(max_abs, diff)
        elif a == b:
            other_equal += 1
        else:
            other_diff.append({"path": key, "replayed": a, "reference": b})
    false_flags = [k for k, v in new.items() if v is False]
    row.update({
        "status": "identical" if not (only_new or only_ref or numeric_diff or other_diff) else "differs",
        "numeric_equal": numeric_equal, "numeric_different": numeric_diff,
        "max_abs_difference": max_abs, "max_rel_difference": max_rel, "worst_numeric_path": worst,
        "non_numeric_equal": other_equal, "non_numeric_differences": other_diff[:12],
        "keys_only_in_replay": only_new[:12], "keys_only_in_reference": only_ref[:12],
        "false_flags_in_replay": false_flags[:20],
    })
    report.append(row)
out.write_text(json.dumps(report, indent=2) + "\n")
for row in report:
    print(f"{row['status']:9} num_eq={row.get('numeric_equal','-'):>6} num_diff={row.get('numeric_different','-'):>4} "
          f"max_rel={row.get('max_rel_difference', 0):.1e} str_diff={len(row.get('non_numeric_differences', [])):>2} "
          f"false={len(row.get('false_flags_in_replay', [])):>2}  {row['driver']}")
