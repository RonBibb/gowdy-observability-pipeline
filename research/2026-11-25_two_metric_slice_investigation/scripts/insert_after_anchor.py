"""Apply one end-of-file hunk of a unified diff by inserting its added lines after its last context line."""
import sys
from pathlib import Path

patch, target, suffix = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
lines = patch.read_text().splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("+++ ") and l.endswith(suffix) or (l.startswith("+++ ") and suffix in l))
hunk = []
for l in lines[start + 1:]:
    if l.startswith("--- ") or l.startswith("diff "):
        break
    hunk.append(l)
context = [l[1:] for l in hunk if l.startswith(" ")]
added = [l[1:] for l in hunk if l.startswith("+")]
anchor = context[-1]
text = target.read_text().splitlines()
hits = [i for i, l in enumerate(text) if l == anchor]
if len(hits) != 1:
    sys.exit(f"anchor found {len(hits)} times: {anchor!r}")
i = hits[0]
target.write_text("\n".join(text[: i + 1] + added + text[i + 1:]) + "\n")
print(f"inserted {len(added)} lines after line {i + 1}: {anchor!r}")
