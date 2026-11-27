#!/usr/bin/env python3
"""Read-only file-integrity and source-syntax verification; no scientific execution."""
from pathlib import Path
import ast
import hashlib
import json
root = Path(__file__).resolve().parents[1]
entries = json.loads((root / "EXPORT_MANIFEST.json").read_text())["files"]
errors = []
parsed = 0
for entry in entries:
    p = root / entry["path"]
    if not p.is_file():
        errors.append("missing: " + entry["path"])
        continue
    data = p.read_bytes()
    if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        errors.append("identity mismatch: " + entry["path"])
    if p.suffix == ".py":
        try:
            ast.parse(data, filename=entry["path"])
            parsed += 1
        except SyntaxError as exc:
            errors.append("syntax: " + entry["path"] + ": " + str(exc))
if errors:
    raise SystemExit("\n".join(errors))
print(f"Verified {len(entries)} file identities; parsed {parsed} Python files. No scientific tests executed.")
