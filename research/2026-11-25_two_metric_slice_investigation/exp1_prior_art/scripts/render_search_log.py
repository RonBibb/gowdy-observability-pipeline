#!/usr/bin/env python3
"""Render search_raw/search_log.tsv between a header and a footer into SEARCH_LOG.md.
Usage: python3 -I render_search_log.py <head.md> <search_log.tsv> <tail.md> <out.md>"""
import csv
import sys

head, tsv, tail, out = sys.argv[1:5]
rows = list(csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t"))
lines = ["| # | UTC time | Database | Tag | Query | Results |", "|---|---|---|---|---|---|"]
for i, r in enumerate(rows, 1):
    q = r["query"].replace("|", "\\|")
    lines.append(f"| {i} | {r['utc_time']} | {r['db']} | `{r['tag']}` | `{q}` | {r['total_results']} |")
with open(out, "w", encoding="utf-8") as fh:
    fh.write(open(head, encoding="utf-8").read())
    fh.write(f"\n{len(rows)} logged queries.\n\n")
    fh.write("\n".join(lines) + "\n")
    fh.write(open(tail, encoding="utf-8").read())
print(len(rows))
