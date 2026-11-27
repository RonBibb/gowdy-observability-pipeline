#!/usr/bin/env python3
"""Run one literature query, save the raw response, append a row to search_log.tsv.

Usage: python3 -I search.py <outdir> <db> <tag> <query>
db: arxiv | openalex | openalex_cites | openalex_work | crossref | crossref_doi | s2
Only topic keywords are sent. No contact details are sent in headers or URLs.
"""
import datetime
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = "prior-art-audit/1.0 (topic keyword search)"


def fetch(url, tries=4):
    last = None
    for i in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"fetch failed: {url}: {last}")


def main():
    outdir, db, tag, query = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    os.makedirs(outdir, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    if db == "arxiv":
        url = ("https://export.arxiv.org/api/query?" +
               urllib.parse.urlencode({"search_query": query, "start": 0,
                                       "max_results": 50,
                                       "sortBy": "relevance"}))
        raw = fetch(url)
        fn = os.path.join(outdir, f"{tag}.arxiv.xml")
        ns = {"a": "http://www.w3.org/2005/Atom",
              "o": "http://a9.com/-/spec/opensearch/1.1/"}
        root = ET.fromstring(raw)
        total = root.find("o:totalResults", ns).text
        for e in root.findall("a:entry", ns):
            aid = e.find("a:id", ns).text.rsplit("/abs/", 1)[-1]
            title = " ".join(e.find("a:title", ns).text.split())
            auth = ", ".join(a.find("a:name", ns).text for a in e.findall("a:author", ns))
            yr = e.find("a:published", ns).text[:4]
            rows.append(f"{aid} | {yr} | {auth[:80]} | {title[:150]}")
    elif db in ("openalex", "openalex_cites", "openalex_work", "openalex_filter"):
        if db == "openalex_filter":
            url = ("https://api.openalex.org/works?" +
                   urllib.parse.urlencode({"filter": query, "per-page": 100}))
        elif db == "openalex":
            url = ("https://api.openalex.org/works?" +
                   urllib.parse.urlencode({"search": query, "per-page": 50}))
        elif db == "openalex_cites":
            url = ("https://api.openalex.org/works?" +
                   urllib.parse.urlencode({"filter": f"cites:{query}", "per-page": 200,
                                           "sort": "publication_date:desc"}))
        else:
            url = "https://api.openalex.org/works/" + urllib.parse.quote(query, safe=":/")
        raw = fetch(url)
        fn = os.path.join(outdir, f"{tag}.openalex.json")
        js = json.loads(raw)
        if db == "openalex_work":
            total = "1"
            items = [js]
        else:
            total = str(js.get("meta", {}).get("count"))
            items = js.get("results", [])
        for w in items:
            auth = ", ".join((a.get("author") or {}).get("display_name") or "" for a in w.get("authorships", [])[:4])
            rows.append(f"{w.get('id','').rsplit('/',1)[-1]} | {w.get('publication_year')} | "
                        f"{(w.get('doi') or '')} | cited_by={w.get('cited_by_count')} | {auth[:60]} | "
                        f"{(w.get('display_name') or '')[:150]}")
    elif db in ("crossref", "crossref_doi"):
        if db == "crossref":
            url = ("https://api.crossref.org/works?" +
                   urllib.parse.urlencode({"query.bibliographic": query, "rows": 25}))
        else:
            url = "https://api.crossref.org/works/" + urllib.parse.quote(query, safe="/")
        raw = fetch(url)
        fn = os.path.join(outdir, f"{tag}.crossref.json")
        js = json.loads(raw)
        msg = js.get("message", {})
        if db == "crossref_doi":
            total = "1"
            items = [msg]
        else:
            total = str(msg.get("total-results"))
            items = msg.get("items", [])
        for w in items:
            auth = ", ".join(f"{a.get('given','')} {a.get('family','')}".strip() for a in w.get("author", [])[:4])
            yr = (w.get("issued", {}).get("date-parts") or [[None]])[0][0]
            ct = (w.get("container-title") or [""])
            rows.append(f"{w.get('DOI')} | {yr} | {auth[:60]} | {(w.get('title') or [''])[0][:140]} | "
                        f"{ct[0] if ct else ''} {w.get('volume','')} {w.get('page','')}")
    elif db == "s2":
        url = ("https://api.semanticscholar.org/graph/v1/paper/search?" +
               urllib.parse.urlencode({"query": query, "limit": 50,
                                       "fields": "title,year,externalIds,citationCount,authors"}))
        raw = fetch(url, tries=6)
        fn = os.path.join(outdir, f"{tag}.s2.json")
        js = json.loads(raw)
        total = str(js.get("total"))
        for w in js.get("data", []):
            ex = w.get("externalIds") or {}
            rows.append(f"{ex.get('ArXiv') or ex.get('DOI')} | {w.get('year')} | cited={w.get('citationCount')} | "
                        f"{', '.join(a['name'] for a in (w.get('authors') or [])[:3])[:60]} | {w.get('title','')[:150]}")
    else:
        raise SystemExit("unknown db")
    with open(fn, "wb") as fh:
        fh.write(raw)
    log = os.path.join(outdir, "search_log.tsv")
    new = not os.path.exists(log)
    with open(log, "a", encoding="utf-8") as fh:
        if new:
            fh.write("utc_time\tdb\ttag\tquery\ttotal_results\tsaved_file\n")
        fh.write(f"{now}\t{db}\t{tag}\t{query}\t{total}\t{os.path.basename(fn)}\n")
    print(f"## {now} {db} {tag} total={total} query={query}")
    for r in rows[:int(os.environ.get('SHOW', '25'))]:
        print("  " + r)


if __name__ == "__main__":
    main()
