"""Check every bibliographic identifier used in the route-5 literature table.

Queries the arXiv export API and the Crossref REST API, prints one JSON
document to stdout, and saves nothing else. Each expected field is compared
after HTML-entity unescaping (Crossref escapes '&' in some container
titles), case folding and whitespace/punctuation normalization.
"""
import html
import json
import re
import sys
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET

USER_AGENT = "route5-novelty-identifier-check/1.0"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

ARXIV_EXPECTED = {
    "0910.5782": {"version": "v2", "title": "Two-point boundary value problems and exact controllability for several kinds of linear and nonlinear wave equations", "authors": ["De-Xing Kong", "Qing-You Sun"]},
    "2507.13257": {"version": "v1", "title": "The Snapshot Problem for the Euler-Poisson-Darboux Equation", "authors": ["Fulton Gonzalez", "Jue Wang", "Jens Christensen", "Tomoyuki Kakehi"]},
    "1810.00512": {"version": "v3", "title": "On the Observability Inequality of Coupled Wave Equations: the Case without Boundary", "authors": ["Yan Cui", "Camille Laurent", "Zhiqiang Wang"]},
    "1006.2525": {"version": "v2", "title": "Second-order hyperbolic Fuchsian systems. Gowdy spacetimes and the Fuchsian numerical algorithm", "authors": ["Florian Beyer", "Philippe G. LeFloch"]},
    "gr-qc/0303051": {"version": "v1", "title": "Asymptotic expansions close to the singularity in Gowdy spacetimes", "authors": ["Hans Ringstrom"]},
    "2408.12427": {"version": "v1", "title": "BKL bounces outside homogeneity: Gowdy symmetric spacetimes", "authors": ["Warren Li"]},
    "1305.6461": {"version": "v1", "title": "Observation of vibrating systems at different time instants", "authors": ["Ambroise Vest"]},
    "2308.12208": {"version": "v1", "title": "The Snapshot Problem for the Wave equation", "authors": ["Fulton Gonzalez", "Tomoyuki Kakehi", "Jens Christensen", "Jue Wang"]},
    "gr-qc/0307050": {"version": "v1", "title": "Embedding spherical spacelike slices in a Schwarzschild solution", "authors": ["Niall Ó Murchadha", "Krzysztof Roszkowski"]},
    "gr-qc/9304004": {"version": "v1", "title": "Proof of the Thin Sandwich Conjecture", "authors": ["Robert Bartnik", "Gyula Fodor"]},
    "2512.09873": {"version": "v2", "title": "Symmetry conditions for spacetime observability of wave equations on the torus", "authors": ["Jingrui Niu", "Ming Wang", "Shengquan Xiang"]},
    "2401.08437": {"version": "v1", "title": "Scattering towards the singularity for the wave equation and the linearized Einstein-scalar field system in Kasner spacetimes", "authors": ["Warren Li"]},
    "gr-qc/0004044": {"version": "v1", "title": "Fuchsian analysis of singularities in Gowdy spacetimes beyond analyticity", "authors": ["Alan D. Rendall"]},
}

CROSSREF_EXPECTED = {
    "10.1051/cocv/2020004": {"title": "On the observability inequality of coupled wave equations: the case without boundary", "container": "ESAIM: Control, Optimisation and Calculus of Variations", "volume": "26", "page": "14", "year": 2020},
    "10.1088/1742-6596/290/1/012008": {"title": "Two-point boundary value problems and exact controllability for several kinds of linear and nonlinear wave equations", "container": "Journal of Physics: Conference Series", "volume": "290", "page": "012008", "year": 2011},
    "10.1088/0264-9381/27/24/245012": {"title": "Second-order hyperbolic Fuchsian systems and applications", "container": "Classical and Quantum Gravity", "volume": "27", "page": "245012", "year": 2010},
    "10.1088/0264-9381/21/3/019": {"title": "Asymptotic expansions close to the singularity in Gowdy spacetimes", "container": "Classical and Quantum Gravity", "volume": "21", "page": "S305-S322", "year": 2004},
    "10.14232/ejqtde.2014.1.14": {"title": "Observation of vibrating systems at different time instants", "container": "Electronic Journal of Qualitative Theory of Differential Equations", "volume": None, "page": "1-15", "year": 2014},
    "10.14232/ejqtde.2012.1.7": {"title": "Observation problems posed for the Klein-Gordon equation", "container": "Electronic Journal of Qualitative Theory of Differential Equations", "volume": None, "page": "1-13", "year": 2012},
    "10.14232/ejqtde.2013.1.77": {"title": "Observability of string vibrations", "container": "Electronic Journal of Qualitative Theory of Differential Equations", "volume": None, "page": "1-16", "year": 2013},
    "10.1090/S0002-9904-1939-07103-6": {"title": "The Dirichlet problem for the vibrating string equation", "container": "Bulletin of the American Mathematical Society", "volume": "45", "page": "851-858", "year": 1939},
    "10.1016/j.aim.2024.109629": {"title": "The snapshot problem for the wave equation", "container": "Advances in Mathematics", "volume": "444", "page": "109629", "year": 2024},
    "10.1088/0264-9381/23/2/017": {"title": "Embedding spherical spacelike slices in a Schwarzschild solution", "container": "Classical and Quantum Gravity", "volume": "23", "page": "539-547", "year": None},
    "10.1103/PhysRevD.48.3596": {"title": "On the restricted validity of the thin sandwich conjecture", "container": "Physical Review D", "volume": "48", "page": "3596-3599", "year": 1993},
    "10.2140/apde.2026.19.1459": {"title": "Scattering towards the singularity for the wave equation and the linearized Einstein-scalar field system in Kasner spacetimes", "container": "Analysis & PDE", "volume": "19", "page": "1459-1546", "year": 2026},
    "10.1088/0264-9381/17/16/313": {"title": "Fuchsian analysis of singularities in Gowdy spacetimes beyond analyticity", "container": "Classical and Quantum Gravity", "volume": "17", "page": "3305-3316", "year": 2000},
}


def norm(text):
    if text is None:
        return None
    text = unicodedata.normalize("NFKD", html.unescape(str(text)))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text.rstrip(".")


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def check_arxiv():
    ids = ",".join(ARXIV_EXPECTED)
    url = "https://export.arxiv.org/api/query?id_list=" + ids + "&max_results=50"
    root = ET.fromstring(fetch(url))
    results = {}
    for entry in root.findall(ATOM + "entry"):
        abs_id = entry.findtext(ATOM + "id").strip()
        match = re.search(r"abs/(.+?)(v\d+)$", abs_id)
        key, version = match.group(1), match.group(2)
        observed = {
            "id_url": abs_id,
            "latest_version": version,
            "published": entry.findtext(ATOM + "published"),
            "updated": entry.findtext(ATOM + "updated"),
            "title": re.sub(r"\s+", " ", entry.findtext(ATOM + "title")).strip(),
            "authors": [a.findtext(ATOM + "name").strip() for a in entry.findall(ATOM + "author")],
            "journal_ref": entry.findtext(ARXIV_NS + "journal_ref"),
            "doi": entry.findtext(ARXIV_NS + "doi"),
            "comment": entry.findtext(ARXIV_NS + "comment"),
        }
        expected = ARXIV_EXPECTED.get(key, {})
        observed["checks"] = {
            "version": observed["latest_version"] == expected.get("version"),
            "title": norm(observed["title"]) == norm(expected.get("title")),
            "authors_in_order": [norm(a) for a in observed["authors"]] == [norm(a) for a in expected.get("authors", [])],
        }
        results[key] = observed
    missing = sorted(set(ARXIV_EXPECTED) - set(results))
    return results, missing


def check_crossref():
    results = {}
    for doi, expected in CROSSREF_EXPECTED.items():
        time.sleep(1.0)
        message = json.loads(fetch("https://api.crossref.org/works/" + doi))["message"]
        issued = message.get("issued", {}).get("date-parts", [[None]])[0][0]
        observed = {
            "doi": message.get("DOI"),
            "title": (message.get("title") or [None])[0],
            "container": (message.get("container-title") or [None])[0],
            "volume": message.get("volume"),
            "issue": message.get("issue"),
            "page": message.get("page") or message.get("article-number"),
            "issued_year": issued,
            "authors": [" ".join(filter(None, [a.get("given"), a.get("family")])) for a in message.get("author", [])],
        }
        observed["checks"] = {
            "doi": norm(observed["doi"]) == norm(doi),
            "title": norm(observed["title"]) == norm(expected["title"]),
            "container": norm(observed["container"]) == norm(expected["container"]),
            "volume": expected["volume"] is None or norm(observed["volume"]) == norm(expected["volume"]),
            "page": norm(observed["page"]) == norm(expected["page"]),
            "year": expected["year"] is None or observed["issued_year"] == expected["year"],
        }
        results[doi] = observed
    return results


def main():
    arxiv, missing = check_arxiv()
    crossref = check_crossref()
    failures = [k for k, v in arxiv.items() if not all(v["checks"].values())]
    failures += [k for k, v in crossref.items() if not all(v["checks"].values())]
    report = {
        "arxiv": arxiv,
        "arxiv_missing": missing,
        "crossref": crossref,
        "all_checks_pass": not failures and not missing,
        "failures": failures,
    }
    json.dump(report, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0 if report["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
