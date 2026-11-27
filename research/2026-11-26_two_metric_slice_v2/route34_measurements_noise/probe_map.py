"""Map v1 Experiment 3 high-frequency window probes onto the v2 configurations.

A probe window around carrier kappa holds inputs kappa + 4j, |j| <= 24, so it contains the zero mode only if
kappa <= 96; every v1 probe carrier is >= 216, and v1 probes.window_matrix drops Lam. In a window therefore
O = B (orbit only), A = C (orbit + terminal gradient), and D = (orbit, Rc, Ra). The v1 numbers are reused as recorded.

usage: python -B probe_map.py OUT_JSON
"""
import json
import sys

V1 = "/media/psf/line-e-boundary-state-paper/research/2026-11-25_two_metric_slice_investigation/exp3_inhomogeneous"
MAP = {"O=B": "orbit_only", "A=C": "terminal_metric_initial_orbit", "D": "two_full_metrics"}

out = {"note": __doc__.split("\n\n")[1].replace("\n", " "), "files": {}}
for name in ("probes_d16_rtol12.json", "probes_d48_rtol12.json", "probes_d16_eps003_rtol12.json"):
    d = json.load(open(f"{V1}/{name}"))
    rows = []
    for p in d["probes"]:
        assert p["kappa"] > 96
        rows.append({"kappa": p["kappa"], "class": p["class"],
                     **{cf: {"sigma_min": p["channel_sets"][v1]["sigma_min"],
                             "principal": p["channel_sets"][v1]["principal_three_smallest"][0]}
                        for cf, v1 in MAP.items()}})
    out["files"][name] = {"delay": d["delay"], "eps": d["eps"], "Jw": d["Jw"], "probes": rows,
                          "min_over_probes": {cf: min(r[cf]["sigma_min"] for r in rows) for cf in MAP}}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for name, f in out["files"].items():
    print(name, f["min_over_probes"])
