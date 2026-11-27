import json, sys
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except Exception:
        print(line[:300].rstrip())
        continue
    if "gain" in r and "K" in r and "eps" in r and "sector_E" in r:
        if r["eps"] >= float(sys.argv[2]) if len(sys.argv) > 2 else True:
            print(r["eps"], r["K"], "%.6e" % r["gain"], "g/e2=%s" % (None if r["gain_over_eps2"] is None else round(r["gain_over_eps2"], 4)),
                  "w4rel=%s" % r.get("rel_diff_vs_wave4"))
    elif any(x in r for x in ("pred_2a_e^{1/5}_sin(pi/(K+2))", "T_pi2", "m")):
        print(json.dumps(r)[:420])
