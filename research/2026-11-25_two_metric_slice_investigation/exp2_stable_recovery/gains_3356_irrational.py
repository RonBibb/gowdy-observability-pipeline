"""High-precision check of observed_campaigns.tex 118-121: d = pi*sqrt(2)/24, k = 3356, a=1.6, k0=4, R(a)=0.32."""
import json
import time

import mpmath as mp

import frame_mp as fm

mp.mp.dps = 30
out = {"paper_json": {"default_tolerance": {"orbit": 1.3911894796593777e-05, "full": 0.6777452494035507},
                      "strict_tolerance": {"orbit": 1.406375223707803e-05, "full": 0.677745275314878}},
       "rows": []}
d = mp.pi * mp.sqrt(2) / 24
for macro, depth in ((450, 10), (900, 12)):
    t0 = time.time()
    res = fm.forward_transfer("1.6", d, 3356, 4, "0.32", macro=macro, depth=depth)
    obs = fm.observation_matrices(res, "1.6", 3356, 4)
    out["rows"].append({"macro": macro, "depth": depth, "orbit_gain": mp.nstr(fm.sv2(obs["orbit"])[1], 15),
                        "full_metric_gain": mp.nstr(fm.sv2(obs["full"])[1], 15),
                        "gbs_change": mp.nstr(res["gbs_last_column_change"], 3), "seconds": round(time.time() - t0, 1)})
    print(out["rows"][-1], flush=True)
json.dump(out, open("gains_3356_irrational.json", "w"), indent=2)
