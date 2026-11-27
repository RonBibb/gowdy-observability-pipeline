import json, sys
d = json.load(open(sys.argv[1]))
for name in sys.argv[2:]:
    r = d[name]
    print(name, "k=0 gains (unconstrained, constrained):",
          [(a, round(r["arms"][a]["gain_k0_unconstrained"], 6), round(r["arms"][a]["gain_k0_constrained"], 6)) for a in ("O", "M1", "M2")])
    br = {a: r["arms"][a]["by_bandwidth"] for a in ("O", "M1", "M2")}
    print("     K  minO(argmin)       minM1(argmin)      minM2       A_O        A_M1       A_M2      O/M1    O/M2   A_M1(energy wts)")
    for K in br["O"]:
        o, m1, m2 = br["O"][K], br["M1"][K], br["M2"][K]
        print("%6s  %.3e(%5d)  %.3e(%5d)  %.3e  %.3e  %.3e  %.3e  %7.2f %7.2f  %.3e" % (
            K, o["min_gain_k_ge_1"], o["argmin_gain_k_ge_1"], m1["min_gain_k_ge_1"], m1["argmin_gain_k_ge_1"],
            m2["min_gain_k_ge_1"], o["A_blue"], m1["A_blue"], m2["A_blue"], o["A_blue"] / m1["A_blue"],
            o["A_blue"] / m2["A_blue"], m1["A_energy_weights"]))
    for a in ("O", "M1", "M2"):
        print("  weakest", a, [(w["k"], float("%.3g" % w["gain"])) for w in r["arms"][a]["weakest_modes"]])
