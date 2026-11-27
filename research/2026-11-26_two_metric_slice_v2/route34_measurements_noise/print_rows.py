"""Print and record the exact rows each configuration passes to the inverse (linear ladder and nonlinear/noise inverse).

usage: python -B print_rows.py > rows_passed.txt   (also writes rows_passed.json)
"""
import json

lad = json.load(open("config_ladder_d16_s0.json"))
rep = json.load(open("stalled_replay.json"))
noise = json.load(open("noise_sigma_summary.json"))
first = noise[sorted(noise)[0]]

out = {"linear_ladder_bloch_rows": {}, "nonlinear_inverse_rows_K16_n256": rep["rows_passed"],
       "noise_inverse_rows": {"setting": first["setting"], "rows": first["rows_passed"]}}
print("Rows passed to the inverse, by configuration")
print("=" * 100)
print("A. Linearized ladder (v1 Experiment 3 Bloch columns, unit H^s Fourier velocity inputs on the admissible space)")
for cf, chans in lad["configs"].items():
    per = lad["rows_passed"][cf]["per_class_rows"]
    print(f"  {cf}: channels {chans}")
    for r, d in per.items():
        print(f"     class {r}: " + ", ".join(f"{ch} {n} rows" for ch, n in d.items()))
    out["linear_ladder_bloch_rows"][cf] = {"channels": chans, "per_class_rows": per}
print("  channel weights:")
for ch, w in lad["rows_record_by_class"]["0"]["channels"].items():
    print(f"     {ch}: {w['weight']}")
c0 = lad["rows_record_by_class"]["0"]
print(f"  Rc zero-frequency row on the admissible space: max |entry| = "
      f"{c0['Rc_zero_frequency_row_max_abs_on_admissible_space']:.3e} (raw inputs: "
      f"{c0['Rc_zero_frequency_row_max_abs_raw_inputs']:.3e})")
print(f"  Lam row (class 0 only; classes 1, 2: {lad['rows_record_by_class']['1']['Lam_row_by_input_mode']}): "
      + ", ".join(f"|k|={k}: {v:.2e}" for k, v in c0["Lam_row_by_input_mode"].items()))
print()
print("B. Nonlinear inverse / noise inverse (whitened real Fourier rows; unknowns = L2-orthonormal coordinates of the")
print("   constrained band |k| <= K)")
for label, rows in (("K=16, n=256 (stalled-candidate replay)", rep["rows_passed"]),
                    (f"K={first['setting']['K']}, N_obs={first['setting']['n_obs']} (noise base setting)",
                     first["rows_passed"])):
    print(f"  {label}")
    for cf, d in rows.items():
        print(f"     {cf}: {d['rows']} rows x {d['unknowns']} unknowns; blocks {d['blocks']}")
        for line in d["detail"]:
            print(f"         - {line}")
print(f"  lambda(a) mean row (the anchor), max |entry| = {rep['lam_a_mean_row_max_abs']:.1e}: not passed")
json.dump(out, open("rows_passed.json", "w"), indent=1)
