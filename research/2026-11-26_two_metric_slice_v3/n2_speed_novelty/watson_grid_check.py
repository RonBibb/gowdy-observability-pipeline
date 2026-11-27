"""Route N2 sanity check of |J0(x)| <= sqrt(2/(pi x)) and of x(J0^2 + Y0^2) < 2/pi on a grid (floating point, not a proof).
Also recomputes route 6R's k > 64 tail arithmetic (ref6_speed_symbol.py lines 102-111). Usage: python -I watson_grid_check.py"""
import json
import math
import time

import numpy as np
from scipy.special import j0, y0

t0 = time.time()
cpus = [l.split(':', 1)[1].strip() for l in open('/proc/self/status') if l.startswith('Cpus_allowed_list')][0]
out = dict(Cpus_allowed_list=cpus)
x = np.concatenate([np.logspace(-8, 0, 200001), np.arange(1.0, 5000.0, 1e-3)])
J, Y = j0(x), y0(x)
s = np.sqrt(x) * np.abs(J)
m = x * (J * J + Y * Y)
out['grid'] = dict(n=int(x.size), x_min=float(x.min()), x_max=float(x.max()), spacing='logspace 1e-8..1 (200001 pts) + step 1e-3 on [1, 5000)')
out['max_sqrt_x_abs_J0'] = float(s.max())
out['argmax_x'] = float(x[np.argmax(s)])
out['sqrt_2_over_pi'] = math.sqrt(2 / math.pi)
out['max_x_M0sq'] = float(m.max())
out['two_over_pi'] = 2 / math.pi
xc = np.arange(0.01, 5000.0, 0.5)
mc = xc * (j0(xc) ** 2 + y0(xc) ** 2)
out['coarse_monotone_check'] = dict(step=0.5, n=int(xc.size), decreasing_steps=int((np.diff(mc) <= 0).sum()), min_increment=float(np.diff(mc).min()))
xs = np.array([10.0, 100.0, 1000.0])
ms = xs * (j0(xs) ** 2 + y0(xs) ** 2)
out['deficit_vs_DLMF_10_18_17'] = [dict(x=float(a), deficit=float(2 / math.pi - b), leading_prediction=float((2 / math.pi) / (8 * a * a))) for a, b in zip(xs, ms)]
k = np.arange(1, 100001, dtype=float)
r = np.sqrt(np.pi * k) * np.abs(j0(2 * k))
out['max_sqrt_pi_k_abs_J0_2k'] = float(r.max())
out['argmax_k'] = int(k[np.argmax(r)])
a, mu, c = 2.0, 0.25, 2 + math.pi / 2
inv, inv2, k1 = 1 / a - 1 / c, 1 / a ** 2 - 1 / c ** 2, 65
Bk = math.exp(mu * inv / (2 * k1))
lead, rem = mu / 2 * inv, mu * inv2 / 4 + mu ** 2 * Bk * inv ** 2
pref = math.sqrt(2 * c / (math.pi * a))
out['route6R_tail'] = dict(lead=lead, rem=rem, pref=pref, even_tail_k65=pref / ((lead - rem / k1) * math.sqrt(k1)),
                           odd_tail_k65=pref / ((1 - mu * Bk * inv / k1) * k1 ** 1.5))
out['wall_s'] = round(time.time() - t0, 2)
print(json.dumps(out, indent=1))
