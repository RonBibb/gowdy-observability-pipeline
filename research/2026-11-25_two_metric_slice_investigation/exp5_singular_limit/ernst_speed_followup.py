"""Post-hoc E4 follow-up: rate at which the two Ernst branches' P~_tau approach the common limit 1 - sigma|A|.

For large |w|, P_w(+-g) = sigma sgn(w) [1 - 2 rho_+- e^{-2 sigma |w|} + ...], rho_+- = (1 -+ x)/(1 +- x), x = sgn(w) g/sigma,
so |v_+ - v_-| ~ 2 sigma |A| |rho_+ - rho_-| e^{-2 sigma |w|}, |rho_+ - rho_-| = 4|x|/(1-x^2), with w = A tau + B.
Checks, at fixed angles, the fitted decay rate against 2 sigma |A(theta)| and the amplitude against the prediction;
and the branch difference on the angles with |A| >= A0/10 at tau = 2e4.
"""
import json

import mpmath as mp

mp.mp.dps = 40
R = mp.mpf("6259135.6731098705329")
z1 = mp.mpf("2.5084343094094821459")
a = z1/R
A0, eta, phi = mp.mpf("0.025"), mp.mpf("0.035"), mp.pi*mp.sqrt(2)/2
g, q = mp.mpf("0.55"), mp.mpf("0.37")
sigma = mp.sqrt(g*g + q*q)
x = g/sigma
modes = ((1, -A0/mp.besselj(0, a), mp.mpf(0)), (6, -A0*eta/mp.besselj(0, 6*a), phi))
beta = [mp.besselj(0, k*a)*(mp.log(mp.mpf(k)/2) + mp.euler) - mp.pi/2*mp.bessely(0, k*a) for k, _, _ in modes]
A = lambda th: A0*(mp.cos(th) + eta*mp.cos(6*th + phi))
B = lambda th: sum(e*bt*mp.cos(k*th + ph) for (k, e, ph), bt in zip(modes, beta))


def vtilde(tau, th, sign):
    w = A(th)*tau + B(th)        # exact for tau >= 40 up to O(e^{-2 tau} tau)
    s_, c_ = mp.sinh(sigma*w), mp.cosh(sigma*w)
    Pw = sigma*(s_ + sign*x*c_)/(c_ + sign*x*s_)
    return 1 - Pw*A(th)


out = {"fixed_angles": []}
for th in (mp.mpf("0.3"), mp.mpf("1.2"), mp.mpf("1.45"), mp.mpf("2.6"), mp.mpf("4.0")):
    taus = [mp.mpf(500), mp.mpf(1000), mp.mpf(2000), mp.mpf(4000)]
    diffs = [abs(vtilde(t, th, 1) - vtilde(t, th, -1)) for t in taus]
    rates = [-(mp.log(d2) - mp.log(d1))/(t2 - t1) for (t1, d1), (t2, d2) in zip(zip(taus, diffs), zip(taus[1:], diffs[1:]))]
    w = A(th)*taus[-1] + B(th)
    pred = 2*sigma*abs(A(th))*4*x/(1 - x*x)*mp.e**(-2*sigma*abs(w))
    out["fixed_angles"].append({"theta": mp.nstr(th, 4), "A": mp.nstr(A(th), 6), "2 sigma |A|": mp.nstr(2*sigma*abs(A(th)), 8),
                                "fitted_rates": [mp.nstr(r, 8) for r in rates],
                                "diff_at_4000": mp.nstr(diffs[-1], 6), "predicted_at_4000": mp.nstr(pred, 6),
                                "observed_over_predicted": mp.nstr(diffs[-1]/pred, 8)})
grid = [2*mp.pi*j/720 for j in range(720)]
far = [th for th in grid if abs(A(th)) >= A0/10]
out["max_branch_difference_|A|>=A0/10_tau=2e4"] = mp.nstr(max(abs(vtilde(mp.mpf(20000), th, 1) - vtilde(mp.mpf(20000), th, -1))
                                                              for th in far), 6)
out["angles_used"] = len(far)
print(json.dumps(out, indent=1))
