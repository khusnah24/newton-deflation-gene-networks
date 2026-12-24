"""Cost to obtain all three roots of Model B as a function of the guess box [0,L]^3.
Same budget for both methods (20000 iterations). Writes boxcost.json."""
import json
import numpy as np
from multiprocessing import Pool
import solvers as S
from run_more import FOLD, roots_B, which, tol_of, SEED

def job(j):
    d, L, method = j
    with np.errstate(all="ignore"):
        a = FOLD+d; R = roots_B(a); tol = 10*tol_of(R); cost = []
        for t in range(100):
            rng = np.random.default_rng([SEED, 11, t]); found, seen, its = [], set(), 0
            while its < 20000 and len(seen) < 3:
                g = rng.uniform(0, L, 3)
                if method == "Newton":
                    x, k = S.newton(S.F3, S.J3, g, a); its += max(k, 1)
                    i = which(x, R, tol)
                    if i >= 0: seen.add(i)
                else:
                    while len(seen) < 3 and its < 20000:
                        x, k = S.deflated(S.F3, S.J3, g.copy(), a, found, 2, False); its += max(k, 1)
                        if x is None: break
                        found.append(x); i = which(x, R, tol)
                        if i >= 0: seen.add(i)
            if len(seen) == 3 and its <= 20000: cost.append(its)
    return dict(d=d, L=L, method=method, ok=len(cost), median=float(np.median(cost)) if cost else None,
                p90=float(np.percentile(cost, 90)) if cost else None)

if __name__ == "__main__":
    with Pool() as P:
        out = P.map(job, [(d, L, m) for d in (1.0, 1e-2, 1e-4, 1e-6) for L in (10, 30, 100, 300, 1000, 3000) for m in ("Newton", "Deflation")], 1)
    json.dump(out, open("boxcost.json", "w"), indent=1)
    for r in out: print(r)
