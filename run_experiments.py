"""Runs every experiment in the paper and writes results.json (deterministic: fixed seeds)."""
import json, time, platform
import numpy as np, scipy, mpmath
from multiprocessing import Pool
from mpmath import mp, mpf, matrix, lu_solve
from solvers import *

SEED = 2026
DIST = [70.0, 10.0, 1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
VARIANTS = [(1, True), (2, True), (1, False), (2, False)]      # (p, damped)
NG, ND, NTRIAL = 1000, 500, 100

def which(x, roots, tol):
    if x is None: return -1
    d = [np.linalg.norm(x-r) for r in roots]; i = int(np.argmin(d))
    return i if d[i] < tol else -1

def setup(model, d):
    if model == 3:
        a = FOLD + d; lo, hi = np.zeros(3), np.full(3, 200.0); gmax = 100.0; dim = 3; F, J = F3, J3
    else:
        a = S_STAR + d; lo, hi = np.array([-1.0]), np.array([a+1]); gmax = a+1; dim = 1; F, J = F1, J1
    t = time.perf_counter(); roots, boxes, left = branch_and_prune(model, lo, hi, a); t = time.perf_counter()-t
    sep = min(np.linalg.norm(p-q) for i, p in enumerate(roots) for q in roots[i+1:])
    return a, F, J, roots, boxes, left, t, sep, min(1e-3, sep/10), gmax, dim

def defl_guess(F, J, g, a, found, p, damped, stop=None):
    """Deflate repeatedly from one guess; extends 'found'; returns iterations used."""
    its = 0
    while True:
        if stop and stop(found): return its
        r, k = deflated(F, J, g.copy(), a, found, p, damped); its += k
        if r is None: return its
        found.append(r)

def experiment(job):
    model, d = job
    with np.errstate(all="ignore"):
        a, F, J, roots, boxes, left, bt, sep, tol, gmax, dim = setup(model, d)
        n = len(roots); rng = np.random.default_rng(SEED)
        guesses = rng.uniform(0, gmax, (NG, dim))
        out = dict(model=model, d=d, alpha=a, roots=[r.tolist() for r in roots], boxes=boxes, undecided=left,
                   bp_seconds=bt, separation=sep,
                   cond=[float(np.linalg.cond(J(r, a))) for r in roots],
                   smin=[float(np.linalg.svd(J(r, a))[1][-1]) for r in roots],
                   eig=[float(max(np.linalg.eigvals(J(r, a)).real)) for r in roots], methods={}, deflation={})
        pool = {}
        for name, fun in [("Newton", lambda g: newton(F, J, g, a)),
                          ("Damped Newton", lambda g: newton(F, J, g, a, True)),
                          ("Broyden", lambda g: broyden(F, J, g, a))]:
            res = [fun(g.copy()) for g in guesses]
            idx = np.array([which(x, roots, tol) for x, _ in res]); its = np.array([k for _, k in res])
            pool[name] = (idx, its)
            out["methods"][name] = dict(success=float(100*np.mean(idx >= 0)),
                share=[float(100*np.mean(idx == i)) for i in range(n)], its=float(its.mean()))
        for p, damped in VARIANTS:
            cnt, its = [], []
            for g in guesses[:ND]:
                found = []; its.append(defl_guess(F, J, g, a, found, p, damped))
                cnt.append(len({which(r, roots, 10*tol) for r in found}-{-1}))
            cnt = np.array(cnt)
            out["deflation"][f"p={p},{'damped' if damped else 'full'}"] = dict(
                atleast=[float(100*np.mean(cnt >= m)) for m in range(1, n+1)], its=float(np.mean(its)))
        # cost to obtain ALL roots
        cost = {}
        for name, (idx, its) in pool.items():
            c, ok = [], 0; r2 = np.random.default_rng(SEED+1)
            for _ in range(NTRIAL):
                seen, tot = set(), 0
                for j in r2.permutation(NG)[:200]:
                    tot += its[j]
                    if idx[j] >= 0: seen.add(int(idx[j]))
                    if len(seen) == n: ok += 1; c.append(tot); break
            cost[name] = dict(ok=100*ok/NTRIAL, median=float(np.median(c)) if c else None,
                              p90=float(np.percentile(c, 90)) if c else None)
        for p, damped in [(2, True), (2, False)]:
            c, ok = [], 0; r2 = np.random.default_rng(SEED+1)
            for _ in range(NTRIAL):
                found, tot = [], 0
                for j in r2.permutation(NG)[:30]:
                    tot += defl_guess(F, J, guesses[j], a, found, p, damped,
                                      stop=lambda f: len({which(r, roots, 10*tol) for r in f}-{-1}) == n)
                    if len({which(r, roots, 10*tol) for r in found}-{-1}) == n: ok += 1; c.append(tot); break
            cost[f"Deflated ({'damped' if damped else 'full'})"] = dict(ok=100*ok/NTRIAL,
                median=float(np.median(c)) if c else None, p90=float(np.percentile(c, 90)) if c else None)
        out["cost"] = cost
    print("done", model, d, flush=True)
    return out

FOLD, XFOLD = fold_point()
if __name__ == "__main__":
    with Pool() as P:
        res = P.map(experiment, [(3, d) for d in DIST] + [(1, d) for d in DIST], chunksize=1)
    json.dump(dict(fold3=FOLD, xfold3=XFOLD.tolist(), fold1=S_STAR, xfold1=X_STAR, results=res,
                   env=dict(python=platform.python_version(), numpy=np.__version__, mpmath=mpmath.__version__,
                            scipy=scipy.__version__)), open("results.json", "w"), indent=1)
