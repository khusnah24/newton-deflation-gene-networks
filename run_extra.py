"""Convergence order, accuracy/sensitivity, iteration-cap sensitivity and basin maps."""
import json, numpy as np
from mpmath import mp, mpf, matrix, lu_solve
from multiprocessing import Pool
import solvers
from solvers import *
from run_experiments import which, setup, FOLD, XFOLD, SEED, NG

def norm(v): return mp.sqrt(sum(t*t for t in v))

def accuracy(d):
    mp.dps = 60
    a = FOLD + d
    roots = branch_and_prune(3, np.zeros(3), np.full(3, 200.0), a)[0]
    r = roots[-1]                                   # one of the two merging roots
    ex = mp_root(r, mpf(a))
    stop, _ = newton(F3, J3, r*1.02, a)
    best = stop.copy()
    for _ in range(8): best = best - np.linalg.solve(J3(best, a), F3(best, a))
    pert = mp_root(r, mpf(a)*(1+mpf("1e-10")))
    ex = mp_root(r, mpf(a))
    rel = lambda v: float(norm([mpf(float(v[i]))-ex[i] for i in range(3)])/norm(ex))
    return dict(d=d, err_stop=rel(stop), err_best=rel(best),
                residual=float(np.linalg.norm(F3(stop, a))),
                shift=float(norm([pert[i]-ex[i] for i in range(3)])/norm(ex)),
                cond=float(np.linalg.cond(J3(best, a))))

def order_history(d):
    """60-digit Newton and Broyden near the merging root; d=0 is the fold itself."""
    mp.dps = 120 if d == 0 else 60
    if d == 0:
        eq = lambda x1,x2,z,a: mpF3([x1,x2,z], a) + [mp.det(mpJ3([x1,x2,z], a))]
        sol = mp.findroot(eq, [mpf(float(v)) for v in XFOLD] + [mpf(FOLD)])
        a, ex = sol[3], [sol[i] for i in range(3)]
        x0 = [ex[0], ex[1], ex[2] + mpf("0.5")]
        sep = 0.0
    else:
        a = mpf(FOLD + d)
        roots = branch_and_prune(3, np.zeros(3), np.full(3, 200.0), FOLD+d)[0]
        ex = mp_root(roots[-1], a, 60)
        mid = mp_root(roots[-2], a, 60)
        sep = float(norm([ex[i]-mid[i] for i in range(3)]))
        x0 = [ex[i] + mpf("0.25")*(ex[i]-mid[i]) for i in range(3)]
    out = dict(d=d, sep=sep)
    for name in ("Newton", "Broyden"):
        x = list(x0); Bk = mpJ3(x, a); f = matrix(mpF3(x, a)); errs = []
        for k in range(40):
            e = norm([x[i]-ex[i] for i in range(3)]); errs.append(float(e))
            if e < mpf("1e-20"): break
            dx = lu_solve(mpJ3(x, a) if name == "Newton" else Bk, -f)
            x = [x[i]+dx[i] for i in range(3)]
            fn = matrix(mpF3(x, a))
            if name == "Broyden":
                y = fn - f - Bk*dx; dd = sum(v*v for v in dx)
                Bk = Bk + y*dx.T/dd
            f = fn
        out[name] = errs
    return out

def capcost(job):
    cap, d = job
    solvers.MAXIT = cap
    with np.errstate(all="ignore"):
        a, F, J, roots, *_, sep, tol, gmax, dim = setup(3, d)
        guesses = np.random.default_rng(SEED).uniform(0, gmax, (NG, dim))
        r2 = np.random.default_rng(SEED+1); c = []; ok = 0
        for _ in range(100):
            found, tot = [], 0
            for j in r2.permutation(NG)[:30]:
                while len({which(r, roots, 10*tol) for r in found}-{-1}) < 3:
                    r, k = deflated(F, J, guesses[j].copy(), a, found, 2, False); tot += k
                    if r is None: break
                    found.append(r)
                if len({which(r, roots, 10*tol) for r in found}-{-1}) == 3: ok += 1; c.append(tot); break
    return dict(cap=cap, d=d, ok=ok, median=float(np.median(c)) if c else None)

def newton_grid(a, n=300):
    u, z = np.meshgrid(np.linspace(0, 60, n), np.linspace(0, 100, n))
    X = np.stack([u.ravel(), u.ravel(), z.ravel()], 1)
    for _ in range(60):
        x1, x2, x3 = X.T; t = x3/K
        Fv = np.stack([U + a/(1+t**3) + (B*x3-G)*x1, U + a/(1+t**2) + (B*x3-G)*x2,
                       a + (B*(x1+x2)-G)*x3], 1)
        Jv = np.zeros((len(X), 3, 3))
        Jv[:,0,0] = Jv[:,1,1] = B*x3-G
        Jv[:,0,2] = -a*3*t**2/K/(1+t**3)**2 + B*x1
        Jv[:,1,2] = -a*2*t/K/(1+t**2)**2 + B*x2
        Jv[:,2,0] = Jv[:,2,1] = B*x3
        Jv[:,2,2] = B*(x1+x2)-G
        X = X - np.linalg.solve(Jv, Fv[..., None])[..., 0]
    roots = branch_and_prune(3, np.zeros(3), np.full(3, 200.0), a)[0]
    lab = np.full(len(X), -1)
    for i, r in enumerate(roots):
        lab[np.linalg.norm(X-r, axis=1) < 1e-3] = i
    return lab.reshape(n, n)

def deflation_grid(a, n=90):
    roots = branch_and_prune(3, np.zeros(3), np.full(3, 200.0), a)[0]
    out = np.zeros((n, n))
    for i, z in enumerate(np.linspace(0, 100, n)):
        for j, u in enumerate(np.linspace(0, 60, n)):
            found = []
            while True:
                r, _ = deflated(F3, J3, np.array([u, u, z]), a, found, 2, False)
                if r is None: break
                found.append(r)
            out[i, j] = len({which(r, roots, 1e-3) for r in found}-{-1})
    return out

if __name__ == "__main__":
    with np.errstate(all="ignore"):
        acc = [accuracy(d) for d in [10, 1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]]
        orders = [order_history(d) for d in [1.0, 1e-2, 1e-4, 0]]
        with Pool() as P:
            cap = P.map(capcost, [(c, d) for c in (20, 40, 100) for d in (1.0, 1e-2, 1e-4, 1e-6)])
        g1, g2 = newton_grid(FOLD+1), newton_grid(FOLD+1e-6)
        g3 = deflation_grid(FOLD+1)
    np.savez_compressed("basins.npz", newton1=g1, newton6=g2, deflation1=g3)
    json.dump(dict(accuracy=acc, orders=orders, cap=cap), open("extra.json", "w"), indent=1)
    for a in acc: print(a)
    for o in orders: print(o["d"], o["sep"], ["%.1e"%e for e in o["Newton"]], "\n   B", ["%.1e"%e for e in o["Broyden"]])
    for c in cap: print(c)
