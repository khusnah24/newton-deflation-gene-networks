"""Additional experiments: coupled chains (dimension), deflation shift, parameter
perturbations and size of the initial-guess box. Writes more.json."""
import json, itertools
import numpy as np
from multiprocessing import Pool
from mpmath import mp, mpf, matrix, findroot
import solvers as S

SEED = 2026
with open("results.json") as fh: FOLD = json.load(fh)["fold3"]

# ---- E1: k coupled copies of Model A (ring, diffusive coupling c) ----
C = 0.001
def Fk(x, s):
    h = x**S.H
    return s*h/(h + S.K1**S.H) - x + C*(np.roll(x, -1) + np.roll(x, 1) - 2*x)
def Jk(x, s):
    k = len(x); KH = S.K1**S.H
    A = np.diag(s*S.H*KH*x**(S.H-1)/(x**S.H + KH)**2 - 1 - 2*C)
    for i in range(k):
        A[i, (i+1) % k] += C; A[i, (i-1) % k] += C
    return A

def reference(k, s):
    """Continue every product root of the uncoupled system to coupling C."""
    global C
    r1 = S.branch_and_prune(1, np.array([-1.0]), np.array([s+1]), s)[0]
    vals = [float(r[0]) for r in r1]; target, out = C, []
    for combo in itertools.product(vals, repeat=k):
        x = np.array(combo)
        for c in np.linspace(0, target, 6)[1:]:
            C = c
            for _ in range(20): x = x - np.linalg.solve(Jk(x, s), Fk(x, s))
        out.append(x)
    C = target
    R = np.array(out)
    assert max(np.linalg.norm(Fk(r, s)) for r in R) < 1e-9
    sep = min(np.linalg.norm(R[i]-R[j]) for i in range(len(R)) for j in range(i))
    assert sep > 1e-2
    return R

BUDGET, TRIALS = 20000, 20
def chain(job):
    k, s, method = job
    with np.errstate(all="ignore"):
        R = reference(k, s); n = len(R); fr, full = [], []
        marks = [1000, 5000, 20000]
        for t in range(TRIALS):
            rng = np.random.default_rng([SEED, k, t])
            found, its, seen, hist = [], 0, set(), []
            def add(r):
                if r is None: return
                d = np.linalg.norm(R-r, axis=1); i = int(np.argmin(d))
                if d[i] < 1e-3: seen.add(i)
            while its < BUDGET and len(seen) < n:
                g = rng.uniform(0, s+1, k)
                if method == "Newton":
                    x, m = S.newton(Fk, Jk, g, s); its += max(m, 1); add(x); hist.append((its, len(seen)))
                else:
                    while its < BUDGET and len(seen) < n:
                        x, m = S.deflated(Fk, Jk, g.copy(), s, found, 2, False); its += max(m, 1)
                        if x is None: hist.append((its, len(seen))); break
                        found.append(x); add(x); hist.append((its, len(seen)))
            fr.append([100*max([c for i, c in hist if i <= b], default=0)/n for b in marks])
            full.append(its if len(seen) == n else None)
    ok = [v for v in full if v is not None]
    return dict(k=k, s=s, method=method, nroots=n, marks=marks, frac=np.mean(fr, axis=0).tolist(),
                ok=100*len(ok)/TRIALS, median=float(np.median(ok)) if ok else None)

# ---- shared helpers for Model B ----
def roots_B(a):
    r, boxes, left = S.branch_and_prune(3, np.zeros(3), np.full(3, 200.0), a)
    assert left == 0
    return r
def which(x, roots, tol):
    if x is None: return -1
    d = [np.linalg.norm(x-r) for r in roots]; i = int(np.argmin(d))
    return i if d[i] < tol else -1
def tol_of(roots):
    return min(1e-3, min(np.linalg.norm(p-q) for i, p in enumerate(roots) for q in roots[i+1:])/10)

def deflated_shift(x, a, roots, sigma, p=2):
    """Deflated Newton with M = prod(||x-r||^-p + sigma), full steps."""
    for k in range(S.MAXIT+1):
        f = S.F3(x, a)
        if np.linalg.norm(f) < S.TOL and all(np.linalg.norm(x-r) > 1e-6 for r in roots): return x, k
        if k == S.MAXIT: break
        try: d = -np.linalg.solve(S.J3(x, a), f)
        except np.linalg.LinAlgError: break
        g = np.zeros(3)
        for r in roots:
            n = max(np.linalg.norm(x-r), 1e-150); g += -p*(x-r)/(n**2*(1+sigma*n**p))
        den = 1 - g @ d
        if den == 0 or not np.isfinite(den): break
        x = x + d/den
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > S.DIV: break
    return None, k

def defl_rates(a, roots, guesses, solver):
    tol, cnt = 10*tol_of(roots), []
    for g in guesses:
        found = []
        while True:
            r, _ = solver(g.copy(), a, found)
            if r is None: break
            found.append(r)
        cnt.append(len({which(r, roots, tol) for r in found} - {-1}))
    cnt = np.array(cnt)
    return float(100*np.mean(cnt >= 2)), float(100*np.mean(cnt >= 3))

# ---- E2: deflation shift ----
def shift(job):
    d, sigma = job
    with np.errstate(all="ignore"):
        a = FOLD+d; R = roots_B(a)
        g = np.random.default_rng(SEED).uniform(0, 100, (500, 3))
        two, three = defl_rates(a, R, g, lambda x, a, f: deflated_shift(x, a, f, sigma))
    return dict(d=d, sigma=sigma, two=two, three=three)

# ---- E3: perturbed parameters ----
def fold_for(beta, K, gam):
    mp.dps = 40
    def eq(x1, x2, z, a):
        t = z/K; d = beta*z - gam
        F = [1 + a/(1+t**3) + d*x1, 1 + a/(1+t**2) + d*x2, a + (beta*(x1+x2)-gam)*z]
        J = matrix([[d, 0, -a*3*t**2/K/(1+t**3)**2 + beta*x1],
                    [0, d, -a*2*t/K/(1+t**2)**2 + beta*x2],
                    [beta*z, beta*z, beta*(x1+x2)-gam]])
        return F + [mp.det(J)]
    # continuation from the nominal parameters
    v = [mpf("0.5153944566596639"), mpf("0.7819118864343579"), mpf("18.301782745322523"), mpf("30.173292168040337")]
    b0, K0, g0 = mpf(-0.5), mpf(10), mpf(1)
    b1, K1, g1 = mpf(float(beta)), mpf(float(K)), mpf(float(gam))
    for s in range(1, 6):
        beta, K, gam = b0+(b1-b0)*s/5, K0+(K1-K0)*s/5, g0+(g1-g0)*s/5
        sol = findroot(eq, v); v = [sol[i] for i in range(4)]
    return float(v[3])

def perturbed(i):
    rng = np.random.default_rng([SEED, 7, i])
    beta, K, gam = -0.5*rng.uniform(0.9, 1.1), 10*rng.uniform(0.9, 1.1), rng.uniform(0.95, 1.05)
    a0 = fold_for(beta, K, gam); S.B, S.K, S.G = beta, K, gam
    out = dict(beta=beta, K=K, gamma=gam, fold=a0, d={})
    with np.errstate(all="ignore"):
        for d in (1.0, 1e-4):
            a = a0+d; R = roots_B(a); assert len(R) == 3
            g = np.random.default_rng(SEED).uniform(0, 100, (500, 3)); tol = tol_of(R)
            nw = 100*np.mean([which(S.newton(S.F3, S.J3, x.copy(), a)[0], R, tol) >= 0 for x in g])
            br = 100*np.mean([which(S.broyden(S.F3, S.J3, x.copy(), a)[0], R, tol) >= 0 for x in g])
            _, full3 = defl_rates(a, R, g[:200], lambda x, a, f: S.deflated(S.F3, S.J3, x, a, f, 2, False))
            two1, _ = defl_rates(a, R, g[:200], lambda x, a, f: S.deflated(S.F3, S.J3, x, a, f, 1, True))
            out["d"][str(d)] = dict(newton=float(nw), broyden=float(br), defl3=full3, defl2=two1)
    S.B, S.K, S.G = -0.5, 10.0, 1.0
    return out

# ---- E4: size of the initial-guess box ----
def box(job):
    d, L = job
    with np.errstate(all="ignore"):
        a = FOLD+d; R = roots_B(a); tol = tol_of(R)
        g = np.random.default_rng(SEED).uniform(0, L, (1000, 3))
        res = [S.newton(S.F3, S.J3, x.copy(), a) for x in g]
        idx = np.array([which(x, R, tol) for x, _ in res])
        share = [float(100*np.mean(idx == i)) for i in range(3)]
        its = np.array([k for _, k in res]); rng = np.random.default_rng(SEED); cost = []
        for t in range(100):
            seen, c = set(), 0
            for j in rng.permutation(1000)[:200]:
                c += its[j]
                if idx[j] >= 0: seen.add(idx[j])
                if len(seen) == 3: cost.append(int(c)); break
        two, three = defl_rates(a, R, g[:300], lambda x, a, f: S.deflated(S.F3, S.J3, x, a, f, 2, False))
    return dict(d=d, L=L, success=float(100*np.mean(idx >= 0)), share=share,
                cost=float(np.median(cost)) if cost else None, ok=len(cost), defl2=two, defl3=three)

if __name__ == "__main__":
    with Pool() as P:
        out = dict(
            chain=P.map(chain, [(k, s, m) for s in (20.0, S.S_STAR+0.5) for k in (1, 2, 3, 4, 5) for m in ("Newton", "Deflation")], 1),
            shift=P.map(shift, [(d, s) for d in (1.0, 1e-2, 1e-4, 1e-6) for s in (0.0, 0.01, 0.1, 1.0, 10.0)], 1),
            perturbed=P.map(perturbed, range(20), 1),
            box=P.map(box, [(d, L) for d in (1.0, 1e-4) for L in (10, 30, 100, 300, 1000)], 1))
    json.dump(out, open("more.json", "w"), indent=1)
