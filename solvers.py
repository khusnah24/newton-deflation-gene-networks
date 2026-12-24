"""Models and solvers. Parameters follow Prakash et al. (point values; see paper, Methods)."""
import numpy as np
from mpmath import iv, mp, mpf, matrix, lu_solve, findroot

# ---------- Model A: positive autoregulation (1 variable) ----------
H, K1 = 10, 10.0
def F1(x, s): return np.array([s*x[0]**H/(x[0]**H + K1**H) - x[0]])
def J1(x, s): return np.array([[s*H*K1**H*x[0]**(H-1)/(x[0]**H + K1**H)**2 - 1]])
S_STAR = K1*H*(H-1)**(1/H - 1)          # closed-form saddle-node
X_STAR = K1*(H-1)**(1/H)

# ---------- Model B: dual positive feedback (3 variables) ----------
U, G, K, B = 1.0, 1.0, 10.0, -0.5
def F3(x, a):
    x1, x2, z = x; t = z/K
    return np.array([U + a/(1+t**3) + (B*z-G)*x1, U + a/(1+t**2) + (B*z-G)*x2,
                     a + (B*(x1+x2)-G)*z])
def J3(x, a):
    x1, x2, z = x; t = z/K
    return np.array([[B*z-G, 0, -a*3*t**2/K/(1+t**3)**2 + B*x1],
                     [0, B*z-G, -a*2*t/K/(1+t**2)**2 + B*x2],
                     [B*z, B*z, B*(x1+x2)-G]])

# ---------- solvers ----------
TOL, MAXIT, DIV = 1e-9, 100, 1e8

def newton(F, J, x, a, damped=False, hist=None):
    for k in range(MAXIT+1):
        f = F(x, a); nf = np.linalg.norm(f)
        if hist is not None: hist.append(x.copy())
        if nf < TOL: return x, k
        if k == MAXIT: break
        try: d = -np.linalg.solve(J(x, a), f)
        except np.linalg.LinAlgError: break
        lam = 1.0
        if damped:
            while lam > 1e-4 and not np.linalg.norm(F(x+lam*d, a)) < (1-1e-4*lam)*nf:
                lam /= 2
        x = x + lam*d
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > DIV: break
    return None, k

def broyden(F, J, x, a, hist=None):
    f = F(x, a); Bk = J(x, a)
    for k in range(MAXIT+1):
        if hist is not None: hist.append(x.copy())
        if np.linalg.norm(f) < TOL: return x, k
        if k == MAXIT: break
        try: d = -np.linalg.solve(Bk, f)
        except np.linalg.LinAlgError: break
        if d @ d == 0: break
        x = x + d
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > DIV: break
        fn = F(x, a); Bk = Bk + np.outer(fn - f - Bk @ d, d)/(d @ d); f = fn
    return None, k

def deflated(F, J, x, a, roots, p=2, damped=False):
    """Newton on G = M F with M = prod(||x-r||^-p + 1); only tau (a scalar) is extra."""
    def Gn(y):
        M = 1.0
        for r in roots: M *= max(np.linalg.norm(y-r), 1e-150)**(-p) + 1
        return M*np.linalg.norm(F(y, a))
    for k in range(MAXIT+1):
        f = F(x, a); nf = np.linalg.norm(f)
        if nf < TOL and all(np.linalg.norm(x-r) > 1e-6 for r in roots): return x, k
        if k == MAXIT: break
        try: d = -np.linalg.solve(J(x, a), f)
        except np.linalg.LinAlgError: break
        g = np.zeros_like(x)
        for r in roots:
            n = max(np.linalg.norm(x-r), 1e-150)
            g += -p*(x-r)/(n**2*(1+n**p))
        den = 1 - g @ d
        if den == 0 or not np.isfinite(den): break
        step = d/den; lam = 1.0
        if damped:
            g0 = Gn(x)
            while lam > 1e-4 and not Gn(x+lam*step) < g0: lam /= 2
        x = x + lam*step
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > DIV: break
    return None, k

# ---------- certification (Krawczyk) ----------
def _ivF(model, X, a):
    a = iv.mpf(a)
    if model == 1:
        x = X[0]; return [a*(1 - iv.mpf(K1)**H/(x**H + iv.mpf(K1)**H)) - x]
    x1, x2, z = X; t = z/K
    return [U + a/(1+t**3) + (B*z-G)*x1, U + a/(1+t**2) + (B*z-G)*x2, a + (B*(x1+x2)-G)*z]
def _ivJ(model, X, a):
    a = iv.mpf(a)
    if model == 1:
        x = X[0]; return [[a*H*iv.mpf(K1)**H*x**(H-1)/(x**H + iv.mpf(K1)**H)**2 - 1]]
    x1, x2, z = X; t = z/K; d = B*z - G; o = 0*d
    return [[d, o, -a*3*t**2/K/(1+t**3)**2 + B*x1],
            [o, d, -a*2*t/K/(1+t**2)**2 + B*x2],
            [B*z, B*z, B*(x1+x2)-G]]

def krawczyk(model, lo, hi, a):
    n = len(lo); m = (lo+hi)/2; J = J1 if model == 1 else J3
    try: Y = np.linalg.inv(J(m, a))
    except np.linalg.LinAlgError: return None
    X = [iv.mpf([float(p), float(q)]) for p, q in zip(lo, hi)]
    M = [iv.mpf(float(v)) for v in m]
    Fm, JX = _ivF(model, M, a), _ivJ(model, X, a)
    out = []
    for i in range(n):
        v = M[i] - sum(iv.mpf(float(Y[i, j]))*Fm[j] for j in range(n))
        for k in range(n):
            c = (1 if i == k else 0) - sum(iv.mpf(float(Y[i, j]))*JX[j][k] for j in range(n))
            v += c*(X[k]-M[k])
        out.append((float(v.a), float(v.b)))
    return np.array(out)

def branch_and_prune(model, lo, hi, a, maxboxes=60000):
    """All roots in [lo,hi]. Returns roots, boxes processed, undecided boxes."""
    J = J1 if model == 1 else J3; F = F1 if model == 1 else F3
    pieces, roots, n, left = [(lo, hi)], [], 0, 0
    while pieces:
        if n >= maxboxes: return roots, n, left+len(pieces)
        lo, hi = pieces.pop(); n += 1
        X = [iv.mpf([float(p), float(q)]) for p, q in zip(lo, hi)]
        if any(v.a > 0 or v.b < 0 for v in _ivF(model, X, a)): continue
        k = krawczyk(model, lo, hi, a)
        if k is not None:
            nl, nh = np.maximum(lo, k[:, 0]), np.minimum(hi, k[:, 1])
            if np.any(nl > nh): continue
            if np.all(k[:, 0] > lo) and np.all(k[:, 1] < hi):
                m = (nl+nh)/2
                for _ in range(8): m = m - np.linalg.solve(J(m, a), F(m, a))
                if not any(np.linalg.norm(m-r) < 1e-7 for r in roots): roots.append(m)
                continue
            if np.max(nh-nl) < 0.5*np.max(hi-lo): pieces.append((nl, nh)); continue
            lo, hi = nl, nh
        if np.max(hi-lo) < 1e-9: left += 1; continue
        i = int(np.argmax(hi-lo)); c = lo[i] + 0.4973*(hi[i]-lo[i])
        h1 = hi.copy(); h1[i] = c; l2 = lo.copy(); l2[i] = c
        pieces += [(lo, h1), (l2, hi)]
    return sorted(roots, key=lambda r: r[-1]), n, left

# ---------- high-precision helpers ----------
def mpF3(x, a):
    x1, x2, z = x; t = z/10
    return [1 + a/(1+t**3) + (-z/2-1)*x1, 1 + a/(1+t**2) + (-z/2-1)*x2, a + (-(x1+x2)/2-1)*z]
def mpJ3(x, a):
    x1, x2, z = x; t = z/10
    return matrix([[-z/2-1, 0, -a*3*t**2/10/(1+t**3)**2 - x1/2],
                   [0, -z/2-1, -a*2*t/10/(1+t**2)**2 - x2/2],
                   [-z/2, -z/2, -(x1+x2)/2-1]])
def mp_root(x0, a, dps=60):
    mp.dps = dps; x = [mpf(float(v)) for v in x0]
    for _ in range(80):
        d = lu_solve(mpJ3(x, a), matrix([-v for v in mpF3(x, a)]))
        x = [x[i]+d[i] for i in range(3)]
        if max(abs(v) for v in d) < mpf(10)**(-dps+12): break
    return x
def fold_point():
    """Solve F=0, det J=0 for Model B at 50 digits."""
    mp.dps = 50
    base = branch_and_prune(3, np.zeros(3), np.full(3, 200.0), 30.1734)[0]
    pairs = [(np.linalg.norm(p-q), i, j) for i, p in enumerate(base) for j, q in enumerate(base) if i < j]
    _, i, j = min(pairs); m = (base[i]+base[j])/2
    eq = lambda x1, x2, z, a: mpF3([x1, x2, z], a) + [mp.det(mpJ3([x1, x2, z], a))]
    sol = findroot(eq, [mpf(float(m[0])), mpf(float(m[1])), mpf(float(m[2])), mpf("30.17329")])
    return float(sol[3]), np.array([float(sol[i]) for i in range(3)])
