"""Dynamic stability (time courses, leading eigenvalues) and a worked iteration example."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import solvers as S
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 6.5, "savefig.dpi": 400, "savefig.bbox": "tight"})
R = json.load(open("results.json")); FOLD = R["fold3"]
m3 = {r["d"]: r for r in R["results"] if r["model"] == 3}
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

def flow(a, x0, T):
    return solve_ivp(lambda t, x: S.F3(x, a), (0, T), x0, method="Radau", jac=lambda t, x: S.J3(x, a),
                     rtol=1e-10, atol=1e-12, dense_output=True)
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.3))
a = FOLD+1; r = [np.array(v) for v in m3[1.0]["roots"]]
w, V = np.linalg.eig(S.J3(r[1], a)); v = np.real(V[:, np.argmax(w.real)]); v *= np.sign(v[2])
for i, eps in enumerate((-2, -0.2, -0.002, 0.002, 0.2, 2)):
    s = flow(a, r[1]+eps*v, 60); t = np.linspace(0, 60, 600)
    axs[0].plot(t, s.sol(t)[2], color=C[0] if eps < 0 else C[1], lw=1)
for root, ls in zip(r, ("-", "--", "-")): axs[0].axhline(root[2], color="gray", ls=ls, lw=.7)
axs[0].set(xlabel="time", ylabel="$x_3$")
for d, c in zip((1.0, 1e-2, 1e-4), C):
    a = FOLD+d; r = [np.array(v) for v in m3[d]["roots"]]
    i = 2 if np.linalg.norm(r[2]-r[1]) < np.linalg.norm(r[0]-r[1]) else 0
    T = 40/np.sqrt(d); s = flow(a, r[1]+1e-3*(r[i]-r[1]), T); t = np.linspace(0, T, 800)
    frac = np.linalg.norm(s.sol(t).T-r[1], axis=1)/np.linalg.norm(r[i]-r[1])
    axs[1].semilogx(t[1:], frac[1:], color=c, label=rf"$\mu={d:g}$")
axs[1].set(xlabel="time", ylabel="distance from unstable state / $\\delta$"); axs[1].legend()
ds = sorted(m3); lam_u = [m3[d]["eig"][1] for d in ds]
lam_s = []
for d in ds:
    e = m3[d]["eig"]; r = [np.array(v) for v in m3[d]["roots"]]
    i = 2 if np.linalg.norm(r[2]-r[1]) < np.linalg.norm(r[0]-r[1]) else 0
    lam_s.append(-e[i])
axs[2].loglog(ds, lam_u, "o-", color=C[1], ms=3, label="unstable state")
axs[2].loglog(ds, lam_s, "s-", color=C[0], ms=3, label="merging stable state")
axs[2].loglog(ds, lam_u[0]*np.sqrt(np.array(ds)/ds[0]), "k--", lw=.8, label="slope 1/2")
axs[2].set(xlabel=r"$\mu$", ylabel=r"$|\lambda_{\max}|$"); axs[2].legend()
for ax, l, t in zip(axs, "abc", ("time courses, $\\mu=1$", "escape", "leading eigenvalue")):
    ax.set_title(f"$\\bf{{{l}}}$  {t}", loc="left")
plt.tight_layout(); plt.savefig("fig14.png"); plt.close()
print("eig", [(d, u, s) for d, u, s in zip(ds, lam_u, lam_s)])

# worked example from one guess, mu = 1
a = FOLD+1; g = np.array([5.0, 5.0, 5.0]); r = [np.array(v) for v in m3[1.0]["roots"]]
def run(fun, *args, **kw):
    h = []; x, k = fun(*args, hist=h, **kw); return x, h
x, hN = run(S.newton, S.F3, S.J3, g.copy(), a)
_, hB = run(S.broyden, S.F3, S.J3, g.copy(), a)
_, hD = run(S.newton, S.F3, S.J3, g.copy(), a, damped=True)
def res(h): return [np.linalg.norm(S.F3(y, a)) for y in h]
rN, rD, rB = res(hN), res(hD), res(hB)
with open("tab_example.tex", "w") as f:
    f.write("\\begin{tabular}{rrrrrrr}\\toprule\n$k$ & $x_1$ & $x_2$ & $x_3$ & $\\|F\\|$ Newton & $\\|F\\|$ damped & $\\|F\\|$ Broyden\\\\\\midrule\n")
    for k in range(max(len(rN), len(rD), len(rB))):
        c = [f"{v:.6f}" for v in hN[k]] if k < len(hN) else ["", "", ""]
        e = [f"{q[k]:.2e}" if k < len(q) else "" for q in (rN, rD, rB)]
        f.write(" & ".join([str(k)] + c + e) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
print(len(rN), len(rD), len(rB), x, S.broyden(S.F3, S.J3, g.copy(), a)[0], S.newton(S.F3,S.J3,g.copy(),a,True)[0])
found = []
while True:
    y, k = S.deflated(S.F3, S.J3, g.copy(), a, found, 2, False); print("defl", k, y)
    if y is None: break
    found.append(y)
