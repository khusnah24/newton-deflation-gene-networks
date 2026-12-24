"""All figures of the paper, built from results.json, extra.json and basins.npz."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import ListedColormap, BoundaryNorm
from solvers import *

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "lines.markersize": 4,
                     "lines.linewidth": 1.2, "savefig.dpi": 400, "savefig.bbox": "tight"})
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000"]
R = json.load(open("results.json")); E = json.load(open("extra.json")); Z = np.load("basins.npz")
m3 = sorted([r for r in R["results"] if r["model"] == 3], key=lambda r: r["d"])
m1 = sorted([r for r in R["results"] if r["model"] == 1], key=lambda r: r["d"])
D = [r["d"] for r in m3]; XL = r"distance to fold, $\mu$"
FOLD = R["fold3"]
def save(n): plt.savefig(f"fig{n}.png"); plt.close()

# Fig 1 workflow
fig, ax = plt.subplots(figsize=(7.1, 3.0)); ax.axis("off"); ax.set(xlim=(0, 10), ylim=(-.15, 4))
def box(x, y, t, c):
    ax.add_patch(FancyBboxPatch((x, y), 2.0, .9, boxstyle="round,pad=0.08", fc=c, ec="#333"))
    ax.text(x+1, y+.45, t, ha="center", va="center", fontsize=7.5)
def arrow(a, b): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color="#333"))
box(.1, 2.7, "Gene network models\nA: 1 variable\nB: 3 variables", "#dce9f7")
box(2.7, 2.7, "Fold point $\\alpha^*$\n$F=0,\\ \\det J=0$\n(50 digits)", "#dce9f7")
box(5.3, 2.7, "Certified reference\nKrawczyk +\nbranch and prune", "#e3f1df")
box(7.9, 2.7, "Parameter sweep\n$\\mu=\\alpha-\\alpha^*$\n$10^{-6}$ to 70", "#dce9f7")
for x in (2.2, 4.8, 7.4): arrow((x, 3.15), (x+.45, 3.15))
for x, t in zip((.1, 2.7, 5.3, 7.9), ["Newton", "Damped Newton\n(line search)", "Broyden", "Deflated Newton\n$p=1,2$; full or damped"]):
    box(x, 1.35, t, "#fdebd3"); arrow((8.9, 2.62), (x+1, 2.33))
box(1.4, .05, "Accuracy and\nconvergence order\n(60 digits)", "#eee3f3")
box(4.0, .05, "Reliability from\nrandom initial\nguesses", "#eee3f3")
box(6.6, .05, "Cost to recover\nall steady states", "#eee3f3")
for x in (1.1, 3.7, 6.3, 8.9):
    for t in (2.4, 5.0, 7.6): 
        if abs(x-t) < 1.5: arrow((x, 1.27), (t, 1.03))
save(1)

# Fig 2 F(x) and bifurcation diagrams
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
xs = np.linspace(0, 18, 500)
for s, l, c in [(S_STAR+2, r"$\mu=2$", C[0]), (S_STAR, r"$\mu=0$", C[1]), (S_STAR-2, r"$\mu=-2$", C[2])]:
    ax[0].plot(xs, s*xs**H/(xs**H+K1**H)-xs, color=c, label=l)
ax[0].axhline(0, color="k", lw=.5); ax[0].set(xlabel="$x$", ylabel="$F(x)$", title="a  Model A"); ax[0].legend()
x = np.linspace(8, 30, 4000); s = x*(1+(K1/x)**H)
for mask, st, l in [(x < X_STAR, "--", "unstable"), (x >= X_STAR, "-", "stable")]:
    ax[1].plot(s[mask], x[mask], st, color=C[0], label=l)
ax[1].plot([0, 30], [0, 0], color=C[0]); ax[1].plot(S_STAR, X_STAR, "ko")
ax[1].set(xlim=(0, 30), xlabel=r"$s$", ylabel="$x^*$", title="b  Model A branches"); ax[1].legend()
z = np.geomspace(.5, 110, 20000); t = z/K
# a(z): solve linear relation a + (B*(X1+X2)-G) z = 0 for a
den = G - B*z; c1 = 1/(1+t**3); c2 = 1/(1+t**2)
a = (G*z - B*z*(2*U/den)) / (1 + B*z*(c1+c2)/den)
ok = (a > 0) & (a < 110)
stab = np.array([max(np.linalg.eigvals(J3(np.array([(U+av*p)/d0, (U+av*q)/d0, zv]), av)).real) < 0 if o else False
                 for av, p, q, d0, zv, o in zip(a, c1, c2, den, z, ok)])
ax[2].semilogy(np.where(ok & stab, a, np.nan), z, color=C[0], label="stable")
ax[2].semilogy(np.where(ok & ~stab, a, np.nan), z, "--", color=C[0], label="unstable")
ax[2].axvline(FOLD, color="gray", lw=.6, ls=":")
ax[2].set(xlim=(0, 110), xlabel=r"$\alpha$", ylabel="$x_3^*$", title="c  Model B branches"); ax[2].legend()
plt.tight_layout(); save(2)

# Fig 3 conditioning and accuracy
A = sorted(E["accuracy"], key=lambda q: q["d"]); da = [q["d"] for q in A]
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
ax[0].loglog(D, [r["separation"] for r in m3], "o-", color=C[0], label="root separation")
ax[0].loglog(D, [min(r["smin"]) if isinstance(r["smin"], list) else r["smin"] for r in m3], "s-", color=C[1], label=r"$\sigma_{\min}(J)$")
ax[0].set(xlabel=XL, title="a  Separation and singular value"); ax[0].legend()
ax[1].loglog(D, [max(r["cond"]) for r in m3], "o-", color=C[0], label=r"$\kappa_2(J)$")
ax[1].loglog(D, 64*np.sqrt(1/np.array(D)), "k--", lw=.8, label=r"$\propto\mu^{-1/2}$")
ax[1].set(xlabel=XL, title="b  Condition number"); ax[1].legend()
for k, l, m, c in [("err_stop", "error at stopping", "o", C[0]), ("err_best", "error after polishing", "s", C[1]),
                   ("shift", r"shift for $10^{-10}$ change in $\alpha$", "^", C[2])]:
    ax[2].loglog(da, [q[k] for q in A], m+"-", color=c, label=l)
ax[2].set(xlabel=XL, title="c  Relative error", ylim=(1e-18, 1e-3)); ax[2].legend(fontsize=6)
plt.tight_layout(); save(3)

# Fig 4 convergence
O = E["orders"]
fig, ax = plt.subplots(2, 2, figsize=(7.1, 4.6))
for a_, o, lab, ttl in zip(ax.ravel(), O, "abcd", [r"$\mu=1$", r"$\mu=10^{-2}$", r"$\mu=10^{-4}$", r"$\mu=0$ (fold)"]):
    for n, m, c in [("Newton", "o", C[0]), ("Broyden", "s", C[1])]:
        a_.semilogy(range(len(o[n])), o[n], m+"-", color=c, label=n, ms=3)
    a_.set(xlabel="iteration $k$", ylabel=r"$\|x_k-x^*\|_2$", title=f"{lab}  {ttl}"); a_.legend()
plt.tight_layout(); save(4)

# Fig 5 basins
cm = ListedColormap(["#bbbbbb", C[0], C[1], C[2]]); nm = BoundaryNorm([-1.5, -.5, .5, 1.5, 2.5], 4)
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5))
for a_, key, ttl in [(ax[0], "newton1", r"a  Newton, $\mu=1$"), (ax[1], "newton6", r"b  Newton, $\mu=10^{-6}$")]:
    im = a_.imshow(Z[key], origin="lower", extent=[0, 60, 0, 100], aspect="auto", cmap=cm, norm=nm, interpolation="nearest")
    a_.set(title=ttl, xlabel="$x_1=x_2$", ylabel="$x_3$")
cb = fig.colorbar(im, ax=ax[1], ticks=[-1, 0, 1, 2]); cb.ax.set_yticklabels(["none", "$r_1$", "$r_2$", "$r_3$"])
im = ax[2].imshow(Z["deflation1"], origin="lower", extent=[0, 60, 0, 100], aspect="auto",
                  cmap=ListedColormap(["#bbbbbb", "#fee8c8", "#fdbb84", "#e34a33"]), norm=nm if False else BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4), interpolation="nearest")
ax[2].set(title=r"c  Deflation, $\mu=1$", xlabel="$x_1=x_2$", ylabel="$x_3$")
cb = fig.colorbar(im, ax=ax[2], ticks=[0, 1, 2, 3]); cb.set_label("roots found")
plt.tight_layout(); save(5)

# Fig 6 methods
names = ["Newton", "Damped Newton", "Broyden"]
fig, ax = plt.subplots(2, 2, figsize=(7.1, 4.6))
for row, data, mod in [(0, m3, "Model B"), (1, m1, "Model A")]:
    for n, m, c in zip(names, "os^", C):
        ax[row, 0].semilogx(D, [r["methods"][n]["success"] for r in data], m+"-", color=c, label=n)
        ax[row, 1].semilogx(D, [r["methods"][n]["its"] for r in data], m+"-", color=c, label=n)
    ax[row, 0].set(xlabel=XL, ylabel="guesses converging (%)", ylim=(88, 101), title=f"{'ac'[row]}  {mod}, success"); ax[row, 0].legend()
    ax[row, 1].set(xlabel=XL, ylabel="mean iterations", title=f"{'bd'[row]}  {mod}, cost per guess"); ax[row, 1].legend()
plt.tight_layout(); save(6)

# Fig 7 deflation variants
keys = [("p=1,damped", "$p=1$, damped", "o", C[0]), ("p=2,damped", "$p=2$, damped", "s", C[1]),
        ("p=1,full", "$p=1$, full step", "^", C[2]), ("p=2,full", "$p=2$, full step", "D", C[3])]
fig, ax = plt.subplots(2, 2, figsize=(7.1, 4.6))
for row, data, mod in [(0, m3, "Model B"), (1, m1, "Model A")]:
    for col, idx, ttl in [(0, 1, "at least two roots"), (1, 2, "all three roots")]:
        for k, l, m, c in keys:
            ax[row, col].semilogx(D, [r["deflation"][k]["atleast"][idx] for r in data], m+"-", color=c, label=l)
        ax[row, col].set(xlabel=XL, ylabel="guesses (%)", ylim=(-3, 105), title=f"{'abcd'[2*row+col]}  {mod}, {ttl}")
ax[0, 0].legend(); plt.tight_layout(); save(7)

# Fig 8 scalar model of deflation
def scalar_run(x0, delta, p):
    F = lambda x, a: np.array([x[0]*(x[0]-delta)]); J = lambda x, a: np.array([[2*x[0]-delta]])
    r, _ = deflated(F, J, np.array([x0]), 0, [np.array([0.0])], p, False)
    return r is not None and abs(r[0]-delta) < 1e-3*delta+1e-9
import solvers
old = solvers.TOL; fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
v = np.linspace(-.3, 2.3, 300); ax[0].plot(v, 2*v-v**2, color=C[0], label=r"$v\mapsto 2v-v^2$"); ax[0].plot(v, v, "k--", lw=.7)
ax[0].axvspan(0, 2, alpha=.12, color=C[0]); ax[0].set(xlabel="$v_k$", ylabel="$v_{k+1}$", title="a  Leading-order map"); ax[0].legend()
deltas = np.geomspace(1e-3, .3, 40); ratios = np.linspace(-1, 3, 161)
with np.errstate(all="ignore"):
    for a_, p, lab in [(ax[1], 2, "b"), (ax[2], 1, "c")]:
        solvers.TOL = 1e-12
        M = np.array([[scalar_run(q*d, d, p) for q in ratios] for d in deltas])
        a_.pcolormesh(ratios, deltas, M, cmap=ListedColormap(["#bbbbbb", C[0]]), vmin=0, vmax=1, shading="nearest")
        a_.set(yscale="log", xlabel=r"$x_0/\delta$", ylabel=r"separation $\delta$", title=f"{lab}  Converged, $p={p}$")
        if p == 2: a_.axvline(0, color="k", lw=.8, ls=":"); a_.axvline(2, color="k", lw=.8, ls=":")
solvers.TOL = old; plt.tight_layout(); save(8)

# Fig 9 cost to all roots
fig, ax = plt.subplots(2, 2, figsize=(7.1, 4.6))
ck = [("Newton", "o", C[0]), ("Damped Newton", "s", C[1]), ("Broyden", "^", C[2]),
      ("Deflated (damped)", "D", C[3]), ("Deflated (full)", "v", C[4])]
for col, data, mod in [(0, m3, "Model B"), (1, m1, "Model A")]:
    for n, m, c in ck:
        ax[0, col].loglog(D, [r["cost"][n]["median"] for r in data], m+"-", color=c, label=n)
        ax[1, col].semilogx(D, [r["cost"][n]["ok"] for r in data], m+"-", color=c, label=n)
    ax[0, col].set(xlabel=XL, ylabel="median total iterations", title=f"{'ab'[col]}  {mod}, cost")
    ax[1, col].set(xlabel=XL, ylabel="successful trials (%)", ylim=(-3, 105), title=f"{'cd'[col]}  {mod}, completeness")
ax[0, 0].legend(fontsize=6); plt.tight_layout(); save(9)

# Fig 10 certification cost and iteration cap
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.3))
ax[0].semilogx(D, [r["boxes"] for r in m3], "o-", color=C[0], label="Model B")
ax[0].semilogx(D, [r["boxes"] for r in m1], "s-", color=C[1], label="Model A")
ax[0].set(xlabel=XL, ylabel="boxes processed", title="a  Certification cost", yscale="log"); ax[0].legend()
for cap, m, c in [(20, "o", C[0]), (40, "s", C[1]), (100, "^", C[2])]:
    q = sorted([x for x in E["cap"] if x["cap"] == cap], key=lambda x: x["d"])
    ax[1].semilogx([x["d"] for x in q], [x["median"] for x in q], m+"-", color=c, label=f"cap {cap}")
    ax[2].semilogx([x["d"] for x in q], [x["ok"] for x in q], m+"-", color=c, label=f"cap {cap}")
ax[1].set(xlabel=XL, ylabel="median iterations", yscale="log", title="b  Iteration cap, cost"); ax[1].legend()
ax[2].set(xlabel=XL, ylabel="successful trials (%)", ylim=(-3, 105), title="c  Iteration cap, success")
plt.tight_layout(); save(10)
