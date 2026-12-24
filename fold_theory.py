"""Lyapunov-Schmidt prediction of the root separation near the fold of Model B."""
import json
from mpmath import mp, mpf, matrix, sqrt, svd_r, diff
from solvers import mpF3, mpJ3, fold_point
mp.dps = 50
a0, x0 = fold_point()
mp.dps = 50
R = json.load(open("results.json"))
# refine the fold at 50 digits
from mpmath import findroot, det
s = findroot(lambda x, y, z, a: mpF3([x, y, z], a) + [det(mpJ3([x, y, z], a))],
             [mpf(float(v)) for v in x0] + [mpf(a0)])
x, a = [s[0], s[1], s[2]], s[3]
U, S, Vt = svd_r(mpJ3(x, a))
v = [Vt[2, i] for i in range(3)]; w = [U[i, 2] for i in range(3)]
av = sum(w[i]*diff(lambda al: mpF3(x, al)[i], a) for i in range(3))
bv = sum(w[i]*diff(lambda h: mpF3([x[j]+h*v[j] for j in range(3)], a)[i], 0, 2) for i in range(3))
C = 2*sqrt(2*abs(av/bv))
print("a =", mp.nstr(av, 8), "b =", mp.nstr(bv, 8), "C =", mp.nstr(C, 8))
rows = []
for r in sorted([r for r in R["results"] if r["model"] == 3], key=lambda r: -r["d"]):
    d = r["d"]; pred = float(C*sqrt(d))
    rows.append((d, r["separation"], pred, abs(pred-r["separation"])/r["separation"]))
    print(rows[-1])
with open("tab_fold.tex", "w") as f:
    f.write("\\begin{tabular}{rrrr}\\toprule\n$\\mu$ & measured $\\delta$ & predicted $\\delta$ & rel. diff.\\\\\\midrule\n")
    for d, m, p, e in rows:
        mu = f"{d:g}" if d >= 1 else f"$10^{{{len(f'{d:.0e}') and int(f'{d:.0e}'.split('e')[1])}}}$"
        f.write(f"{mu} & {m:.4g} & {p:.4g} & {e:.1e}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
