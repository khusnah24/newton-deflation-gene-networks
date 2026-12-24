"""LaTeX tables generated directly from the result files (no hand-typed numbers)."""
import json, numpy as np
R = json.load(open("results.json")); E = json.load(open("extra.json"))
m = {k: sorted([r for r in R["results"] if r["model"] == k], key=lambda r: -r["d"]) for k in (1, 3)}
def mu(d):
    if d >= 1: return f"{d:g}"
    return r"$10^{%d}$" % round(np.log10(d))
def tab(name, spec, head, rows):
    open(name, "w").write("\\begin{tabular}{%s}\\toprule\n%s\\\\\\midrule\n%s\\\\\\bottomrule\n\\end{tabular}\n"
                          % (spec, head, "\\\\\n".join(rows)))
tab("tab_ref.tex", "rrrrrr", r"$\mu$ & $\alpha$ & sep. & $\max\kappa_2$ & boxes & $\lambda_{\max}(r_2)$",
    [f"{mu(r['d'])} & {r['alpha']:.6f} & {r['separation']:.4g} & {max(r['cond']):.3g} & {r['boxes']} & {r['eig'][1]:.4g}" for r in m[3]])
rows = []
for r in m[3]:
    x = r["roots"]
    rows.append(mu(r["d"]) + " & " + " & ".join(f"({a:.3f}, {b:.3f}, {c:.3f})" for a, b, c in x))
tab("tab_roots.tex", "rccc", r"$\mu$ & $r_1$ (stable) & $r_2$ (unstable) & $r_3$ (stable)", rows)
acc = sorted(E["accuracy"], key=lambda q: -q["d"])
def sci(v):
    e = int(np.floor(np.log10(v))); return r"$%.1f\times10^{%d}$" % (v/10**e, e)
tab("tab_acc.tex", "rcccc", r"$\mu$ & residual & error (stop) & error (polished) & shift",
    [f"{mu(q['d'])} & {sci(q['residual'])} & {sci(q['err_stop'])} & {sci(q['err_best'])} & {sci(q['shift'])}" for q in acc])
rows = []
for o in E["orders"][:3]:
    e = o["Newton"]; c = [o["sep"]*e[k+1]/e[k]**2 for k in range(len(e)-1)]
    rows.append(mu(o["d"]) + f" & {o['sep']:.4g} & " + " & ".join(f"{v:.3f}" for v in c[:5]))
tab("tab_const.tex", "rrccccc", r"$\mu$ & $\delta$ & $k{=}0$ & 1 & 2 & 3 & 4", rows)
for k, tag in [(3, "B"), (1, "A")]:
    rows = []
    for r in m[k]:
        q = r["methods"]
        rows.append(mu(r["d"]) + " & " + " & ".join(f"{q[n]['success']:.1f} & {q[n]['its']:.1f}" for n in ["Newton", "Damped Newton", "Broyden"]))
    tab(f"tab_methods{tag}.tex", "rcccccc", r"$\mu$ & N \% & it. & DN \% & it. & B \% & it.", rows)
    rows = []
    for r in m[k]:
        q = r["methods"]["Newton"]["share"]
        rows.append(mu(r["d"]) + " & " + " & ".join(f"{v:.1f}" for v in q))
    tab(f"tab_share{tag}.tex", "rccc", r"$\mu$ & $r_1$ (\%) & $r_2$ (\%) & $r_3$ (\%)", rows)
    rows = []
    for r in m[k]:
        q = r["deflation"]
        rows.append(mu(r["d"]) + " & " + " & ".join(f"{q[n]['atleast'][1]:.0f}/{q[n]['atleast'][2]:.1f}" for n in ["p=1,damped", "p=2,damped", "p=1,full", "p=2,full"]))
    tab(f"tab_defl{tag}.tex", "rcccc", r"$\mu$ & $p{=}1$, d & $p{=}2$, d & $p{=}1$, f & $p{=}2$, f", rows)
    rows = []
    for r in m[k]:
        q = r["cost"]
        rows.append(mu(r["d"]) + " & " + " & ".join(f"{q[n]['median']:.0f} ({q[n]['ok']:.0f})" for n in ["Newton", "Damped Newton", "Broyden", "Deflated (damped)", "Deflated (full)"]))
    tab(f"tab_cost{tag}.tex", "rccccc", r"$\mu$ & N & DN & B & Defl. d & Defl. f", rows)
