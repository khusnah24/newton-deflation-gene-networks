"""Figures 11-13 and tables for the additional experiments."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "lines.markersize": 4,
                     "lines.linewidth": 1.2, "savefig.dpi": 400, "savefig.bbox": "tight"})
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#000000"]
M = json.load(open("more.json")); B = json.load(open("boxcost.json"))
def title(ax, l, t): ax.set_title(f"$\\bf{{{l}}}$  {t}", loc="left")

# Fig 11: cost against box size
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.1), sharey=True)
for ax, l, d, lab in zip(axs, "abcd", (1.0, 1e-2, 1e-4, 1e-6), (r"$\mu=1$", r"$\mu=10^{-2}$", r"$\mu=10^{-4}$", r"$\mu=10^{-6}$")):
    for name, c, mk in (("Newton", C[0], "o"), ("Deflation", C[1], "s")):
        r = [x for x in B if x["d"] == d and x["method"] == name]
        ax.loglog([x["L"] for x in r], [x["median"] for x in r], marker=mk, color=c, label=name)
        for x in r:
            if x["ok"] < 100: ax.annotate(f"{x['ok']}%", (x["L"], x["median"]), fontsize=5.5, color=c,
                                          xytext=(0, 4 if name == "Newton" or d < 1e-5 else -9), textcoords="offset points", ha="center")
    title(ax, l, lab); ax.set_xlabel("box size $L$")
axs[0].set_ylabel("median total iterations"); axs[0].legend(); axs[0].set_ylim(20, 4e4); plt.savefig("fig11.png"); plt.close()

# Fig 12: coupled chains
fig, axs = plt.subplots(2, 3, figsize=(7.1, 3.8), sharex=True, sharey=True)
for i, s in enumerate(sorted({x["s"] for x in M["chain"]}, reverse=True)):
    for j, b in enumerate((1000, 5000, 20000)):
        ax = axs[i, j]
        for name, c, mk in (("Newton", C[0], "o"), ("Deflation", C[1], "s")):
            r = [x for x in M["chain"] if x["s"] == s and x["method"] == name]
            ax.plot([x["k"] for x in r], [x["frac"][j] for x in r], marker=mk, color=c, label=name)
        title(ax, "abcdef"[3*i+j], f"$s={s:.2f}$, {b} it."); ax.set_xticks([1, 2, 3, 4, 5]); ax.set_ylim(0, 105)
    axs[i, 0].set_ylabel("roots found (%)")
for ax in axs[1]: ax.set_xlabel("number of units $k$ ($3^k$ roots)")
axs[0, 0].legend(); plt.tight_layout(); plt.savefig("fig12.png"); plt.close()

# Fig 13: shift and perturbed parameters
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.3))
ds = (1.0, 1e-2, 1e-4, 1e-6); labs = [r"$10^0$", r"$10^{-2}$", r"$10^{-4}$", r"$10^{-6}$"]
for ax, l, key, t in ((axs[0], "a", "two", "at least two roots"), (axs[1], "b", "three", "all three roots")):
    for i, (d, lab) in enumerate(zip(ds, labs)):
        r = [x for x in M["shift"] if x["d"] == d]
        ax.plot(range(len(r)), [x[key] for x in r], marker="osD^"[i], color=C[i], label=r"$\mu=$"+lab)
    ax.set_xticks(range(5), ["0", "0.01", "0.1", "1", "10"]); ax.set_xlabel(r"shift $\sigma$"); ax.set_ylim(-3, 103); title(ax, l, t)
axs[0].set_ylabel("guesses (%)"); axs[1].legend(loc="upper right", fontsize=6)
ax = axs[2]; keys = [("newton", "Newton"), ("broyden", "Broyden"), ("defl2", "Defl.\n$p=1$,d\n$\\geq2$"), ("defl3", "Defl.\n$p=2$,f\nall 3")]
rng = np.random.default_rng(0)
for d, c, off, lab in (("1.0", C[0], -.15, r"$\mu=1$"), ("0.0001", C[1], .15, r"$\mu=10^{-4}$")):
    for i, (k, _) in enumerate(keys):
        v = [r["d"][d][k] for r in M["perturbed"]]
        ax.plot(i+off+rng.uniform(-.06, .06, len(v)), v, ".", color=c, ms=3, label=lab if i == 0 else None)
ax.set_xticks(range(4), [k[1] for k in keys], fontsize=6.5); ax.set_ylim(-3, 103); title(ax, "c", "20 perturbed models"); ax.legend(loc="lower left")
plt.tight_layout(); plt.savefig("fig13.png"); plt.close()

def tab(name, head, rows):
    with open(name, "w") as f:
        f.write("\\begin{tabular}{" + "r"*len(head) + "}\\toprule\n" + " & ".join(head) + "\\\\\\midrule\n")
        for r in rows: f.write(" & ".join(r) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
def mu(d): return "1" if d == 1 else f"$10^{{{int(round(np.log10(d)))}}}$"
def med(x): return f"{x['median']:.0f}" + ("" if x["ok"] == 100 else f" ({x['ok']}\\%)")
rows = []
for L in (10, 30, 100, 300, 1000, 3000):
    row = [str(L)]
    for d in (1.0, 1e-2, 1e-4, 1e-6):
        for n in ("Newton", "Deflation"):
            row.append(med(next(x for x in B if x["L"] == L and x["d"] == d and x["method"] == n)))
    rows.append(row)
with open("tab_box.tex", "w") as f:
    f.write("\\begin{tabular}{r*{8}{r}}\\toprule\n & \\multicolumn{2}{c}{$\\mu=1$} & \\multicolumn{2}{c}{$\\mu=10^{-2}$} & \\multicolumn{2}{c}{$\\mu=10^{-4}$} & \\multicolumn{2}{c}{$\\mu=10^{-6}$}\\\\\n$L$" + " & N & D"*4 + "\\\\\\midrule\n")
    for r in rows: f.write(" & ".join(r) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
rows = []
for x in M["chain"]:
    rows.append([f"{x['s']:.2f}", str(x["k"]), str(x["nroots"]), x["method"]] + [f"{v:.1f}" for v in x["frac"]] +
                [f"{x['ok']:.0f}", "--" if x["median"] is None else f"{x['median']:.0f}"])
tab("tab_chain.tex", ["$s$", "$k$", "roots", "method", "$10^3$", "$5{\\times}10^3$", "$2{\\times}10^4$", "ok \\%", "median"], rows)
