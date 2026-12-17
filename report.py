"""Regenerate the paper figures and table bodies from the released CSV files."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, RED, TEAL, GOLD, DARK = "#2561a2", "#c54628", "#008277", "#a16b08", "#283848"
C = {"AdamW": DARK, "Split": GOLD, "NS4": BLUE, "NS5": RED, "NS1": TEAL, "SVD": DARK}
STYLE = {"NS1": ":", "NS4": "-", "NS5": "--", "SVD": "-.", "AdamW": "-.", "Split": ":"}
mpl.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#657584", "axes.labelcolor": DARK,
                     "xtick.color": DARK, "ytick.color": DARK, "text.color": DARK,
                     "axes.grid": True, "grid.color": "#e2e8ec", "axes.axisbelow": True,
                     "legend.frameon": False, "legend.fontsize": 8.5, "pdf.fonttype": 42,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "lines.linewidth": 1.6})


def load(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def subset(rows, **fields):
    return [r for r in rows if all(r[k] == str(v) for k, v in fields.items())]


def vals(rows, field):
    return [float(r[field]) for r in rows]


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None},
                bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def table(path, rows):
    path.write_text("".join(" & ".join(row)+r" \\"+"\n" for row in rows), encoding="utf-8")


def fixed(data, out):
    rows = load(data/"fixed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.36), layout="constrained")
    ax, bx = axes
    x = np.linspace(0, 1.21, 300)
    ax.plot(x, x, "--", color="#9da8b2", label="$y=x$")
    ax.plot(x, 3.4445*x-4.775*x**3+2.0315*x**5, color=BLUE, label="$y=p(x)$")
    ax.scatter([1], [.701], color=RED, s=23, zorder=3)
    ax.annotate("(1, 0.701)", (1, .701), (.67, .37), color=RED,
                arrowprops=dict(color=RED, arrowstyle="-"))
    ax.set(xlim=(0, 1.23), ylim=(0, 1.26), xlabel="$x$", ylabel="$y$")
    ax.legend(loc="lower left", bbox_to_anchor=(.10, -.015), ncol=2, columnspacing=1.3)
    for k, col, marker in zip((1, 100, 1000000), (BLUE, RED, TEAL), ("o", "s", "^")):
        sub = [r for r in subset(rows, case="random", m=16, n=16, rank=16, kappa=k) if r["q"]]
        label = "1" if k == 1 else "10^{%d}" % np.log10(k)
        bx.plot(vals(sub, "q"), vals(sub, "rel_err"), marker=marker, ms=4, color=col,
                label=r"$\kappa="+label+"$")
    bx.set(xlabel="$q$", ylabel=r"$\|D_q-P\|_F\,/\,\|P\|_F$", ylim=(-.035, 1.03),
           xticks=[1,2,3,4,5,6,10])
    bx.legend(ncol=3, loc="upper right", handlelength=1.2, columnspacing=.95)
    save(fig, out/"spectrum")
    diag = subset(rows, case="diag")
    table(out/"diag.tex", [[r["method"]]+[f"{float(r[k]):.6f}" for k in
          ("s1", "s2", "abs_err", "norm", "cosine")] for r in diag if r["q"] in ("3","4","5","6")])
    rnd = subset(rows, case="random")
    print("Fixed inputs with E5 < E4:", sum(a < b for a, b in zip(
        vals(subset(rnd,q=5), "rel_err"), vals(subset(rnd,q=4), "rel_err"))), "/ 30")


def bounds(data, out):
    rows = load(data/"bounds.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.32), layout="constrained")
    for ax, metric in zip(axes, ("nuclear","fro")):
        methods = ["SVD"] if metric == "nuclear" else ["NS4", "NS5"]
        for i, method in enumerate(methods):
            sub = subset(rows, metric=metric, method=method)
            xx = sorted(set(int(r["T"]) for r in sub))
            for k, color, tag, marker in [("avg", C[method], method, ["o","^"][i]),
                                           ("bound", TEAL, "Bound", None)]:
                if i and k == "bound":
                    continue
                yy = [mean(vals(subset(sub, T=t), k)) for t in xx]
                ax.plot(xx, yy, color=color, marker=marker, ms=4, label=tag,
                        ls="--" if k == "bound" else "-")
            print(method, metric, "ratio", min(vals(sub,"ratio")), max(vals(sub,"ratio")))
        ax.set(xscale="log", yscale="log", xlabel="$T$",
               ylabel="Mean nuclear norm" if metric == "nuclear" else "Mean Frobenius norm")
        ax.set_xticks(xx, labels=[str(t) for t in xx])
        ax.xaxis.set_minor_locator(mtick.NullLocator())
        ax.legend(loc="upper right", handlelength=2)
    save(fig, out/"bounds")


def matrix(data, out):
    final = load(data/"final.csv")
    methods = ["SVD", "NS1", "NS2", "NS3", "NS4", "NS5", "NS6", "NS10"]
    rows = []
    for m in methods:
        r = subset(final, kappa=30, mode="fixed", method=m)
        match = subset(final, kappa=30, mode="matched", method=m)
        def avg(k):
            return mean(vals(r, k))
        def spread(r):
            a = vals(r, "relative")
            return rf"${mean(a)*1e4:.2f}\pm{stdev(a)*1e4:.2f}$"
        rows.append([m, f'{avg("mean_rel_err"):.3f}', f'{avg("mean_norm"):.2f}',
                     f'{avg("mean_cosine"):.3f}', f'{avg("hit_step"):.1f}',
                     f'{avg("hit_seconds")*1e3:.2f}', spread(r), spread(match)])
    table(out/"length.tex", rows)
    def sci(a):
        x, exponent = f"{a:.2e}".split("e")
        return rf"${x}\times10^{{{int(exponent)}}}$"
    rows = []
    for m in ["SGD", "AdamW", "SVD", "NS1", "NS4", "NS5", "NS10"]:
        row = [m]
        for k in [3, 30, 300]:
            sub = subset(final, kappa=k, mode="tuned", method=m)
            row.extend([sub[0]["eta"], sci(mean(vals(sub,"relative")))])
        rows.append(row)
    table(out/"tuned.tex", rows)
    curves = subset(load(data/"curves.csv"), kappa=30, mode="fixed")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.42), layout="constrained", sharey=True)
    for m in ["SVD", "NS1", "NS4", "NS5"]:
        sub = subset(curves, method=m)
        y = np.mean(np.array(vals(sub, "relative")).reshape(5,257), axis=0)
        t = np.mean(np.array(vals(sub, "seconds")).reshape(5,257), axis=0)*1000
        for ax, x in [(a, np.arange(257)), (b, t)]:
            ax.plot(x, y, color=C[m], ls=STYLE[m], label=m, lw=1.35)
    a.set(xlabel="Outer step", ylabel="$f(W_t)/f(W_0)$", yscale="log", xlim=(0,256))
    b.set(xlabel="Mean elapsed time (ms)", xlim=(0,None))
    for ax in (a,b):
        ax.axhline(1e-3, color="#91a1ac", lw=1, linestyle=(0, (2, 2)), zorder=0)
        ax.legend(loc="upper right", handlelength=2.5)
    save(fig, out/"trajectories")
    print("No hit:", [(r["method"], r["kappa"], r["seed"]) for r in final if not r["hit_step"]])


def language(data, out):
    rows = load(data/"main.csv")+load(data/"control.csv")
    cfg = json.loads((data/"run.json").read_text())["config"]
    last = subset(rows, step=cfg["main_steps"])
    seeds = cfg["seeds"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 2.4), layout="constrained")
    stats, losses = [], {}
    for m, marker in zip(("AdamW", "Split", "NS4", "NS5"), ("o", "^", "s", "D")):
        sub = subset(rows, method=m)
        xx = sorted(set(int(r["step"]) for r in sub))
        ys = [vals(subset(sub, step=step), "eval_loss") for step in xx]
        ax.plot(xx, [mean(y) for y in ys], color=C[m], marker=marker, ms=4, label=m, ls=STYLE[m])
        f = subset(last, method=m)
        losses[m] = [float(subset(f, seed=s)[0]["eval_loss"]) for s in seeds]
        def fmt(k, scale=1., decimals=2):
            v = [x*scale for x in vals(f,k)]
            return rf"${mean(v):.{decimals}f}\pm{stdev(v):.{decimals}f}$"
        stats.append([m, fmt("train_loss", 1, 4), fmt("eval_loss", 1, 4),
                      fmt("seconds"), fmt("tokens_s", .001, 1)])
    table(out/"lm.tex", stats)
    ax.set(xlabel="Outer step", ylabel="Validation loss (nat/char)", xticks=xx)
    ax.legend(loc="upper right", ncol=2, columnspacing=1.1)
    delta = np.subtract(losses["NS5"], losses["NS4"])
    bx.axhline(0, color=DARK, lw=1)
    bx.bar(seeds, delta*1000, color=[RED if d<0 else BLUE for d in delta], width=.6)
    bx.set(xlabel="Paired seed", ylabel=r"$10^3\,(L_5-L_4)$", xticks=seeds)
    save(fig, out/"language")
    probes = [r for r in rows if r["rank"]]
    print("NS5 - NS4:", delta, "mean", mean(delta), "sd", stdev(delta))
    print("Probes", len(probes), "E4", mean(vals(probes,"err4")), "E5", mean(vals(probes,"err5")),
          "E5 < E4", sum(float(r["err5"]) < float(r["err4"]) for r in probes))
    print("Final CE:", losses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=HERE/"results")
    parser.add_argument("--out", type=Path, default=HERE/"generated")
    parser.add_argument("--matrix-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for plot in fixed, bounds, matrix:
        plot(args.data/"matrix", args.out)
    if not args.matrix_only:
        language(args.data/"lm", args.out)


if __name__ == "__main__":
    main()
