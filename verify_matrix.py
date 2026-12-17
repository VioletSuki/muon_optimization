"""Validate the bundled CSVs without rerunning any optimizer. Uses only the standard library."""
import argparse
import csv
import gzip
import json
from itertools import groupby, product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def check(ok, detail):
    if not ok:
        raise ValueError(f"Inconsistent data: {detail}")


def near(x, y, tol=1e-11):
    check(isclose(x, y, rel_tol=tol, abs_tol=tol), (x, y))


def rows(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            check(None not in row and None not in row.values(), (path.name, i))
            for k, value in row.items():
                if not value:
                    row[k] = None
                elif k not in ("case", "mode", "method", "metric"):
                    row[k] = int(value) if k in ("m", "n", "rank", "index", "q", "T", "t", "step",
                                                  "seed", "hit_step", "repeat") else float(value)
                    check(isfinite(row[k]), (path.name, i, k))
            yield row


def groups(path, fields, expected, size):
    missing = set(expected)
    for key, group in groupby(rows(path), lambda r: tuple(r[k] for k in fields.split())):
        check(key in missing, (path.name, "duplicate or unexpected group", key))
        missing.remove(key)
        data = list(group)
        check(len(data) == size(key), (path.name, key, len(data)))
        yield key, data
    check(not missing, (path.name, "missing", missing))


def unique(path, fields, expected):
    return {k: r[0] for k, r in groups(path, fields, expected, lambda _: 1)}


def fixed(root, cfg, methods):
    c = cfg["fixed"]
    inputs = [("diag", None, 2, 2, 2, 100)]
    for m, n in c["shapes"]:
        inputs.append(("zero", None, m, n, 0, None))
        inputs.extend(("random", c["seed"], m, n, r, k) for r, k in product(c["ranks"], c["kappas"]))
    cases = [(*z, method, None if method == "SVD" else int(method[2:]))
             for z, method in product(inputs, methods)]
    fields = "case seed m n rank kappa method q"
    data = unique(root / "fixed.csv", fields, cases)
    for key, spectrum in groups(root / "spectra.csv", fields, cases, lambda k: min(k[2:4])):
        case, _, _, _, rank, kappa, _, q = key
        r = data[key]
        s = [kappa**(-i/max(1, rank-1)) for i in range(rank)]
        if case == "diag":
            s = [100., 1.]
        scale = sqrt(sum(v*v for v in s)) + cfg["epsilon"]
        x = [v/scale for v in s] if q else [1.] * rank
        for _ in range(q or 0):
            x = [3.4445*v - 4.775*v**3 + 2.0315*v**5 for v in x]
        out = sorted(x, reverse=True)
        for i, z in enumerate(spectrum):
            check(z["index"] == i + 1, key)
            near(z["input_sv"], s[i] if i < rank else 0)
            near(z["output_sv"], out[i] if i < rank else 0, 1e-8)
        size = sqrt(sum(v*v for v in x))
        near(r["norm"], size, 1e-8)
        near(r["abs_err"], sqrt(sum((v-1)**2 for v in x)), 1e-8)
        if rank:
            near(r["cosine"], sum(x)/(size*sqrt(rank)), 1e-8)
            near(r["rel_err"], r["abs_err"]/sqrt(rank))
            near(r["proj_err"], sqrt(sum((v*v-1)**2 for v in x)/rank), 1e-8)
        else:
            check(all(r[k] is None for k in ["cosine", "rel_err", "proj_err"]), key)
        if case == "diag":
            near(r["s1"], x[0])
            near(r["s2"], x[1])
            inner = 100*x[0] + x[1]
            near(r["gain"], inner - size**2/2)
            near(r["matched_gain"], sqrt(2)*inner/size - 1)
    print(f"{len(data)} fixed inputs × methods verified")


def bounds(root, cfg, d):
    c = cfg["bounds"]
    cases = [("SVD", 0)] + [(m, cfg["beta"]) for m in c["momentum_methods"]]
    jobs = [(s, c["kappa"], m, b, t) for s, (m, b), t in product(c["seeds"], cases, c["budgets"])]
    fields = "seed kappa method beta T"
    data = unique(root / "bounds.csv", fields, jobs)
    initial = {}
    for key, path in groups(root / "bound_steps.csv.gz", fields, jobs, lambda k: k[-1]):
        seed, _, method, beta, t = key
        r = data[key]
        metric = "nuclear" if beta == 0 and method == "SVD" else "fro"
        eta, gap = c["c"]/sqrt(t), path[0]["loss"]
        a, limit, eps = (1, sqrt(d), 0) if method == "SVD" else (0.68, 1.21*sqrt(d), cfg["epsilon"])
        e0 = beta * path[0]["grad_norm"]
        bound = eps + gap/(a*eta*t) + eta*limit**2/(2*a)
        bound += (1 + limit/a) * (e0/t + beta*eta*limit) / (1-beta)
        avg = mean(p["grad_norm"] for p in path)
        near(gap, initial.setdefault(seed, gap))
        for name, value in dict(L=1, gap=gap, e0=e0, alpha=a, B=limit, eps=eps, eta=eta,
                                bound=bound, avg=avg, ratio=avg/bound).items():
            near(r[name], value)
        check(r["metric"] == metric and 0 <= avg <= bound + 1e-10, key)
        near(path[0]["err"], e0)
        for i, p in enumerate(path):
            near(p["eta"], eta)
            check(p["metric"] == metric and p["t"] == i, (key, i))
            check(min(p[k] for k in ("z_norm", "d_norm", "err", "grad_norm", "loss")) >= 0, (key, i))
            check(p["d_norm"] <= limit+1e-10 and p["inner"] >= a*(p["z_norm"]-eps)-1e-10, (key, i))
            if metric == "nuclear":
                near(p["grad_norm"], p["inner"])
            if i:
                prev = path[i-1]
                check(p["err"] <= beta*(prev["err"]+eta*prev["d_norm"])+1e-10, (key, i))
            lower = p["inner"] - p["err"]*p["d_norm"]
            nxt = path[i+1]["loss"] if i+1 < t else r["final_loss"]
            check(0 <= nxt <= p["loss"] - eta*lower + (eta*p["d_norm"])**2/2 + 1e-10, (key, i))
    print(f"{len(jobs)} bound checks verified")


def optimize(root, cfg, d, methods):
    c = cfg["optimize"]
    rates = {m: c["lr"].get(m, c["lr"]["Muon"]) for m in methods+["SGD", "AdamW"]}
    check(len(set(map(len, rates.values()))) == 1, "unequal number of rates")
    check(set(c["seeds"]).isdisjoint(c["tune_seeds"]), "overlapping seeds")
    trials = [(s, k, m, eta) for s, k, m in product(c["tune_seeds"], c["kappas"], rates) for eta in rates[m]]
    scores = unique(root / "tuning.csv", "seed kappa method eta", trials)
    check(all(v["relative"] >= 0 for v in scores.values()), "negative tuning objective")
    jobs = []
    for seed, k in product(c["seeds"], c["kappas"]):
        for m, grid in rates.items():
            def score(eta):
                return mean(scores[s, k, m, eta]["relative"] for s in c["tune_seeds"]), eta
            jobs.append((seed, k, "tuned", m, min(grid, key=score)))
            if m in methods:
                jobs.extend((seed, k, mode, m, c["common_lr"]) for mode in ["fixed", "matched"])
    fields = "seed kappa mode method eta"
    final = unique(root / "final.csv", fields, jobs)
    reps = [f"repeat_{i+1}" for i in range(c["repeats"])]
    initial, exact, misses = {}, {}, []
    for key, path in groups(root / "curves.csv", fields, jobs, lambda _: c["steps"]+1):
        s, k, mode, method, _ = key
        r = final[key]
        chosen = f"repeat_{int(r['repeat'])}"
        near(median(path[-1][rep] for rep in reps), r["seconds"])
        gap = initial.setdefault((s, k), path[0]["loss"])
        hit = None
        for t, p in enumerate(path):
            check(p["step"] == t and p["loss"] >= 0 and p["seconds"] == p[chosen], (key, t))
            near(p["relative"], p["loss"]/gap)
            for rep in reps:
                check(p[rep] >= path[t-1][rep] if t else p[rep] == 0, (key, t, rep))
            if hit is None and p["relative"] <= c["target"]:
                hit = t
        for col in ("step", "seconds", "loss", "relative"):
            check(path[-1][col] == r[col], (key, col))
        check(hit == r["hit_step"] and r["hit_seconds"] == (path[hit]["seconds"] if hit is not None else None), key)
        if hit is None:
            misses.append(key)
        if method == "SVD" and mode != "tuned":
            losses = [p["loss"] for p in path]
            check(exact.setdefault((s, k), losses) == losses, key)
    muon = [j for j in jobs if j[3] in methods]
    for key, path in groups(root / "directions.csv.gz", fields, muon, lambda _: c["steps"]):
        for i, p in enumerate(path, 1):
            check(p["step"] == i and p["rank"] == d and abs(p["cosine"]) <= 1+1e-12, (key, i))
            near(p["rel_err"]**2, 1 + p["norm"]**2/d - 2*p["cosine"]*p["norm"]/sqrt(d))
            if key[2] == "matched" or key[3] == "SVD":
                near(p["norm"], sqrt(d))
            if key[3] == "SVD":
                near(p["rel_err"], 0)
        for name in ["rel_err", "norm", "cosine"]:
            near(final[key]["mean_"+name], mean(p[name] for p in path))
    print(f"{len(scores)} tuning trials and {len(jobs)} evaluation runs verified")
    print("Target missed:", misses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "results/matrix")
    root = parser.parse_args().root
    cfg = json.loads((HERE / "matrix_config.json").read_text(encoding="utf-8"))
    d = min(cfg["problem"]["m"], cfg["problem"]["n"])
    methods = ["SVD"] + [f"NS{q}" for q in cfg["q"]]
    fixed(root, cfg, methods)
    bounds(root, cfg, d)
    optimize(root, cfg, d, methods)
