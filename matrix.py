"""Synthetic matrix experiments in float64. See MATRIX.md for definitions."""
import argparse
import csv
import gzip
import io
import json
from contextlib import contextmanager
from math import sqrt
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from numpy.linalg import norm, svd

ROOT = Path(__file__).resolve().parent


def polar(z):
    """Compact polar factor with the default numerical-rank cutoff of matrix_rank."""
    u, s, vt = svd(z, full_matrices=False)
    rank = np.count_nonzero(s > max(z.shape) * np.finfo(z.dtype).eps * s[0])
    return np.dot(u[:, :rank], vt[:rank]), rank


def ns(z, q, eps):
    """Fifth-order polynomial of Keller Jordan's Muon, evaluated in float64."""
    scale = norm(z) + eps
    if scale == 0:
        return np.zeros_like(z)
    x = z / scale
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for _ in range(q):
        a = np.dot(x, x.T)
        x = 3.4445 * x + np.dot(-4.7750 * a + 2.0315 * np.dot(a, a), x)
    return x.T if tall else x


def transform(z, method, eps):
    if method == "SVD":
        return polar(z)[0]
    if not method.startswith("NS"):
        raise ValueError(method)
    return ns(z, int(method[2:]), eps)


def methods(config):
    return ["SVD"] + [f"NS{q}" for q in config["q"]]


def orthogonal(rng, rows, cols):
    # Canonical QR signs avoid arbitrary column flips across LAPACK builds.
    q, r = np.linalg.qr(rng.standard_normal((rows, cols)), mode="reduced")
    return q * np.where(np.diag(r) < 0, -1., 1.)


def spectrum(rng, m, n, rank, kappa):
    u, v = orthogonal(rng, m, rank), orthogonal(rng, n, rank)
    return np.dot(u * np.geomspace(1., 1. / kappa, rank), v.T)


def problem(config, seed, kappa):
    dims = config["problem"]
    rows, m, n = (dims[k] for k in ("rows", "m", "n"))
    rng = np.random.default_rng(seed)
    a = spectrum(rng, rows, m, m, kappa)
    star = rng.standard_normal((m, n)) / sqrt(m)
    return a, np.dot(a, star), np.zeros_like(star)


def loss(a, b, w):
    residual = np.dot(a, w) - b
    value = 0.5 * np.vdot(residual, residual)
    if not np.isfinite(value):
        raise ArithmeticError("Non-finite objective")
    return value


def grad(a, b, w):
    return np.dot(a.T, np.dot(a, w) - b)


def rescale(direction, target):
    size = norm(direction)
    return direction * (target / size) if size else direction


def direction_stats(direction, p):
    size, ref = norm(direction), norm(p)
    if not np.isfinite(size) or not np.isfinite(ref):
        raise ArithmeticError("Non-finite direction")
    cosine = np.vdot(p, direction) / (ref * size) if ref and size else None
    return {"rel_err": norm(direction - p) / ref if ref else None,
            "norm": size, "cosine": cosine}


@contextmanager
def csv_output(path):
    """Write one header and an arbitrary number of dict records."""
    with path.open("wb") as raw:
        stream = (gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
                  if path.suffix == ".gz" else raw)
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as text:
            writer = None

            def emit(**row):
                nonlocal writer
                if writer is None:
                    writer = csv.DictWriter(text, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            yield emit


def inputs(params):
    yield "diag", None, np.diag([100., 1.]), 2, 100
    for m, n in params["shapes"]:
        yield "zero", None, np.zeros((m, n)), 0, None
        for rank in params["ranks"]:
            for kappa in params["kappas"]:
                # Same pair of frames while varying the singular-value ratio.
                rng = np.random.default_rng(params["seed"])
                yield "random", params["seed"], spectrum(rng, m, n, rank, kappa), rank, kappa


def fixed(config, out):
    with csv_output(out / "fixed.csv") as emit, csv_output(out / "spectra.csv") as record:
        for case, seed, z, rank, kappa in inputs(config["fixed"]):
            p, r = polar(z)
            if rank != r:
                raise ArithmeticError(f"Rank mismatch: {rank} vs {r}")
            s = svd(z, compute_uv=False)
            for method in methods(config):
                d = transform(z, method, config["epsilon"])
                key = dict(case=case, seed=seed, m=z.shape[0], n=z.shape[1], rank=r,
                           kappa=kappa, method=method, q=method[2:] if method != "SVD" else None)
                projection = max(norm(np.dot(d.T, d) - np.dot(p.T, p)), norm(np.dot(d, d.T) - np.dot(p, p.T)))
                s1 = s2 = gain = matched_gain = None
                if case == "diag":
                    s1, s2 = np.diag(d)
                    gain = np.vdot(z, d) - norm(d)**2 / 2
                    matched_gain = np.vdot(z, rescale(d, sqrt(r))) - r / 2
                emit(**key, abs_err=norm(d - p), **direction_stats(d, p),
                     proj_err=projection / sqrt(r) if r else None, s1=s1, s2=s2,
                     gain=gain, matched_gain=matched_gain)
                for i, val in enumerate(svd(d, compute_uv=False)):
                    record(**key, index=i + 1, input_sv=s[i], output_sv=val)


def bound_run(config, seed, kappa, method, beta, budget, record):
    a, b, w = problem(config, seed, kappa)
    d = min(w.shape)
    eta = config["bounds"]["c"] / sqrt(budget)
    smooth, gap = norm(a, ord=2)**2, loss(a, b, w)
    e0 = beta * norm(grad(a, b, w))
    alpha, limit, eps = ((1., sqrt(d), 0.) if method == "SVD"
                         else (0.68, 1.21 * sqrt(d), config["epsilon"]))
    nuclear = method == "SVD" and beta == 0
    key = dict(seed=seed, kappa=kappa, method=method, beta=beta, T=budget, eta=eta,
               metric="nuclear" if nuclear else "fro")
    bound = gap / (alpha * eta * budget) + smooth * eta * limit**2 / (2 * alpha)
    bound += eps + (1 + limit / alpha) * (e0 / budget + beta * smooth * eta * limit) / (1 - beta)
    z, total = np.zeros_like(w), 0.
    for t in range(budget):
        g = grad(a, b, w)
        z = beta * z + (1 - beta) * g
        direction = transform(z, method, config["epsilon"])
        measured = norm(g, ord="nuc" if nuclear else "fro")
        total += measured
        inner = np.vdot(z, direction)
        if norm(direction) > limit + 1e-10 or inner < alpha * (norm(z) - eps) - 1e-10:
            raise ArithmeticError(f"Alignment or size failure: {key}, step {t}")
        record(**key, t=t, loss=loss(a, b, w), grad_norm=measured, err=norm(z - g),
               z_norm=norm(z), d_norm=norm(direction), inner=inner)
        w -= eta * direction
    avg = total / budget
    if not 0 <= avg <= bound + 1e-10:
        raise ArithmeticError(f"Bound check failed: {key}")
    return dict(**key, avg=avg, bound=bound, ratio=avg / bound, L=smooth, gap=gap, e0=e0,
                alpha=alpha, B=limit, eps=eps, final_loss=loss(a, b, w))


def bounds(config, out):
    params = config["bounds"]
    cases = [("SVD", 0.)] + [(m, config["beta"]) for m in params["momentum_methods"]]
    with csv_output(out / "bounds.csv") as emit, csv_output(out / "bound_steps.csv.gz") as record:
        for seed in params["seeds"]:
            for budget in params["budgets"]:
                for method, beta in cases:
                    emit(**bound_run(config, seed, params["kappa"], method, beta, budget, record))


class Solver:
    """Full-gradient updates. Each instance owns its initial point and optimizer state."""
    def __init__(self, config, data, method, eta, matched=False):
        self.a, self.b, w0 = data
        self.w = w0.copy()
        self.z, self.v = np.zeros_like(w0), np.zeros_like(w0)
        self.method, self.eta, self.matched = method, eta, matched
        self.beta, self.eps = config["beta"], config["epsilon"]
        self.adamw = config["optimize"]["adamw"]
        self.t = 0

    def step(self):
        g = grad(self.a, self.b, self.w)
        self.t += 1
        if self.method == "SGD":
            direction = g
        elif self.method == "AdamW":
            p = self.adamw
            b1, b2 = p["beta1"], p["beta2"]
            self.z = b1 * self.z + (1 - b1) * g
            self.v = b2 * self.v + (1 - b2) * g**2
            numerator = self.z / (1 - b1**self.t)
            denominator = np.sqrt(self.v / (1 - b2**self.t)) + p["eps"]
            direction = numerator / denominator + p["decay"] * self.w
        else:
            self.z = self.beta * self.z + (1 - self.beta) * g
            if self.method == "SVD":
                direction, rank = polar(self.z)
            else:
                direction = transform(self.z, self.method, self.eps)
                rank = None
            # A full-rank compact polar factor already has the target norm.
            if self.matched and rank != min(self.w.shape):
                direction = rescale(direction, sqrt(min(self.w.shape)))
        self.w -= self.eta * direction
        return direction


def tune(config, kappa, emit):
    params = config["optimize"]
    chosen = {}
    train = [problem(config, s, kappa) for s in params["tune_seeds"]]
    for method in methods(config) + ["SGD", "AdamW"]:
        candidates = params["lr"].get(method, params["lr"]["Muon"])
        scores = {}
        for eta in candidates:
            values = []
            for seed, data in zip(params["tune_seeds"], train):
                solver = Solver(config, data, method, eta)
                for _ in range(params["steps"]):
                    solver.step()
                relative = loss(data[0], data[1], solver.w) / loss(*data)
                values.append(relative)
                emit(seed=seed, kappa=kappa, method=method, eta=eta, relative=relative)
            scores[eta] = np.mean(values)
        chosen[method] = min(scores, key=lambda x: (scores[x], x))
    return chosen


def timed(config, data, method, eta, matched):
    params = config["optimize"]
    warm = Solver(config, data, method, eta, matched)
    for _ in range(params["warmup"]):
        warm.step()
    solver = Solver(config, data, method, eta, matched)
    times = np.zeros(params["steps"] + 1, dtype=np.int64)
    for t in range(1, len(times)):
        start = perf_counter_ns()
        solver.step()
        times[t] = perf_counter_ns() - start
    return times.cumsum() * 1e-9, solver.w


def evaluate(config, data, seed, kappa, job, timers, final_w, emit, summary, diagnostic):
    mode, method, eta = job
    key = dict(seed=seed, kappa=kappa, mode=mode, method=method, eta=eta)
    # Keep the entire run whose final wall time is the median of the repeats.
    chosen = np.argsort([t[-1] for t in timers])[len(timers) // 2]
    solver = Solver(config, data, method, eta, mode == "matched")
    params = config["optimize"]
    initial = loss(*data)
    stats, hit, seconds = [], None, None
    for step in range(params["steps"] + 1):
        if step:
            direction = solver.step()
            if method not in ("SGD", "AdamW"):
                p, r = polar(solver.z)
                row = direction_stats(direction, p)
                diagnostic(**key, step=step, rank=r, **row)
                stats.append(row)
        value = loss(data[0], data[1], solver.w)
        point = dict(**key, step=step, seconds=timers[chosen][step],
                     loss=value, relative=value / initial)
        emit(**point, **{f"repeat_{i+1}": t[step] for i, t in enumerate(timers)})
        if hit is None and point["relative"] <= params["target"]:
            hit, seconds = step, point["seconds"]
    np.testing.assert_array_equal(solver.w, final_w)
    means = {}
    for field in ("rel_err", "norm", "cosine"):
        values = [row[field] for row in stats if row[field] is not None]
        means["mean_" + field] = np.mean(values) if values else None
    summary(**point, hit_step=hit, hit_seconds=seconds, repeat=chosen + 1, **means)


def optimize(config, out):
    params = config["optimize"]
    rng = np.random.default_rng(params["shuffle_seed"])
    with (csv_output(out / "tuning.csv") as trial,
          csv_output(out / "curves.csv") as emit,
          csv_output(out / "final.csv") as summary,
          csv_output(out / "directions.csv.gz") as diagnostic):
        for kappa in params["kappas"]:
            chosen = tune(config, kappa, trial)
            print(f"kappa={kappa} chosen rates: {chosen}", flush=True)
            jobs = [(mode, m, params["common_lr"]) for mode in ("fixed", "matched")
                    for m in methods(config)]
            jobs += [("tuned", m, eta) for m, eta in chosen.items()]
            for seed in params["seeds"]:
                data = problem(config, seed, kappa)
                times, states = {j: [] for j in jobs}, {}
                for _ in range(params["repeats"]):
                    for index in rng.permutation(len(jobs)):
                        job = jobs[index]
                        mode, method, eta = job
                        clock, w = timed(config, data, method, eta, mode == "matched")
                        if job in states:
                            np.testing.assert_array_equal(states[job], w)
                        states[job] = w
                        times[job].append(clock)
                for job in jobs:
                    evaluate(config, data, seed, kappa, job, times[job], states[job],
                             emit, summary, diagnostic)
                print(f"kappa={kappa} seed={seed} complete", flush=True)


def pilot(config):
    data = problem(config, 0, 30)
    for method in ["SGD", "AdamW", "SVD", "NS4", "NS5", "NS10"]:
        clock, w = timed(config, data, method, 0.02, False)
        if not np.all(np.isfinite(w)):
            raise ArithmeticError(method)
        print(method, round(1e6 * clock[-1] / (len(clock) - 1), 2), "us/step")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = {"fixed": fixed, "bounds": bounds, "optimize": optimize}
    parser.add_argument("task", choices=["pilot", "all", *tasks])
    parser.add_argument("--config", type=Path, default=ROOT / "matrix_config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results/matrix")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print("NumPy", np.__version__)
    if args.task == "pilot":
        pilot(config)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for task, run in tasks.items():
            if args.task in ("all", task):
                print("Running", task, flush=True)
                run(config, args.out)


if __name__ == "__main__":
    main()
