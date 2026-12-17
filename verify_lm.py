"""Offline record checks and optional paired CPU replay with a local corpus."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

from train import BASE, SHA, METHODS, select


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(root):
    if not __debug__:
        raise RuntimeError("Assertions required. Omit -O.")
    meta = json.loads((root/"run.json").read_text())
    cfg = json.loads((BASE/"lm_config.json").read_text())
    assert meta["config"] == cfg and meta["sha256"] == SHA
    tune, main, control = [read(root/f"{stage}.csv") for stage in ("tune", "main", "control")]
    assert cfg["tune_seed"] not in cfg["seeds"]
    rates = select(tune)
    rates["Split"] = rates["AdamW"]
    jobs = {("tune", cfg["tune_seed"], m, lr): [cfg["tune_steps"]]
            for m in METHODS for lr in cfg["rates"]["AdamW" if m == "AdamW" else "Muon"]}
    steps = list(range(cfg["interval"], cfg["main_steps"], cfg["interval"]))+[cfg["main_steps"]]
    for m, lr in rates.items():
        for seed in cfg["seeds"]:
            jobs[("control" if m == "Split" else "main", seed, m, lr)] = steps
    pairs, seen, clock, last = {}, {}, {}, {}
    for stage, rows in zip(("tune","main","control"), (tune, main, control)):
        for r in rows:
            m, seed, step = r["method"], int(r["seed"]), int(r["step"])
            key = (stage, seed, m, float(r["lr"]))
            assert r["stage"] == stage and key in jobs
            seen.setdefault(key, []).append(step)
            hashes = (r["init_sha256"],r["batch_sha256"])
            assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            assert hashes == pairs.setdefault(seed, hashes)
            assert int(r["parameters"]) == 616448
            assert int(r["tokens"]) == step*cfg["batch"]*cfg["model"]["context"]
            t = float(r["seconds"])
            assert math.isfinite(t) and t > clock.get(key, 0)
            clock[key] = t
            assert math.isclose(float(r["tokens_s"])*t, int(r["tokens"]))
            assert all(0 < float(r[k]) < math.inf for k in ("eval_loss","train_loss"))
            if m.startswith("NS"):
                assert 0 < int(r["rank"]) <= cfg["model"]["d"]
                assert all(0 <= float(r[k]) < math.inf for k in ("err4","err5"))
            else:
                assert not (r["rank"] or r["err4"] or r["err5"])
            if stage != "tune" and step == cfg["main_steps"]:
                last[seed, m] = float(r["eval_loss"])
    assert seen == jobs
    assert len(set(h[0] for h in pairs.values())) == len(pairs)
    assert len(set(h[1] for h in pairs.values())) == len(pairs)
    diffs = [last[s,"NS5"]-last[s,"NS4"] for s in cfg["seeds"]]
    print(len(jobs), "runs verified. Selected rates:", rates)
    print("Final paired CE, NS5 minus NS4:", mean(diffs), "+/-", stdev(diffs))
    return cfg, rates, main+control


def replay(cfg, rates, rows, data, seed):
    import torch
    from train import corpus, trial
    if not data.is_file() or seed not in cfg["seeds"]:
        raise ValueError("Choose a released seed and an existing input.txt")
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    dataset = corpus(data)
    for m, lr in rates.items():
        ref = [r for r in rows if int(r["seed"]) == seed and r["method"] == m]
        new = trial(cfg, dataset, m, lr, seed, "control" if m == "Split" else "main")
        for recorded, actual in zip(ref, new, strict=True):
            for k, v in actual.items():
                if k not in {"seconds", "tokens_s"}:
                    assert ("" if v is None else str(v)) == recorded[k], (seed, m, k, v, recorded[k])
        print(seed, m, "exact agreement except for timing", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE/"results/lm")
    parser.add_argument("--replay", type=int, metavar="SEED")
    parser.add_argument("--data", type=Path, default=BASE/"data/input.txt")
    opts = parser.parse_args()
    checked = verify(opts.root)
    if opts.replay is not None:
        replay(*checked, opts.data, opts.replay)
