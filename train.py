"""Paired, single-device character Transformer experiments, including LR selection."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from urllib.request import urlopen

import torch
from torch import nn
import torch.nn.functional as F

URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
       "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt")
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
BASE = Path(__file__).resolve().parent
METHODS = ("AdamW", "NS4", "NS5")


def corpus(path):
    if not path.exists():
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Unexpected download")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Incorrect input.txt hash")
    text = raw.decode("ascii")
    n = len(text)
    vocab = {ch: i for i, ch in enumerate(sorted(set(text[:9*n//10])))}
    data = torch.tensor([vocab[ch] for ch in text], dtype=torch.long)
    return len(vocab), (data[:9*n//10], data[9*n//10:19*n//20], data[19*n//20:])


def ns(z, steps):
    tall = z.size(0) > z.size(1)
    x = z.T if tall else z
    x = x / (torch.linalg.vector_norm(x) + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = 3.4445*x + ((2.0315*gram) @ gram - 4.775*gram) @ x
    return x.T if tall else x


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp_norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d, bias=False), nn.GELU(),
                                 nn.Linear(4*d, d, bias=False))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (a.view(b, t, self.heads, d//self.heads).transpose(1, 2)
                   for a in self.qkv(self.attn_norm(x)).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.mlp_norm(x))


class Model(nn.Module):
    def __init__(self, vocab, context, d, heads, layers):
        super().__init__()
        self.token = nn.Embedding(vocab, d)
        self.position = nn.Parameter(torch.empty(context, d))
        self.blocks = nn.Sequential(*(Block(d, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, x):
        h = self.token(x) + self.position[:x.size(1)]
        return self.head(self.norm(self.blocks(h)))

    def groups(self):
        hidden = [p for p in self.blocks.parameters() if p.ndim == 2]
        ids = {id(p) for p in hidden}
        return hidden, [p for p in self.parameters() if id(p) not in ids]


class Update:
    def __init__(self, model, method, lr, cfg):
        self.weights, aux = model.groups()
        self.q = 0 if method in ("AdamW", "Split") else int(method[2:])
        self.lr, self.beta, self.wd = lr, cfg["beta"], cfg["decay"]
        self.buffers = [torch.zeros_like(p) for p in self.weights] if self.q else []
        groups = aux if self.q else model.parameters()
        if method == "Split":
            groups = [{"params": self.weights, "lr": lr},
                      {"params": aux, "lr": cfg["aux_lr"]}]
        self.adam = torch.optim.AdamW(
            groups,
            lr=cfg["aux_lr"] if self.q else lr,
            weight_decay=self.wd, betas=tuple(cfg["betas"]), eps=1e-8, foreach=False)

    @torch.no_grad()
    def step(self):
        self.adam.step()
        for p, m in zip(self.weights, self.buffers):
            g = p.grad
            m.lerp_(g, 1-self.beta)
            z = torch.lerp(g, m, self.beta)
            u = ns(z, self.q)
            scale = math.sqrt(max(1, p.size(0)/p.size(1)))
            p.mul_(1-self.lr*self.wd).add_(u, alpha=-self.lr*scale)


@torch.no_grad()
def probe(update):
    """Compare both q on exactly the same pre-update QKV input, outside timing."""
    if not update.q:
        return {"err4": None, "err5": None, "rank": None}
    g, m = update.weights[0].grad, update.buffers[0]
    z = torch.lerp(g, m, update.beta)
    u, s, vh = torch.linalg.svd(z.cpu().double(), full_matrices=False)
    r = int((s > max(z.shape)*torch.finfo(s.dtype).eps*s[0]).sum())
    p = u[:, :r] @ vh[:r]
    def error(q):
        return float(torch.linalg.norm(ns(z, q).cpu().double()-p))/math.sqrt(r) if r else None
    return {"err4": error(4), "err5": error(5), "rank": r}


def batches(n, seed, steps, batch, context):
    rng = torch.Generator().manual_seed(100000 + seed)
    return torch.randint(n-context, (steps, batch), generator=rng)


def loss(model, tokens):
    logits = model(tokens[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))


@torch.no_grad()
def evaluate(model, data, context, device):
    # Contiguous blocks reset context. Every target but the trailing fragment
    # is evaluated once. Neighbouring blocks share just the boundary input.
    windows = data.unfold(0, context+1, context)
    return sum(float(loss(model, t.to(device))) * len(t) for t in windows.split(32))/len(windows)


def digest(ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def trial(cfg, dataset, method, lr, seed, stage, device="cpu"):
    vocab, (train, tune, valid) = dataset
    steps = cfg["main_steps" if stage == "control" else stage+"_steps"]
    torch.manual_seed(seed)
    model = Model(vocab, **cfg["model"])
    size = sum(p.numel() for p in model.parameters())
    init = digest(model.parameters())
    model.to(device)
    update = Update(model, method, lr, cfg)
    t, b = cfg["model"]["context"], cfg["batch"]
    starts = batches(len(train), seed, steps, b, t)
    order = digest([starts])
    offsets = torch.arange(t+1)
    elapsed, accum, prev = 0., 0., 0
    rows = []
    def sync():
        if device == "mps":
            torch.mps.synchronize()
    for i in range(1, steps+1):
        sync()
        start = perf_counter()
        batch = train[starts[i-1, :, None]+offsets].to(device)
        model.zero_grad(set_to_none=True)
        ce = loss(model, batch)
        ce.backward()
        update.step()
        sync()
        elapsed += perf_counter()-start
        accum += float(ce.detach())
        if i == steps or (stage in ("main", "control") and i % cfg["interval"] == 0) or (
                stage == "pilot" and i == 5):
            score = (evaluate(model, tune if stage == "tune" else valid, t, device)
                     if stage != "pilot" else None)
            if not math.isfinite(accum) or (score is not None and not math.isfinite(score)):
                raise ArithmeticError((stage, method, lr, seed, i))
            rows.append(dict(stage=stage, method=method, lr=lr, seed=seed, step=i,
                             tokens=i*b*t, train_loss=accum/(i-prev), eval_loss=score,
                             seconds=elapsed, tokens_s=i*b*t/elapsed, parameters=size,
                             init_sha256=init, batch_sha256=order, **probe(update)))
            accum, prev = 0., i
    return rows


def write(path, rows):
    with path.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def select(rows):
    def best(methods):
        values = {}
        for r in rows:
            if r["method"] in methods:
                values.setdefault(float(r["lr"]), []).append(float(r["eval_loss"]))
        return min(values, key=lambda a: (sum(values[a])/len(values[a]), a))
    mu = best(METHODS[1:])
    return {"AdamW": best(["AdamW"]), "NS4": mu, "NS5": mu}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fetch", "pilot", "run", "control"])
    parser.add_argument("--data", type=Path, default=BASE/"data/input.txt")
    parser.add_argument("--out", type=Path, default=BASE/"runs/lm")
    parser.add_argument("--config", type=Path, default=BASE/"lm_config.json")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(args.threads or cfg["threads"])
    torch.use_deterministic_algorithms(True)
    dataset = corpus(args.data)
    print(torch.__version__, args.device, torch.get_num_threads(), dataset[0],
          [len(s) for s in dataset[1]], flush=True)
    if args.stage == "fetch":
        return
    if args.stage == "pilot":
        for m in METHODS:
            rows = trial(cfg, dataset, m, 0.003 if m == "AdamW" else 0.02,
                         7, "pilot", args.device)
            a, r = rows
            if sys.platform != "win32":
                import resource
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            else:
                rss = None
            print(m, r["parameters"], "tokens/s after warmup",
                  (r["tokens"]-a["tokens"])/(r["seconds"]-a["seconds"]),
                  "maxrss", rss, flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(config=cfg, torch=str(torch.__version__), device=args.device,
                threads=torch.get_num_threads(), sha256=SHA)
    metadata = args.out/"run.json"
    if metadata.exists() and json.loads(metadata.read_text()) != meta:
        raise RuntimeError("Run settings differ. Choose a new --out directory.")
    metadata.write_text(json.dumps(meta, indent=2)+"\n")
    def run(stage, jobs):
        path = args.out/(stage+".csv")
        if path.exists():
            with path.open() as f:
                rows = list(csv.DictReader(f))
        else:
            rows = []
        for seed, m, lr in jobs:
            if any(int(r["seed"]) == seed and r["method"] == m and float(r["lr"]) == lr
                   and int(r["step"]) == cfg["main_steps" if stage == "control" else stage+"_steps"] for r in rows):
                continue
            rows.extend(trial(cfg, dataset, m, lr, seed, stage, args.device))
            write(path, rows)
            print(stage, seed, m, lr, rows[-1]["eval_loss"], rows[-1]["seconds"], flush=True)
        return rows
    # Short selection runs have their own seed and held-out segment.
    tune = run("tune", [(cfg["tune_seed"], m, lr) for m in METHODS
                        for lr in cfg["rates"]["AdamW" if m == "AdamW" else "Muon"]])
    lr = select(tune)
    if args.stage == "control":
        run("control", [(s, "Split", lr["AdamW"]) for s in cfg["seeds"]])
        return
    # Rotate order to reduce bias from device temperature.
    run("main", [(s, m, lr[m]) for i, s in enumerate(cfg["seeds"])
                 for m in METHODS[i%3:]+METHODS[:i%3]])


if __name__ == "__main__":
    main()
