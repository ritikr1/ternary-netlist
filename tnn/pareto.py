"""Accuracy vs. hardware cost across training knobs (idea 3: co-training).

Trains every config x seed, compiles each model, and records integer test
accuracy and FA-bit cost (validated vs. Yosys LUTs, r=0.995) for:
  - parallel + cse_bits  (current best architecture)
  - serial   + naive     (low-area baseline)

  python3 pareto.py            # -> build/pareto/results.csv, build/pareto/pareto.png
"""
import argparse
import csv
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import compiler
import data
import golden

CONFIGS = {
    "baseline": [],
    **{f"thresh={t}": ["--thresh", str(t)] for t in (0.7, 0.9, 1.1, 1.3)},
    **{f"l1={v}": ["--l1", str(v)] for v in (0.3, 1, 3)},
    **{f"fanin={k}": ["--fanin", str(k)] for k in (96, 64, 48, 32)},
    **{f"share={v}": ["--share", str(v)] for v in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3)},
    **{f"sharek4={v}": ["--share", str(v), "--share-topk", "4"] for v in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1)},
    "cb8b16+skip=1.0": ["--codebook", "8", "--block", "16", "--block-skip", "1.0"],
    "cb8b16+l1=0.3+skip=0.7": ["--codebook", "8", "--block", "16", "--l1", "0.3", "--block-skip", "0.7"],
    "cb4b16+l1=0.3+skip=0.7": ["--codebook", "4", "--block", "16", "--l1", "0.3", "--block-skip", "0.7"],
    **{f"share={v}+l1=0.3": ["--share", str(v), "--l1", "0.3"] for v in (0.0003, 0.001, 0.003)},
    **{f"sharek4={v}+thresh=0.9": ["--share", str(v), "--share-topk", "4", "--thresh", "0.9"]
       for v in (0.1, 0.3)},
}
FAMILY_ORDER = ["baseline", "thresh", "l1", "fanin", "share", "sharek4", "sharek4+thresh", "share+l1", "codebook"]


def family(name):
    if name == "baseline":
        return name
    if name.startswith("cb"):
        return "codebook"
    keys = [p.split("=")[0] for p in name.split("+")]
    return "+".join(keys)


def hw_cost(model):
    out = {}
    for arch, modes, in_max in (("parallel", ("cse_bits", "block16"), 255), ("serial", ("naive",), 1)):
        out[f"fa_{arch}"] = min(  # best compile mode for this model
            sum(compiler.compile_layer(model[k], md if k == "w1" else modes[0], in_max=in_max)
                .cost_bits(in_max) for k in ("w1", "w2")) for md in modes)
    return out


def run(job, outdir):
    name, args, seed = job
    path = f"{outdir}/{name.replace('=', '').replace('+', '_')}_s{seed}.npz"
    if not os.path.exists(path):
        subprocess.run(["python3", "train.py", *args, "--seed", str(seed), "--out", path],
                       check=True, capture_output=True)
    return name, seed, path


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = dict(zip(FAMILY_ORDER, ["#222222", "#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"]))
    for ax, key, title in ((axes[0], "fa_parallel", "bit-parallel + CSE"),
                           (axes[1], "fa_serial", "bit-serial naive")):
        for fam in FAMILY_ORDER:
            pts = {}
            for r in rows:
                if family(r["config"]) == fam:
                    pts.setdefault(r["config"], []).append((r[key], r["acc"]))
            if not pts:
                continue
            xs = [np.mean([p[0] for p in v]) for v in pts.values()]
            ys = [np.mean([p[1] for p in v]) for v in pts.values()]
            es = [np.std([p[1] for p in v]) for v in pts.values()]
            ax.errorbar(xs, ys, yerr=es, fmt="o", color=colors[fam], label=fam, capsize=3)
        ax.set_xlabel("full-adder bits (lower = smaller chip)")
        ax.set_ylabel("integer test accuracy")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("-j", type=int, default=os.cpu_count())
    p.add_argument("--outdir", default="build/pareto")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    jobs = [(n, args, s) for n, args in CONFIGS.items() for s in range(a.seeds)]
    with ThreadPoolExecutor(a.j) as ex:
        done = list(ex.map(lambda j: run(j, a.outdir), jobs))

    _, _, vx, vy = data.load()
    rows = []
    for name, seed, path in done:
        m = golden.load(path)
        acc = float((golden.predict(m, vx) == vy).mean())
        nz = int((m["w1"] != 0).sum() + (m["w2"] != 0).sum())
        rows.append({"config": name, "seed": seed, "acc": acc, "nonzeros": nz, **hw_cost(m)})

    with open(f"{a.outdir}/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'config':24s} {'acc':>13s} {'nonzeros':>8s} {'FA parallel+cse':>16s} {'FA serial':>10s}")
    for name in CONFIGS:
        rs = [r for r in rows if r["config"] == name]
        acc = np.array([r["acc"] for r in rs])
        print(f"{name:24s} {acc.mean():.4f}±{acc.std():.4f} {np.mean([r['nonzeros'] for r in rs]):8.0f} "
              f"{np.mean([r['fa_parallel'] for r in rs]):16.0f} {np.mean([r['fa_serial'] for r in rs]):10.0f}")
    plot(rows, f"{a.outdir}/pareto.png")
    print(f"wrote {a.outdir}/results.csv and pareto.png")


if __name__ == "__main__":
    main()
