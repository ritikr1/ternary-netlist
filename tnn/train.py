"""Ternary QAT for the 256 -> H -> 10 MLP.

The training forward pass is exactly the integer model in golden.py:
ternary weights (STE), uint8 inputs, power-of-2 requant (floor), clamp to [0,255].

Hardware-aware knobs (idea 3: co-train model with layout):
  --thresh  ternary zero threshold as multiple of mean|w| (higher -> sparser -> fewer wires)
  --l1      L1 pressure on latent weights (pushes more weights to 0)
  --fanin   max nonzeros per neuron (bounded adder-tree size / routing)
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data
import golden


class Ternary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, thresh, fanin):
        delta = thresh * w.abs().mean()
        q = torch.where(w.abs() > delta, torch.sign(w), torch.zeros_like(w))
        if fanin:
            keep = torch.zeros_like(w)
            keep.scatter_(1, w.abs().topk(min(fanin, w.shape[1]), dim=1).indices, 1.0)
            q = q * keep
        return q

    @staticmethod
    def backward(ctx, g):
        return g, None, None  # straight-through


class FloorSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.floor(x)

    @staticmethod
    def backward(ctx, g):
        return g


class TernaryMLP(nn.Module):
    def __init__(self, hidden, thresh, fanin):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(hidden, 256) * 0.05)
        self.w2 = nn.Parameter(torch.randn(10, hidden) * 0.05)
        self.log2s = nn.Parameter(torch.tensor(8.0))  # requant shift, rounded in forward
        self.temp = nn.Parameter(torch.tensor(-6.0))  # loss-only logit scale (argmax-invariant)
        self.thresh, self.fanin = thresh, fanin

    def s1(self):
        s = self.log2s
        return s + (torch.round(s) - s).detach()

    def forward(self, x):  # x: float tensor holding uint8 values
        q1 = Ternary.apply(self.w1, self.thresh, self.fanin)
        q2 = Ternary.apply(self.w2, self.thresh, self.fanin)
        acc1 = x @ q1.t()
        h = torch.clamp(FloorSTE.apply(acc1 * torch.pow(2.0, -self.s1())), 0, 255)
        return (h @ q2.t()) * torch.exp(self.temp)

    def export(self):
        with torch.no_grad():
            return {
                "w1": Ternary.apply(self.w1, self.thresh, self.fanin).numpy().astype(np.int8),
                "w2": Ternary.apply(self.w2, self.thresh, self.fanin).numpy().astype(np.int8),
                "s1": np.int64(int(torch.round(self.log2s).item())),
            }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--thresh", type=float, default=0.5)
    p.add_argument("--l1", type=float, default=0.0)
    p.add_argument("--fanin", type=int, default=0)
    p.add_argument("--out", default="build/model.npz")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    tx, ty, vx, vy = data.load()
    X, Y = torch.tensor(tx, dtype=torch.float32), torch.tensor(ty)
    m = TernaryMLP(a.hidden, a.thresh, a.fanin)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(a.epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(m(X[idx]), Y[idx])
            if a.l1:
                loss = loss + a.l1 * (m.w1.abs().mean() + m.w2.abs().mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        mdl = m.export()
        acc = (golden.predict(mdl, vx) == vy).mean()
        print(f"epoch {ep:2d} loss {loss.item():.3f} int-test-acc {acc:.4f} s1={int(mdl['s1'])}")

    mdl = m.export()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, **mdl)
    nz1, nz2 = int((mdl["w1"] != 0).sum()), int((mdl["w2"] != 0).sum())
    print(f"saved {a.out}: integer test acc {(golden.predict(mdl, vx) == vy).mean():.4f}, "
          f"nonzeros {nz1}+{nz2} ({(nz1 + nz2) / (mdl['w1'].size + mdl['w2'].size):.1%})")


if __name__ == "__main__":
    main()
