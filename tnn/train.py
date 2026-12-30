"""Ternary QAT for the 256 -> H -> 10 MLP.

The training forward pass is exactly the integer model in golden.py:
ternary weights (STE), uint8 inputs, power-of-2 requant (floor), clamp to [0,255].

Hardware-aware knobs (idea 3: co-train model with layout):
  --thresh  ternary zero threshold as multiple of mean|w| (higher -> sparser -> fewer wires)
  --l1      L1 pressure on latent weights (pushes more weights to 0)
  --fanin   max nonzeros per neuron (bounded adder-tree size / routing)
  --share   reward for cross-row sharing: mean squared cosine between distinct
            ternary rows. Rows that agree (or exactly disagree) on many inputs produce
            signed pairs the CSE compiler can share. Cosine, so density isn't rewarded.
  --codebook P --block g
            block-codebook ternary for layer 1: inputs split into blocks of g; in each
            block every row uses +/- one of P shared ternary patterns (sign-invariant
            k-means on latent weights, STE). Each pattern's partial sum is computed once
            and reused by every row that picks it: learned T-MAC-style sharing.
  --share-topk  if >0, each row is only rewarded for its k most similar rows
            (local clusters share; clusters stay diverse). 0 = all pairs.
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


def codebook_quant(w, C, thresh, update=True, iters=2, skip=0.0):
    """Project rows of w onto per-block shared ternary patterns. Returns (q, C).

    w: [H, N] latent weights; C: [B, P, g] latent centroids (B = N // g blocks).
    Each row/block picks the centroid with the largest |cosine| and its sign.
    """
    H, N = w.shape
    B, P, g = C.shape
    X = w.detach().reshape(H, B, g).permute(1, 0, 2)  # [B, H, g]
    with torch.no_grad():
        for _ in range(iters if update else 0):
            Cn = C / (C.norm(dim=-1, keepdim=True) + 1e-8)
            sim = X @ Cn.transpose(1, 2)  # [B, H, P]
            idx = sim.abs().argmax(-1)
            sg = torch.sign(sim.gather(-1, idx[..., None]))[..., 0]
            oh = F.one_hot(idx, P).float() * sg[..., None]  # [B, H, P]
            num = oh.transpose(1, 2) @ X  # [B, P, g]
            cnt = oh.abs().sum(1)[..., None]
            C = torch.where(cnt > 0, num / cnt.clamp(min=1), C)
        Cn = C / (C.norm(dim=-1, keepdim=True) + 1e-8)
        sim = X @ Cn.transpose(1, 2)
        idx = sim.abs().argmax(-1)
        sg = torch.sign(sim.gather(-1, idx[..., None]))  # [B, H, 1]
        delta = thresh * C.abs().mean()
        T = torch.where(C.abs() > delta, torch.sign(C), torch.zeros_like(C))  # ternary patterns
        qb = sg * torch.gather(T, 1, idx[..., None].expand(B, H, g))  # [B, H, g]
        if skip:  # drop whole row-blocks whose latent norm is small (no pattern term at all)
            bn = X.norm(dim=-1, keepdim=True)
            qb = qb * (bn > skip * bn.mean()).float()
        qh = qb.permute(1, 0, 2).reshape(H, N)
    return w + (qh - w).detach(), C  # straight-through to latent weights


class TernaryMLP(nn.Module):
    def __init__(self, hidden, thresh, fanin, n_in=256, therm=0, h_bits=8):
        super().__init__()
        self.therm, self.h_bits = therm, h_bits
        self.hmax = float(2 ** h_bits - 1)
        # Layer-1 bias in units of 2^s1. Learned only for low-bit models: the bit-serial
        # emitter takes raw 8-bit inputs and has no bias term, so 8-bit models keep it at zero.
        self.bias = nn.Parameter(torch.zeros(hidden), requires_grad=bool(therm) or h_bits < 8)
        self.w1 = nn.Parameter(torch.randn(hidden, n_in) * 0.05)
        self.w2 = nn.Parameter(torch.randn(10, hidden) * 0.05)
        self.log2s = nn.Parameter(torch.tensor(2.0 if therm else 8.0))  # requant shift, rounded
        self.temp = nn.Parameter(torch.tensor(-6.0))  # loss-only logit scale (argmax-invariant)
        self.thresh, self.fanin = thresh, fanin
        self.share_topk = 0
        self.C = None  # block codebook for layer 1 (set by enable_codebook)
        self.block_skip = 0.0

    def enable_codebook(self, P, g):
        H, N = self.w1.shape
        assert N % g == 0
        X = self.w1.detach().reshape(H, N // g, g).permute(1, 0, 2)
        pick = torch.randperm(H)[:P] if P <= H else torch.randint(0, H, (P,))
        self.C = X[:, pick, :].clone()  # init from random rows' sub-blocks

    def q1(self, update=True):
        if self.C is None:
            return Ternary.apply(self.w1, self.thresh, self.fanin)
        q, C = codebook_quant(self.w1, self.C, self.thresh, update=update, skip=self.block_skip)
        if update:
            self.C = C
        return q

    def s1(self):
        s = self.log2s
        return torch.clamp(s + (torch.round(s) - s).detach(), min=0)  # shift >= 0

    def b1(self):
        b = self.bias * torch.pow(2.0, self.s1())
        return b + (torch.round(b) - b).detach()  # integer bias, STE

    def forward(self, x):  # x: float tensor holding encoded input codes (golden.encode)
        q1 = self.q1(update=self.training)
        q2 = Ternary.apply(self.w2, self.thresh, self.fanin)
        acc1 = x @ q1.t() + self.b1()
        h = torch.clamp(FloorSTE.apply(acc1 * torch.pow(2.0, -self.s1())), 0, self.hmax)
        return (h @ q2.t()) * torch.exp(self.temp)

    def share_score(self):
        """Mean squared cosine between distinct rows (STE through ternary)."""
        tot = 0.0
        for w in (self.w1, self.w2):
            q = Ternary.apply(w, self.thresh, self.fanin)
            nrm = torch.sqrt((q * q).sum(1, keepdim=True) + 1.0)
            g = (q / nrm) @ (q / nrm).t()
            off = (g - torch.diag(torch.diag(g))) ** 2
            k = min(self.share_topk, q.shape[0] - 1)
            if k:
                tot = tot + off.topk(k, dim=1).values.mean()
            else:
                tot = tot + off.sum() / (q.shape[0] * (q.shape[0] - 1))
        return tot

    def export(self):
        with torch.no_grad():
            return {
                "w1": self.q1(update=False).numpy().astype(np.int8),
                "w2": Ternary.apply(self.w2, self.thresh, self.fanin).numpy().astype(np.int8),
                "s1": np.int64(int(self.s1().item())),
                "b1": self.b1().numpy().astype(np.int64),
                "therm": np.int64(self.therm),
                "h_bits": np.int64(self.h_bits),
            }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--thresh", type=float, default=0.5)
    p.add_argument("--l1", type=float, default=0.0)
    p.add_argument("--fanin", type=int, default=0)
    p.add_argument("--share", type=float, default=0.0)
    p.add_argument("--share-topk", type=int, default=0)
    p.add_argument("--codebook", type=int, default=0, help="patterns per block (0 = off)")
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--res", type=int, default=16, choices=[16, 28], help="input resolution")
    p.add_argument("--therm", type=int, default=0, help="thermometer bits per pixel (0 = raw 8-bit)")
    p.add_argument("--h-bits", type=int, default=8, help="hidden activation bits")
    p.add_argument("--block-skip", type=float, default=0.0,
                   help="zero row-blocks with latent norm < this x mean block norm")
    p.add_argument("--out", default="build/model.npz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--bs", type=int, default=128)
    a = p.parse_args()
    torch.manual_seed(a.seed)

    tx, ty, vx, vy = data.load(a.res)
    enc = golden.encode({"therm": a.therm, "w1": None}, tx)
    X, Y = torch.tensor(enc.astype(np.uint8)), torch.tensor(ty)
    m = TernaryMLP(a.hidden, a.thresh, a.fanin, n_in=enc.shape[1], therm=a.therm, h_bits=a.h_bits)
    m.share_topk = a.share_topk
    if a.codebook:
        m.enable_codebook(a.codebook, a.block)
        m.block_skip = a.block_skip
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(a.epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), a.bs):
            idx = perm[i:i + a.bs]
            loss = F.cross_entropy(m(X[idx].float()), Y[idx])
            if a.l1:
                loss = loss + a.l1 * (m.w1.abs().mean() + m.w2.abs().mean())
            if a.share:
                loss = loss - a.share * m.share_score()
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
