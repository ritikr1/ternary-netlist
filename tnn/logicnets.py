"""LogicNets-style baseline (Umuroglu et al., FPL 2020), re-implemented on our 16x16 MNIST.

Each neuron has a small fixed random fan-in F and b-bit quantized inputs/outputs, so the
whole neuron (weights + BN + activation quantizer) is a truth table with F*b input bits.
Hardware is those truth tables as LUT logic: no adders at all.

  train  : sparse MLP, fixed random masks, BN, uniform activation quant (STE)
  tables : enumerate every neuron's 2^(F*b) inputs -> output code
  golden : truth-table inference (this IS the hardware function)
  verilog: one case-statement per neuron, 1-cycle registered I/O, same ports as tnn_top
  sim    : Icarus, bit-exact vs golden.  synth: Yosys xc7 LUTs.

  python3 logicnets.py --layers 256,128,128,10 --fanin 6 --bits 2 --name ln_a
"""
import argparse
import os
import re
import subprocess

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


class QAct(nn.Module):
    """Uniform b-bit quantizer. Hidden: ReLU-like [0, a]. Output: signed [-a, a]. Emits codes."""

    def __init__(self, bits, signed):
        super().__init__()
        self.L, self.signed = 2 ** bits - 1, signed
        self.log_a = nn.Parameter(torch.tensor(0.0))

    def code(self, x):
        a = torch.exp(self.log_a)
        u = (torch.clamp(x / a, -1, 1) + 1) / 2 if self.signed else torch.clamp(x / a, 0, 1)
        return RoundSTE.apply(u * self.L)  # integer code in [0, L]


class LNLayer(nn.Module):
    def __init__(self, n_in, n_out, fanin, in_bits, out_bits, signed, gen):
        super().__init__()
        idx = torch.stack([torch.randperm(n_in, generator=gen)[:fanin] for _ in range(n_out)])
        self.register_buffer("idx", idx)  # [n_out, F] fixed random connectivity
        self.w = nn.Parameter(torch.randn(n_out, fanin) / fanin ** 0.5)
        self.b = nn.Parameter(torch.zeros(n_out))
        self.bn = nn.BatchNorm1d(n_out)
        self.q = QAct(out_bits, signed)
        self.Lin = 2 ** in_bits - 1
        self.in_bits, self.out_bits = in_bits, out_bits

    def pre(self, codes_in):  # codes_in: [B, n_in] integer codes
        v = codes_in[:, self.idx] / self.Lin  # [B, n_out, F]
        return self.bn((v * self.w).sum(-1) + self.b)

    def forward(self, codes_in):
        return self.q.code(self.pre(codes_in))

    @torch.no_grad()
    def truth_table(self):
        """[n_out, 2^(F*in_bits)] output codes. Input index = sum_i code_i << (in_bits*i)."""
        Fi, bi = self.idx.shape[1], self.in_bits
        K = 2 ** (Fi * bi)
        k = torch.arange(K)
        combos = torch.stack([(k >> (bi * i)) & (2 ** bi - 1) for i in range(Fi)], 1).float()  # [K, F]
        pre = (combos / self.Lin) @ self.w.t() + self.b  # [K, n_out]
        pre = (pre - self.bn.running_mean) / torch.sqrt(self.bn.running_var + self.bn.eps)
        pre = pre * self.bn.weight + self.bn.bias
        return self.q.code(pre).t().to(torch.int64).numpy()


class LogicNet(nn.Module):
    def __init__(self, layers, fanin, bits, in_bits, out_bits, seed):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.in_bits = in_bits
        L = []
        for i in range(len(layers) - 1):
            last = i == len(layers) - 2
            L.append(LNLayer(layers[i], layers[i + 1], fanin, in_bits if i == 0 else bits,
                             out_bits if last else bits, signed=last, gen=gen))
        self.layers = nn.ModuleList(L)

    def input_codes(self, x_uint8):
        return (x_uint8 >> (8 - self.in_bits)).float()

    def forward(self, x_uint8):
        c = self.input_codes(x_uint8)
        for l in self.layers[:-1]:
            c = l(c)
        last = self.layers[-1]
        return last(c) - last.q.L / 2  # train THROUGH the output quantizer (codes, centered)


def tt_forward(tables, idxs, in_bits, bits_per_layer, x_uint8):
    """Golden: pure truth-table inference. Returns final output codes [B, C]."""
    c = (x_uint8.astype(np.int64) >> (8 - in_bits))
    for T, idx, bi in zip(tables, idxs, bits_per_layer):
        addr = np.zeros((c.shape[0], idx.shape[0]), np.int64)
        for i in range(idx.shape[1]):
            addr |= c[:, idx[:, i]] << (bi * i)
        c = T[np.arange(idx.shape[0])[None, :], addr]  # each neuron looks up its own table
    return c


def train(a):
    torch.manual_seed(a.seed)
    tx, ty, vx, vy = data.load()
    X, Y = torch.tensor(tx.astype(np.int64)), torch.tensor(ty)
    layers = [int(v) for v in a.layers.split(",")]
    m = LogicNet(layers, a.fanin, a.bits, a.in_bits, a.out_bits, a.seed)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), a.bs):
            idx = perm[i:i + a.bs]
            loss = F.cross_entropy(m(X[idx]) * a.temp, Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    m.eval()
    tables = [l.truth_table() for l in m.layers]
    idxs = [l.idx.numpy() for l in m.layers]
    bpl = [l.in_bits for l in m.layers]
    pred = tt_forward(tables, idxs, a.in_bits, bpl, vx).argmax(1)
    acc = float((pred == vy).mean())
    return m, tables, idxs, bpl, acc


def emit(tables, idxs, bpl, in_bits, out_bits):
    """Verilog: each neuron is a combinational case statement over its F*b input bits."""
    C = tables[-1].shape[0]
    L = ["// LogicNets-style truth-table network",
         "module tnn_top (input clk, input rst, input start, input [2047:0] x,",
         "  output reg done, output reg [3:0] pred, output [%d:0] logits);" % (C * out_bits - 1),
         "  reg [2047:0] xr; reg [1:0] phase;"]
    # layer-0 input codes = top in_bits of each pixel
    L.append(f"  wire [{256 * in_bits - 1}:0] a0;")
    L.append(f"  genvar gi; generate for (gi = 0; gi < 256; gi = gi + 1) begin : inq "
             f"assign a0[gi*{in_bits} +: {in_bits}] = xr[gi*8 + {8 - in_bits} +: {in_bits}]; end endgenerate")
    for li, (T, idx, bi) in enumerate(zip(tables, idxs, bpl)):
        bo = out_bits if li == len(tables) - 1 else (bpl[li + 1])
        n_out, Fi = idx.shape
        L.append(f"  wire [{n_out * bo - 1}:0] a{li + 1};")
        for j in range(n_out):
            addr = ", ".join(f"a{li}[{int(idx[j, i]) * bi} +: {bi}]" for i in reversed(range(Fi)))
            aw = Fi * bi
            L.append(f"  reg [{bo - 1}:0] n{li}_{j}; wire [{aw - 1}:0] ad{li}_{j} = {{{addr}}};")
            L.append(f"  always @* case (ad{li}_{j})")
            vals = T[j]
            common = np.bincount(vals).argmax()
            for k, v in enumerate(vals):
                if v != common:
                    L.append(f"    {aw}'d{k}: n{li}_{j} = {bo}'d{int(v)};")
            L.append(f"    default: n{li}_{j} = {bo}'d{int(common)};")
            L.append(f"  endcase")
            L.append(f"  assign a{li + 1}[{j * bo} +: {bo}] = n{li}_{j};")
    nl = len(tables)
    L.append(f"  reg [{C * out_bits - 1}:0] outr; assign logits = outr;")
    L.append(f"  reg [3:0] best; reg [{out_bits - 1}:0] bestv; integer k;")
    L.append(f"  always @* begin best = 0; bestv = outr[0 +: {out_bits}];")
    L.append(f"    for (k = 1; k < {C}; k = k + 1) if (outr[k*{out_bits} +: {out_bits}] > bestv) "
             f"begin best = k; bestv = outr[k*{out_bits} +: {out_bits}]; end end")
    L.append("  always @(posedge clk) begin")
    L.append("    if (rst) begin phase <= 0; done <= 0; end else begin done <= 0;")
    L.append("      case (phase) 0: if (start) begin xr <= x; phase <= 1; end")
    L.append(f"        1: begin outr <= a{nl}; phase <= 0; done <= 1; end endcase end end")
    L.append("  always @(posedge clk) pred <= best;")
    L.append("endmodule\n")
    return "\n".join(L)


def simulate(v, tables, idxs, bpl, in_bits, out_bits, n, tag):
    import run_sim
    _, _, vx, vy = data.load()
    xs, ys = vx[:n], vy[:n]
    d = f"build/ln/{tag}"
    os.makedirs(d, exist_ok=True)
    open(f"{d}/top.v", "w").write(v)
    with open(f"{d}/vectors.hex", "w") as f:
        for img in xs:
            f.write("".join(f"{int(px):02x}" for px in img[::-1]) + "\n")
    C = tables[-1].shape[0]
    tb = (run_sim.TB.replace("{NB}", "2047").replace("{NM}", str(len(xs) - 1))
          .replace("{LB}", str(C * out_bits - 1)).replace("{C}", str(C))
          .replace("$signed(logits[c*{A2} +: {A2}])", "logits[c*{A2} +: {A2}]").replace("{A2}", str(out_bits))
          .replace("{VEC}", f"{d}/vectors.hex").replace("{OUT}", f"{d}/out.txt"))
    open(f"{d}/tb.v", "w").write(tb)
    subprocess.run(["iverilog", "-g2012", "-o", f"{d}/a.out", f"{d}/tb.v", f"{d}/top.v"], check=True)
    subprocess.run(["vvp", "-n", f"{d}/a.out"], check=True, stdout=subprocess.DEVNULL)
    out = np.loadtxt(f"{d}/out.txt", dtype=np.int64, ndmin=2)
    gold = tt_forward(tables, idxs, in_bits, bpl, xs)
    bad = int((out[:, 2:] != gold).any(1).sum()) + int((out[:, 0] != gold.argmax(1)).sum())
    return bad, float((out[:, 0] == ys).mean())


def synth(v, tag):
    d = f"build/ln/{tag}"
    os.makedirs(d, exist_ok=True)
    open(f"{d}/top.v", "w").write(v)
    subprocess.run(["yosys", "-p", f"read_verilog {d}/top.v; synth_xilinx -family xc7 -top tnn_top -flatten; "
                                   f"tee -o {d}/synth.stat stat"],
                   capture_output=True, text=True, check=True)
    stat = open(f"{d}/synth.stat").read()
    found = re.findall(r"^\s+(\d+)\s+(?:\S+\s+)?\$?(\S+)$", stat, re.M)
    found += [(n, c) for c, n in re.findall(r"^\s+\$?(\S+)\s+(\d+)$", stat, re.M)]
    cells = lambda pat: sum(int(n) for n, c in found if re.fullmatch(pat, c))
    return {"LUT": cells(r"LUT\d"), "MUXF": cells(r"MUXF\d"), "FF": cells(r"FD\w+")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layers", default="256,128,128,10")
    p.add_argument("--fanin", type=int, default=6)
    p.add_argument("--bits", type=int, default=2)
    p.add_argument("--in-bits", type=int, default=2)
    p.add_argument("--out-bits", type=int, default=4)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temp", type=float, default=1.0, help="logit scale on output codes for CE")
    p.add_argument("--name", default="ln")
    p.add_argument("--sim", type=int, default=2000, help="images to simulate (0 = skip)")
    p.add_argument("--synth", action="store_true")
    a = p.parse_args()
    assert a.fanin * max(a.bits, a.in_bits) <= 14, "truth tables too large"
    _, tables, idxs, bpl, acc = train(a)
    v = emit(tables, idxs, bpl, a.in_bits, a.out_bits)
    msg = f"[{a.name}] layers {a.layers} F={a.fanin} b={a.bits} in={a.in_bits} out={a.out_bits} | tt acc {acc:.4f}"
    if a.sim:
        bad, hw = simulate(v, tables, idxs, bpl, a.in_bits, a.out_bits, a.sim, a.name)
        msg += f" | sim mismatches {bad} (hw acc {hw:.4f} on {a.sim})"
    if a.synth:
        r = synth(v, a.name)
        msg += f" | LUT {r['LUT']} MUXF {r['MUXF']} FF {r['FF']}"
    print(msg, flush=True)


if __name__ == "__main__":
    main()
