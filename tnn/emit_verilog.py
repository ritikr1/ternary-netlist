"""Emit synthesizable Verilog for a hardwired ternary MLP.

Two architectures, same ports (so one testbench covers both):

arch="parallel": each layer's adder graph takes full 8-bit activations.
  start -> layer 1 + requant (1 cycle) -> layer 2 (1 cycle) -> argmax.

arch="serial" (bit-serial activations, weights = wires):
  - Each layer is a combinational adder graph whose inputs are ONE BIT of every
    activation. MSB first over 8 cycles: acc_j = 2*acc_j + graph_j(bit).  Inputs are unsigned
    (pixels / post-ReLU), so no sign-bit correction is needed.
  - Layer 1 (8 cycles) -> requant clamp(acc>>>s1,0,255) -> Layer 2 (8 cycles) -> argmax.
"""
import argparse
import os

import numpy as np

import compiler
import golden


def bits_for(lo, hi):
    """Signed width able to hold [lo, hi]."""
    w = 1
    while not (-(1 << (w - 1)) <= lo and hi <= (1 << (w - 1)) - 1):
        w += 1
    return w


def emit_graph_module(name, g, in_max):
    """Combinational module: inputs x[n_inputs] each in [0, in_max] -> signed row sums."""
    rng = [(0, in_max)] * g.n_inputs
    for a, b, rel in g.nodes:
        la, ha = rng[a]
        lb, hb = rng[b]
        rng.append((la + lb, ha + hb) if rel > 0 else (la - hb, ha - lb))
    out_rng = []
    for r in g.rows:
        lo = sum(rng[s][0] if sg > 0 else -rng[s][1] for s, sg in r.items())
        hi = sum(rng[s][1] if sg > 0 else -rng[s][0] for s, sg in r.items())
        out_rng.append((lo, hi))
    ow = max(bits_for(*r) for r in out_rng)
    iw = max(1, int(in_max).bit_length())

    L = [f"// {len(g.nodes)} shared nodes, {g.adds()} two-input adds",
         f"module {name} (input [{g.n_inputs * iw - 1}:0] x, output [{len(g.rows) * ow - 1}:0] y);"]
    for i in range(g.n_inputs):
        L.append(f"  wire signed [{iw}:0] s{i} = $signed({{1'b0, x[{i * iw + iw - 1}:{i * iw}]}});")
    for k, (a, b, rel) in enumerate(g.nodes):
        n = g.n_inputs + k
        L.append(f"  wire signed [{bits_for(*rng[n]) - 1}:0] s{n} = s{a} {'+' if rel > 0 else '-'} s{b};")
    for j, r in enumerate(g.rows):
        terms = "".join(f" {'+' if sg > 0 else '-'} s{s}" for s, sg in sorted(r.items())) or " + 0"
        L.append(f"  wire signed [{ow - 1}:0] r{j} = {ow}'sd0{terms};")
        L.append(f"  assign y[{j * ow + ow - 1}:{j * ow}] = r{j};")
    L.append("endmodule\n")
    return "\n".join(L), ow


def emit_top(model, mode, arch="serial", max_nodes=None):
    if arch == "parallel":
        return emit_top_parallel(model, mode, max_nodes)
    assert golden.therm(model) == 0 and golden.h_max(model) == 255 and not golden.bias(model).any(), \
        "serial arch supports only raw 8-bit inputs/hidden without bias; use --arch parallel"
    W1, W2, s1 = model["w1"], model["w2"], int(model["s1"])
    H, N, C = W1.shape[0], W1.shape[1], W2.shape[0]
    g1 = compiler.compile_layer(W1, mode, in_max=1, max_nodes=max_nodes)
    g2 = compiler.compile_layer(W2, mode, in_max=1, max_nodes=max_nodes)
    m1, ow1 = emit_graph_module("layer1_graph", g1, 1)
    m2, ow2 = emit_graph_module("layer2_graph", g2, 1)
    A1 = max(bits_for(-255 * int((W1[j] < 0).sum()), 255 * int((W1[j] > 0).sum())) for j in range(H))
    A2 = max(bits_for(-255 * int((W2[j] < 0).sum()), 255 * int((W2[j] > 0).sum())) for j in range(C))

    top = f"""
// Hardwired ternary MLP {N}->{H}->{C}, mode={mode}, s1={s1}
// 16 cycles per inference (8 bit-serial passes per layer) + 1 cycle to load.
module tnn_top (
  input clk, input rst, input start,
  input [{N * 8 - 1}:0] x,
  output reg done,
  output reg [3:0] pred,
  output [{C * A2 - 1}:0] logits
);
  reg [{N * 8 - 1}:0] xr;
  reg [{H * 8 - 1}:0] hr;
  reg [2:0] b;
  reg [1:0] phase;   // 0 idle, 1 layer1, 2 layer2
  reg signed [{A1 - 1}:0] acc1 [0:{H - 1}];
  reg signed [{A2 - 1}:0] acc2 [0:{C - 1}];

  // MSB-first bit-serial: activations sit in shift registers, so the bit fed to the
  // hardwired adder graph is always at a fixed position (no muxes), and the
  // accumulator does acc = 2*acc + partial (no barrel shifters).
  wire [{N - 1}:0] xb;
  wire [{H - 1}:0] hb;
  genvar i;
  generate
    for (i = 0; i < {N}; i = i + 1) begin : gx assign xb[i] = xr[i*8 + 7]; end
    for (i = 0; i < {H}; i = i + 1) begin : gh assign hb[i] = hr[i*8 + 7]; end
  endgenerate

  wire [{H * ow1 - 1}:0] y1;
  wire [{C * ow2 - 1}:0] y2;
  layer1_graph L1 (.x(xb), .y(y1));
  layer2_graph L2 (.x(hb), .y(y2));

  // requantize: clamp(acc1 >>> s1, 0, 255)
  wire [{H * 8 - 1}:0] hq;
  generate
    for (i = 0; i < {H}; i = i + 1) begin : rq
      wire signed [{A1 - 1}:0] sh = acc1[i] >>> {s1};
      assign hq[i*8 +: 8] = sh[{A1 - 1}] ? 8'd0 : (sh > {A1}'sd255 ? 8'd255 : sh[7:0]);
    end
    for (i = 0; i < {C}; i = i + 1) begin : lo
      assign logits[i*{A2} +: {A2}] = acc2[i];
    end
  endgenerate

  // argmax (first max wins, matching numpy)
  reg [3:0] best; reg signed [{A2 - 1}:0] bestv; integer k;
  always @* begin
    best = 0; bestv = acc2[0];
    for (k = 1; k < {C}; k = k + 1) if (acc2[k] > bestv) begin best = k; bestv = acc2[k]; end
  end

  integer j;
  always @(posedge clk) begin
    if (rst) begin
      phase <= 0; done <= 0; b <= 0;
    end else begin
      done <= 0;
      case (phase)
        0: if (start) begin
             xr <= x; b <= 0; phase <= 1;
             for (j = 0; j < {H}; j = j + 1) acc1[j] <= 0;
             for (j = 0; j < {C}; j = j + 1) acc2[j] <= 0;
           end
        1: begin
             for (j = 0; j < {H}; j = j + 1)
               acc1[j] <= (acc1[j] <<< 1) + $signed(y1[j*{ow1} +: {ow1}]);
             xr <= xr << 1;  // next bit of every byte moves into position 7
             b <= b + 1;
             if (b == 7) phase <= 2;
           end
        2: begin
             if (b == 0) hr <= hq;  // latch requantized layer-1 output
             else begin
               for (j = 0; j < {C}; j = j + 1)
                 acc2[j] <= (acc2[j] <<< 1) + $signed(y2[j*{ow2} +: {ow2}]);
               hr <= hr << 1;
             end
             b <= b + 1;
             if (b == 7) phase <= 3;
           end
        3: begin  // final (LSB) bit-plane of layer 2
             for (j = 0; j < {C}; j = j + 1)
               acc2[j] <= (acc2[j] <<< 1) + $signed(y2[j*{ow2} +: {ow2}]);
             phase <= 0; b <= 0;
             done <= 1;  // NOTE: pred/logits valid the cycle after done (see tb)
           end
      endcase
    end
  end
  always @(posedge clk) pred <= best;
endmodule
"""
    stats = {"adds_l1": g1.adds(), "adds_l2": g2.adds(), "A1": A1, "A2": A2, "C": C,
             "fa_bits": g1.cost_bits(1) + g2.cost_bits(1), "cycles": 16}
    return m1 + "\n" + m2 + top, stats


def emit_top_parallel(model, mode, max_nodes=None):
    W1, W2, s1 = model["w1"], model["w2"], int(model["s1"])
    H, N, C = W1.shape[0], W1.shape[1], W2.shape[0]
    im1, hm = golden.in_max(model), golden.h_max(model)
    iw, hb = max(1, im1.bit_length()), hm.bit_length()  # input / hidden code widths
    b1 = golden.bias(model)
    g1 = compiler.compile_layer(W1, mode, in_max=im1, max_nodes=max_nodes)
    g2 = compiler.compile_layer(W2, mode, in_max=hm, max_nodes=max_nodes)
    m1, ow1 = emit_graph_module("layer1_graph", g1, im1)
    m2, ow2 = emit_graph_module("layer2_graph", g2, hm)
    bw = max(ow1, bits_for(int(b1.min(initial=0)), int(b1.max(initial=0)))) + 1  # y1 + bias width
    rq = f"  wire [{H * bw - 1}:0] ybus;\n" + "\n".join(
        f"  assign ybus[{i * bw} +: {bw}] = $signed(y1[{i * ow1} +: {ow1}]) "
        f"{'-' if b < 0 else '+'} {bw}'sd{abs(int(b))};" for i, b in enumerate(b1))
    top = f"""
// Hardwired ternary MLP {N}->{H}->{C}, mode={mode}, arch=parallel, s1={s1},
// input code {iw} bit(s), hidden {hb} bit(s)
module tnn_top (
  input clk, input rst, input start,
  input [{N * iw - 1}:0] x,
  output reg done,
  output reg [3:0] pred,
  output [{C * ow2 - 1}:0] logits
);
  reg [{N * iw - 1}:0] xr;
  reg [{H * hb - 1}:0] hr;
  reg [{C * ow2 - 1}:0] acc2;
  reg [1:0] phase;
  wire [{H * ow1 - 1}:0] y1;
  wire [{C * ow2 - 1}:0] y2;
  layer1_graph L1 (.x(xr), .y(y1));
  layer2_graph L2 (.x(hr), .y(y2));
  assign logits = acc2;

  // requantize: clamp((y1 + b1) >>> s1, 0, {hm})
{rq}
  wire [{H * hb - 1}:0] hq;
  genvar i;
  generate
    for (i = 0; i < {H}; i = i + 1) begin : rq
      wire signed [{bw - 1}:0] sh = $signed(ybus[i*{bw} +: {bw}]) >>> {s1};
      assign hq[i*{hb} +: {hb}] = sh[{bw - 1}] ? {hb}'d0 : (sh > {bw}'sd{hm} ? {hb}'d{hm} : sh[{hb - 1}:0]);
    end
  endgenerate

  reg [3:0] best; reg signed [{ow2 - 1}:0] bestv; integer k;
  always @* begin
    best = 0; bestv = $signed(acc2[0 +: {ow2}]);
    for (k = 1; k < {C}; k = k + 1)
      if ($signed(acc2[k*{ow2} +: {ow2}]) > bestv) begin best = k; bestv = $signed(acc2[k*{ow2} +: {ow2}]); end
  end

  always @(posedge clk) begin
    if (rst) begin phase <= 0; done <= 0; end
    else begin
      done <= 0;
      case (phase)
        0: if (start) begin xr <= x; phase <= 1; end
        1: begin hr <= hq; phase <= 2; end
        2: begin acc2 <= y2; phase <= 0; done <= 1; end
      endcase
    end
  end
  always @(posedge clk) pred <= best;
endmodule
"""
    stats = {"adds_l1": g1.adds(), "adds_l2": g2.adds(), "A2": ow2, "C": C,
             "fa_bits": g1.cost_bits(im1) + g2.cost_bits(hm), "cycles": 2}
    return m1 + "\n" + m2 + top, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="build/model.npz")
    p.add_argument("--mode", choices=list(compiler.MODES), default="cse")
    p.add_argument("--arch", choices=["serial", "parallel"], default="serial")
    p.add_argument("--out", default="build/tnn_top.v")
    a = p.parse_args()
    v, st = emit_top(golden.load(a.model), a.mode, a.arch)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write(v)
    print(f"wrote {a.out} ({a.mode}): {st}")


if __name__ == "__main__":
    main()
