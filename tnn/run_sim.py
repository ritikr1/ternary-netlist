"""Simulate the generated Verilog with Icarus and check bit-exact vs golden.py.

Compares every logit and the predicted class for N test images.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

import data
import emit_verilog
import golden

TB = """
`timescale 1ns/1ps
module tb;
  reg clk = 0, rst = 1, start = 0;
  reg [{NB}:0] mem [0:{NM}];
  reg [{NB}:0] x;
  wire done; wire [3:0] pred; wire [{LB}:0] logits;
  tnn_top dut(.clk(clk), .rst(rst), .start(start), .x(x), .done(done), .pred(pred), .logits(logits));
  always #5 clk = ~clk;
  integer n, f, c, cycles;
  initial begin
    $readmemh("{VEC}", mem);
    f = $fopen("{OUT}", "w");
    repeat (2) @(negedge clk); rst = 0;
    for (n = 0; n <= {NM}; n = n + 1) begin
      @(negedge clk); x = mem[n]; start = 1; @(negedge clk); start = 0; cycles = 1;
      while (!done) begin @(negedge clk); cycles = cycles + 1; if (cycles > 100) $fatal(1, "no done"); end
      @(negedge clk);  // pred registered one cycle after done
      $fwrite(f, "%0d %0d", pred, cycles);
      for (c = 0; c < {C}; c = c + 1) $fwrite(f, " %0d", $signed(logits[c*{A2} +: {A2}]));
      $fwrite(f, "\\n");
    end
    $fclose(f); $finish;
  end
endmodule
"""


def simulate(model, xs, mode, arch, workdir="build/sim"):
    """Run the generated Verilog on pixels xs. Returns (pred, cycles, logits) per image."""
    os.makedirs(workdir, exist_ok=True)
    path = lambda name: os.path.join(workdir, name)
    v, st = emit_verilog.emit_top(model, mode, arch)
    with open(path("tnn_top.v"), "w") as f:
        f.write(v)

    codes = golden.encode(model, xs)  # layer-1 input codes; code i at bits [iw*i +: iw]
    iw = max(1, golden.in_max(model).bit_length()) if arch == "parallel" else 8
    N, C, A2 = codes.shape[1], st["C"], st["A2"]
    with open(path("vectors.hex"), "w") as f:
        for row in codes:
            v = 0
            for c in row[::-1]:
                v = (v << iw) | int(c)
            f.write(f"{v:0{(N * iw + 3) // 4}x}\n")
    tb = (TB.replace("{NB}", str(N * iw - 1)).replace("{NM}", str(len(xs) - 1))
            .replace("{LB}", str(C * A2 - 1)).replace("{C}", str(C)).replace("{A2}", str(A2))
            .replace("{VEC}", path("vectors.hex")).replace("{OUT}", path("out.txt")))
    with open(path("tb.v"), "w") as f:
        f.write(tb)

    subprocess.run(["iverilog", "-g2012", "-o", path("a.out"), path("tb.v"), path("tnn_top.v")], check=True)
    subprocess.run(["vvp", "-n", path("a.out")], check=True, stdout=subprocess.DEVNULL)
    out = np.loadtxt(path("out.txt"), dtype=np.int64, ndmin=2)
    return out[:, 0], out[:, 1], out[:, 2:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="build/model.npz")
    p.add_argument("--mode", choices=["naive", "cse", "cse_bits", "block16", "block8"], default="cse")
    p.add_argument("--arch", choices=["serial", "parallel"], default="serial")
    p.add_argument("-n", type=int, default=1000)
    a = p.parse_args()

    model = golden.load(a.model)
    pixels = model["w1"].shape[1] // max(1, golden.therm(model))
    _, _, vx, vy = data.load(28 if pixels == 784 else 16)
    xs, ys = vx[:a.n], vy[:a.n]
    hw_pred, cycles, hw_logits = simulate(model, xs, a.mode, a.arch)
    gl_logits, _ = golden.forward(model, xs)
    gl_pred = gl_logits.argmax(1)
    bad_l = int((hw_logits != gl_logits).any(1).sum())
    bad_p = int((hw_pred != gl_pred).sum())
    print(f"[{a.arch}/{a.mode}] {len(xs)} images | logit mismatches {bad_l} | pred mismatches {bad_p} | "
          f"hw acc {(hw_pred == ys).mean():.4f} | cycles/inference {cycles.max()}")
    sys.exit(1 if bad_l or bad_p else 0)


if __name__ == "__main__":
    main()
