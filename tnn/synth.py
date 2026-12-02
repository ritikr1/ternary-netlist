"""Area estimate with Yosys synth_xilinx (7-series, same family as Zybo's Zynq-7000).

No place & route, so treat as a relative comparison between variants, not a Vivado number.
Zybo Z7-10: 17,600 LUTs / 35,200 FFs.  Zybo Z7-20: 53,200 LUTs / 106,400 FFs.

  python3 synth.py                 # default comparison
  python3 synth.py --sweep         # calibration sweep -> build/sweep.csv (FA-bits vs LUTs)
"""
import argparse
import csv
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import emit_verilog
import golden


def synth(model_path, mode, arch="serial", max_nodes=None):
    v, st = emit_verilog.emit_top(golden.load(model_path), mode, arch, max_nodes)
    tag = f"{arch}_{mode}_{max_nodes or 'all'}"
    path = f"build/synth_{tag}.v"
    open(path, "w").write(v)
    log = subprocess.run(
        ["yosys", "-p", f"read_verilog {path}; synth_xilinx -family xc7 -top tnn_top -flatten; "
                        f"tee -o build/synth_{tag}.stat stat"],
        capture_output=True, text=True, check=True).stdout
    open(f"build/synth_{tag}.log", "w").write(log)
    stat = open(f"build/synth_{tag}.stat").read()

    def cells(pat):
        found = re.findall(r"^\s+(\d+)\s+(?:\S+\s+)?\$?(\S+)$", stat, re.M)  # "N [area] CELL"
        found += [(n, c) for c, n in re.findall(r"^\s+\$?(\S+)\s+(\d+)$", stat, re.M)]  # "CELL N"
        return sum(int(n) for n, c in found if re.fullmatch(pat, c))

    return {"arch": arch, "mode": mode, "max_nodes": max_nodes or "all",
            "adds": st["adds_l1"] + st["adds_l2"], "fa_bits": st["fa_bits"], "cycles": st["cycles"],
            "LUT": cells(r"LUT\d"), "CARRY4": cells("CARRY4"), "FF": cells(r"FD\w+")}


DEFAULT = [("serial", "naive", None), ("serial", "cse", None),
           ("parallel", "naive", None), ("parallel", "cse", None), ("parallel", "cse_bits", None)]
SWEEP = DEFAULT + [("serial", "cse", 200), ("serial", "cse", 500),
                   ("parallel", "cse", 300), ("parallel", "cse", 1000)]


def fmt(r):
    return (f"{r['arch']:8s} {r['mode']:8s} n={str(r['max_nodes']):4s} | adds {r['adds']:5d} | "
            f"FA-bits {r['fa_bits']:6d} | LUT {r['LUT']:6d} | CARRY4 {r['CARRY4']:5d} | FF {r['FF']:5d} | "
            f"LUTxcycles {r['LUT'] * r['cycles']:7d}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="build/model.npz")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("-j", type=int, default=4)
    a = p.parse_args()
    cfgs = SWEEP if a.sweep else DEFAULT
    with ThreadPoolExecutor(a.j) as ex:
        res = list(ex.map(lambda c: synth(a.model, c[1], c[0], c[2]), cfgs))
    for r in res:
        print(fmt(r))
    if a.sweep:
        with open("build/sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res[0]))
            w.writeheader()
            w.writerows(res)
        lut = np.array([r["LUT"] for r in res], float)
        for metric in ("adds", "fa_bits"):
            m = np.array([r[metric] for r in res], float)
            print(f"corr({metric}, LUT) = {np.corrcoef(m, lut)[0, 1]:.3f}")
