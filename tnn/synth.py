"""Area estimate with Yosys synth_xilinx (7-series, same family as Zybo's Zynq-7000).

No place & route, so treat as a relative comparison between modes, not a Vivado number.
Zybo Z7-10: 17,600 LUTs / 35,200 FFs.  Zybo Z7-20: 53,200 LUTs / 106,400 FFs.
"""
import argparse
import re
import subprocess

import emit_verilog
import golden


def synth(model_path, mode):
    v, st = emit_verilog.emit_top(golden.load(model_path), mode)
    path = f"build/synth_{mode}.v"
    open(path, "w").write(v)
    log = subprocess.run(
        ["yosys", "-p", f"read_verilog {path}; synth_xilinx -family xc7 -top tnn_top -flatten; tee -o build/synth_{mode}.stat stat"],
        capture_output=True, text=True, check=True).stdout
    open(f"build/synth_{mode}.log", "w").write(log)
    log = open(f"build/synth_{mode}.stat").read()

    def cells(pat):
        found = re.findall(r"^\s+(\d+)\s+(?:\S+\s+)?\$?(\S+)$", log, re.M)  # "N [area] CELL"
        found += [(n, c) for c, n in re.findall(r"^\s+\$?(\S+)\s+(\d+)$", log, re.M)]  # "CELL N"
        return sum(int(n) for n, c in found if re.fullmatch(pat, c))

    return {"adds": st["adds_l1"] + st["adds_l2"], "LUT": cells(r"LUT\d"),
            "CARRY4": cells("CARRY4"), "FF": cells(r"FD\w+")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="build/model.npz")
    a = p.parse_args()
    for mode in ("naive", "cse"):
        r = synth(a.model, mode)
        print(f"{mode:5s}: adds {r['adds']:6d} | LUT {r['LUT']:6d} | CARRY4 {r['CARRY4']:5d} | FF {r['FF']:5d}")
