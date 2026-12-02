"""Per-token energy and silicon area for a mid-size ternary LM on an edge chip (analytic).

Model: TriLM 99M (SpectraSuite). 48.2M ternary linear weights, measured from the checkpoint.
Workload: batch-1 decode at a target token rate (edge chat / assistant), int8 activations.
Only the ternary linear layers are compared. Embeddings, lm_head (25.8M fp16), attention/KV
cache and norms are the same for every design and reported separately as context.

All constants are 45nm, order-of-magnitude, and deliberately simple. Sources:
  Horowitz, "Computing's energy problem", ISSCC 2014: 8b add 0.03 pJ, 8b mult 0.2 pJ,
    SRAM 64b read 10 pJ (8KB) .. 100 pJ (1MB), DRAM 64b ~1.3-2.6 nJ (~20 pJ/bit).
  Nangate 45nm open cell library: FA_X1 about 4.3 um^2. 6T SRAM cell about 0.35 um^2 (45nm).
  Mask ROM cell: assumed about 1/3 of an SRAM cell. Wire: about 0.1 pJ/bit/mm (sensitivity swept).
  Leakage: about 1 mW/mm^2 for an LP logic process at 45nm (sensitivity swept, can be power-gated).

Designs:
  A  int8 weights streamed from DRAM, MAC units (conventional NPU)
  B  ternary weights (1.6 b/w packed) streamed from DRAM, adders
  C  4-bit weights in on-chip ROM next to a few time-multiplexed MACs (Taalas-style)
  C3 ternary weights (1.6 b/w) in on-chip ROM next to a few time-multiplexed adders
  D  fully hardwired ternary adder graph (our compiler), one token per pass, no weight reads
"""
import argparse

P = {
    "weights": 48.2e6,        # ternary linear weights (measured)
    "nnz_frac": 0.59,         # nonzero fraction, measured over all 112 TriLM-99M linear layers
    "fa_per_nnz": 3.27,       # FA-bits per nonzero after cse_bits, measured at 1024x512 (real layer)
    "e_add8": 0.03,           # pJ
    "e_mac8": 0.23,           # pJ (8b mult + add)
    "e_mac4": 0.10,           # pJ (4b x 8b mult + add, rough)
    "e_dram_bit": 20.0,       # pJ/bit
    "e_rom_bit": 0.16,        # pJ/bit, small local banks (~10 pJ / 64b)
    "e_fa": 0.0037,           # pJ per full-adder evaluation (8b add / 8)
    "activity": 0.5,          # fraction of FAs that toggle per token
    "e_wire_bit_mm": 0.1,     # pJ/bit/mm
    "leak_mw_mm2": 1.0,       # mW per mm^2 of powered logic/ROM
    "a_fa_um2": 4.3,
    "a_rom_bit_um2": 0.12,
    "a_mac8_um2": 300.0,      # 8b MAC, rough
    "a_overhead": 1.5,        # routing/registers multiplier for hardwired logic
    "tok_s": 20.0,            # tokens per second target
    "clock_hz": 500e6,
}


def designs(p):
    W, nnz = p["weights"], p["weights"] * p["nnz_frac"]
    ops_s = W * p["tok_s"]                       # weight-ops per second needed
    n_mac = max(1, int(ops_s / p["clock_hz"]) + 1)  # time-multiplexed units needed
    out = {}

    def row(name, e_dyn_pj, area_mm2):
        leak_uJ = p["leak_mw_mm2"] * area_mm2 / p["tok_s"] * 1e3  # mW*s/token -> uJ
        out[name] = {"dyn_uJ": e_dyn_pj * 1e-6, "leak_uJ": leak_uJ, "area_mm2": area_mm2}

    a_units = lambda n: n * p["a_mac8_um2"] * 1e-6
    row("A int8 DRAM + MAC", W * (8 * p["e_dram_bit"] + p["e_mac8"]), a_units(n_mac))
    row("B ternary DRAM + add", W * (1.6 * p["e_dram_bit"]) + nnz * p["e_add8"], a_units(n_mac) / 4)
    row("C 4-bit ROM + MAC (Taalas-like)", W * (4 * p["e_rom_bit"] + p["e_mac4"]),
        W * 4 * p["a_rom_bit_um2"] * 1e-6 + a_units(n_mac))
    row("C3 ternary ROM + add", W * 1.6 * p["e_rom_bit"] + nnz * p["e_add8"],
        W * 1.6 * p["a_rom_bit_um2"] * 1e-6 + a_units(n_mac) / 4)

    fa = nnz * p["fa_per_nnz"]
    area_d = fa * p["a_fa_um2"] * 1e-6 * p["a_overhead"]
    # wires: each layer input (8 bits) fans out across its layer's area; Steiner length ~ sqrt(fanout*A)
    # approximated per weight as 8 bits x sqrt(A_layer / fanout) mm; use a typical 512x1280 layer
    layers = 112
    a_layer = area_d / layers
    fanout = nnz / layers / 1024  # nonzeros per input in a typical layer (about 1024 inputs avg)
    wire_mm_per_input = (fanout * a_layer) ** 0.5
    inputs_per_token = layers * 1024
    e_wire = inputs_per_token * 8 * wire_mm_per_input * p["e_wire_bit_mm"]
    row("D hardwired adder graph (ours)", fa * p["e_fa"] * p["activity"] + e_wire, area_d)
    return out, n_mac


def show(p, title):
    out, n_mac = designs(p)
    print(f"\n{title}  (tok/s {p['tok_s']:.0f}, {n_mac} time-multiplexed units for A/B/C)")
    print(f"{'design':34s} {'dynamic uJ/tok':>15s} {'leakage uJ/tok':>15s} {'total uJ/tok':>13s} {'area mm2 @45nm':>15s}")
    for k, r in out.items():
        print(f"{k:34s} {r['dyn_uJ']:15.2f} {r['leak_uJ']:15.2f} {r['dyn_uJ'] + r['leak_uJ']:13.2f} {r['area_mm2']:15.1f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fa-per-nnz", type=float, default=P["fa_per_nnz"])
    ap.add_argument("--nnz-frac", type=float, default=P["nnz_frac"])
    a = ap.parse_args()
    P.update(fa_per_nnz=a.fa_per_nnz, nnz_frac=a.nnz_frac)
    show(dict(P), "BASELINE")
    show(dict(P, tok_s=1000.0), "HIGH THROUGHPUT 1000 tok/s")
    show(dict(P, leak_mw_mm2=0.0), "LEAKAGE FULLY GATED (best case for D)")
    show(dict(P, e_wire_bit_mm=0.02, leak_mw_mm2=0.0), "OPTIMISTIC WIRES + NO LEAKAGE (best case for D)")
    show(dict(P, fa_per_nnz=P["fa_per_nnz"] / 3), "D WITH 3x BETTER COMPILER (hypothetical)")
