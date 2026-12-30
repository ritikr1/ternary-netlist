# tnn — model-as-netlist ternary inference

Ternary weights are compiled into **wires and a shared adder graph**, with no weight memory.
Stage 0 (MNIST 16×16, 256→64→10 MLP) runs end to end on a laptop, in simulation only: no FPGA run yet. Stage 1 (keyword spotting
on the Zybo mic) is specced in `kws/README.md`.

```
train.py ─► build/model.npz ─► compiler.py (naive | cse) ─► emit_verilog.py ─► run_sim.py (Icarus, bit-exact)
   │                                                                      └─► synth.py   (Yosys xc7 LUTs)
   └─ golden.py  integer-only reference; hardware must match it bit-for-bit
```

## Setup
```bash
brew install yosys icarus-verilog
pip install -r ../requirements.txt
make all
```
MNIST is downloaded on first run to `build/mnist/`.

## Files
| file | role |
|---|---|
| `data.py` | MNIST loader (no torchvision), integer 2×2 pooling to 16×16 uint8 |
| `train.py` | ternary QAT. Forward pass == integer model. Knobs: `--thresh`, `--l1`, `--fanin` (idea 3) |
| `golden.py` | integer reference: `h = clamp(W1·x >> s1, 0, 255)`, `logits = W2·h` |
| `compiler.py` | ternary matrix → adder graph: `naive`, `cse`, `cse_bits` (largest FA-bit saving), `block16`/`block8` (pattern-per-block). Reports FA-bit cost |
| `emit_verilog.py` | hardwired Verilog, `--arch serial` (MSB-first, 16 compute cycles) or `--arch parallel` (2 cycles) (idea 1) |
| `run_sim.py` | Icarus testbench; compares every logit + prediction to golden |
| `pareto.py` | trains config × seed grid (incl. codebook); accuracy vs. FA-bits CSV + plot |
| `logicnets.py` | LogicNets-style truth-table baseline: train, tables, Verilog, sim, synth |
| `test_pipeline.py` | regression tests on random models, about 5 s (`make test`) |
| `synth.py` | Yosys `synth_xilinx -family xc7` LUT/CARRY4/FF counts; `--sweep` calibrates FA-bits vs. LUTs (about 40 min) |

## Stage-0 results (2026-12-01, seed 0, 30 epochs, 93.08% integer test accuracy)

Everything below is bit-exact against `golden.py` in Icarus simulation. Reproduce this model with
`python3 train.py --lr 2e-3 --epochs 30 --bs 256`; the training defaults have since changed. With the
current defaults (96.9%), `cse` gives 18,205 LUTs serial and 46,010 parallel.

| arch | mode | adds | FA-bits | Yosys LUTs | cycles | LUT×cycles |
|---|---|---|---|---|---|---|
| serial | naive | 9,158 | 9,231 | 19,459 | 16 | 311k |
| serial | cse | 2,447 | 8,476 | 15,595 | 16 | 250k |
| parallel | naive | 9,158 | 73,848 | 113,144 | 2 | 226k |
| parallel | cse | 2,447 | 27,512 | **39,080** | 2 | **78k** |
| parallel | cse_bits | 2,530 | 27,435 | 40,340 | 2 | 81k |

Over a 9-point sweep (`make sweep`): **corr(FA-bits, LUT) = 0.995 vs. corr(adds, LUT) = 0.48.**
The bit-level cost model is validated.

**Findings**
1. Add count is the wrong metric; full-adder bits are the right one.
2. Sharing pays off on **wide** operands. Bit-parallel + CSE is 2.9× fewer LUTs than
   bit-parallel naive, and **4× better LUT×cycles than bit-serial naive**. It fits a Z7-20.
3. With bit-serial 1-bit inputs, pairwise greedy sharing is nearly useless (a 1+1-bit pair
   becomes a 2-bit node and saves nothing), and `cse_bits` correctly refuses to share.
   Serial gains need multi-input group extraction, not pairs.
4. `cse_bits` ≈ `cse` in parallel mode. Frequency is already a good proxy when widths are uniform.

## Co-training sweep (2026-12-02, `make pareto`, 3 seeds per config)

Training defaults are now lr 1e-2, 60 epochs, batch 128: **96.6 ± 0.3%** (was 93.1%).
Cost = FA-bits for bit-parallel + `cse_bits`. Plot: `build/pareto/pareto.png`.

| config | accuracy | nonzeros | FA-bits (parallel+CSE) |
|---|---|---|---|
| baseline | 96.6 ± 0.3% | 7,982 | 30,311 |
| fanin=32 | 95.4 ± 0.1% | 2,261 | 12,866 |
| l1=0.3 | 95.9 ± 0.3% | 2,937 | 14,104 |
| **l1=1** | **94.1 ± 0.4%** | 1,525 | **7,970** |
| share=0.0003 | 95.6 ± 0.4% | 3,927 | 15,036 |
| share=0.001 | 92.2 ± 1.1% | 4,866 | 7,948 |
| sharek4=0.003 | 92.1 ± 1.1% | 5,222 | 9,004 |
| share=0.001 + l1=0.3 | 95.4 ± 0.3% | 2,931 | 14,046 |

**Finding: the row-similarity sharing reward (`--share`, cosine² between rows, all-pairs or
top-k) does NOT beat plain sparsity.** At low λ it acts like a sparsifier. At higher λ rows
collapse together and accuracy falls (92% at about 8k FA-bits, where L1 gets 94%). It does make
models far more shareable (about 1.6 FA-bits per nonzero vs. 3.8 baseline and 5.2 for L1), but
by destroying row diversity, not by sharing sub-patterns.
Yosys check (seed 0, parallel + `cse_bits`): baseline 30.6k FA → **46.4k LUTs**;
l1=1 8.1k FA → **10.8k LUTs** (4.3× smaller, fits a Z7-10, bit-exact in sim);
share=0.001 8.0k FA → 10.0k LUTs.

Takeaway: reward shared **sub-patterns** (blocks or partial sums), not whole-row similarity.

## Block codebook (2026-12-02, seed 0)

`--codebook P --block g [--block-skip t]`: in each block of g inputs, every row uses ± one of
P shared ternary patterns (sign-invariant k-means on latent weights, STE), and optionally
skips the whole block. Compile mode `block16`/`block8` builds each distinct pattern once and
rows add pattern signals; it is bit-exact in sim (parallel and serial). FA-bits are the best
of `cse_bits` and `block16`:

| hidden | config | accuracy | FA-bits |
|---|---|---|---|
| 64 | baseline | 96.9% | 30,629 |
| 64 | l1=0.3 | 96.4% | 14,607 |
| 64 | **l1=1** | **94.1%** | **8,066** |
| 64 | cb8 b16 skip=1.0 | 93.5% | 14,638 |
| 64 | cb8 b16 l1=0.3 skip=0.7 | 92.1% | 11,453 |
| 256 | baseline | 98.0% | 112,258 |
| 256 | l1=0.3 | 97.4% | 38,796 |
| 256 | **l1=1** | **96.4%** | **19,145** |
| 256 | cb8 b16 skip=1.0 | 96.6% | 42,340 |
| 256 | cb8 b16 l1=0.3 skip=0.7 | 95.5% | 28,787 |

**Finding: the learned block codebook also loses to plain L1, at both 64 and 256 rows.**
With bit-parallel inputs, cost is roughly Σ over rows of Σ operand width. Sparsity removes
operands outright; sharing merges operands into *wider* ones and constrains the model.
Sharing gains did not grow enough with 4× rows to change that.

**Side finding: go wide and sparse.** Hidden 256 + L1 (96.4%, 19.1k FA) nearly matches the
hidden-64 baseline (96.9%, 30.6k FA) at 38% lower cost.

## Baseline: LogicNets (2026-12-02)

`logicnets.py` reimplements LogicNets (Umuroglu et al., FPL 2020) on the same 16×16 data:
fixed random fan-in F, 2-bit activations, 4-bit outputs, BN, each neuron a truth table with
F·b input bits, emitted as case statements. All configs are bit-exact vs. truth-table golden in sim.
Both sides are Yosys `synth_xilinx` LUTs, ours in bit-parallel + `cse_bits`.

| design | accuracy | LUTs |
|---|---|---|
| LogicNets 256-100-100-100-100-10, F=6 | 91.7% | 49,791 |
| LogicNets 256-512-256-128-10, F=6 | 92.3% | 86,003 |
| LogicNets 256-1024-512-256-10, F=6 | 93.9% | 134,507 |
| LogicNets 256-512-512-256-128-10, F=6 | 94.9% | 169,930 |
| LogicNets 256-512-256-128-10, F=7 | 94.4% | synthesis abandoned (>1 h, >10 GB) |
| ours, hidden 64, L1=1 | 94.1% | 10,805 |
| **ours, hidden 128, L1=1** | **95.9%** | **17,686** |
| ours, hidden 256, L1=1 | 96.4% | 26,558 |
| **ours, hidden 128, L1=0.3** | **96.9%** | **34,058** |
| ours, hidden 256, L1=0.3 | 97.4% | 56,446 |

**Finding: sparse ternary adder graphs beat truth-table neurons by about 3–10× in LUTs, at
higher accuracy.** Truth-table cost is exponential in fan-in × bits, forcing about 6 random 2-bit
inputs per neuron, so many deep, narrow layers. Adder-graph cost is linear in nonzero weights,
so neurons can see all 256 8-bit inputs and L1 picks the few that matter.

**Caveats (do not cite yet):**
1. Our reimplementation, 60 epochs, fixed random connectivity. The published LogicNets,
   PolyLUT and NeuraLUT models train longer with better tricks, so the real gap is likely smaller.
2. Yosys, not Vivado, on both sides.
3. Area only. Clock speed, latency and energy are unmeasured; LogicNets pipelines to high Fmax.
4. 16×16 MNIST, not the papers' 28×28. Not directly comparable to published numbers.

Reproduce: `python3 logicnets.py --layers 256,512,512,256,128,10 --fanin 6 --bits 2 --epochs 60 --synth`
(about 30 min); ours: `python3 train.py --hidden 128 --l1 1` then `synth.py`-style parallel/`cse_bits`.

## Reality check: published state of the art (2026-12-02)

Verified from primary sources (NeuraLUT-Assemble arXiv 2504.00592, Table IV; PolyLUT-Add
arXiv 2406.04910, Table III). MNIST 28×28, Vivado 2020.1 post-P&R, xcvu9p:

| method | accuracy | LUTs | Fmax | latency |
|---|---|---|---|---|
| DWN (2024) | 97.8% | **2,092** | 873 MHz | 9.2 ns |
| TreeLUT | 96.6% | 4,478 | 791 MHz | 2.5 ns |
| NeuraLUT-Assemble (2025) | 97.9% | 5,070 | 863 MHz | 2.1 ns |
| PolyLUT-Add | 96% | 14,810 | 625 MHz | 10 ns |
| NeuraLUT | 96% | 54,798 | 431 MHz | 12 ns |
| PolyLUT | 97.5% | 75,131 | 353 MHz | 17 ns |
| FINN | 96% | 91,131 | 200 MHz | 310 ns |

Ours on 28×28 (`train.py --res 28`; LUTs estimated as 1.38 × FA-bits, the measured ratio):

| ours | accuracy | FA-bits | est. LUTs |
|---|---|---|---|
| hidden 64, L1=1 | 95.4% | 19,548 | ~27k |
| hidden 128, L1=1 | 96.2% | 32,550 | ~45k |
| hidden 256, L1=1 | 96.6% | 50,024 | ~69k |

**Conclusion: current methods (DWN, NeuraLUT-Assemble, TreeLUT) are roughly 9–20× smaller at equal or
higher accuracy, and PolyLUT-Add is about 3× smaller at similar accuracy. Our estimates are in the
range of NeuraLUT, but they are Yosys-based and the published numbers are Vivado post-P&R, so this
does not show a win over any published design.
The LogicNets "win" does not survive contact with the state of the art.** Pipelining cannot close that gap, so it was not built.

Likely reason: our neurons add **8-bit** activations with wide adders. The winners use 1–2-bit
(thermometer/binary) signals and learned LUT-6 functions, which map 1:1 onto FPGA fabric.

## Low-bit activations (2026-12-02, 28×28)

`train.py --res 28 --therm T --h-bits B`: thermometer-coded inputs (T bits/pixel; T=1 is binary),
B-bit hidden activations, and a learned integer bias per hidden neuron. The parallel emitter
and testbench handle any code width; everything is bit-exact in sim (10k images).

Real Yosys LUTs (bit-parallel + `cse_bits`, binary input, 2-bit hidden, L1=1):

| hidden | accuracy | FA-bits | Yosys LUTs |
|---|---|---|---|
| 64 | 93.7% | 4,663 | 9,523 |
| 128 | 94.9% | 8,764 | 17,812 |
| 256 | 96.0% | 18,113 | 35,834 |

Full sweep (FA-bits only): 16 configs of therm {1,2} × h-bits {1,2} × hidden {64,128,256} × L1 {1,3}.
2-bit hidden beats 1-bit at equal cost, and binary input is as good as 2-bit thermometer.

**Finding: low-bit activations do not close the gap.** 1-bit popcount trees cost about 2 LUTs per
FA-bit (vs. 1.38 for 8-bit adders), so the real gain over 8-bit is small. We remain about 8–17×
behind DWN (97.8%, 2.1k LUTs) and NeuraLUT-Assemble (97.9%, 5.1k LUTs).

**Interpretation:** on an FPGA the native primitive is a 6-input LUT that computes *any* function.
Learned-LUT networks use each LUT as a neuron fragment; adder graphs spend LUTs on arithmetic.
For small classifiers, ternary adder graphs look fundamentally less LUT-efficient. The same holds
for gate counts: differentiable logic gate networks report 98.9% on MNIST with about 16k 2-input gates
(arXiv 2607.09399), while our 94.9% model needs about 8.8k full adders (about 45k+ gates).

## Mid-size edge LM: TriLM 99M (2026-12-02)

Real pretrained ternary LM (SpectraSuite TriLM 99M, Apache-2.0, `trilm.py` reads it without
dependencies; download to `build/trilm99m/`). 48.2M ternary linear weights in 112 layers
(512×512, 1280×512, 512×1280), one scale per tensor, 59% nonzero. Plus 51.5M fp16 embedding/lm_head.

**Compiler sharing vs. size** (`cse_scaling.py`, real 1280×512 layer, 8-bit activations):

| rows | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| CSE reduction | 1.98× | 2.06× | 2.15× | 2.24× | 2.35× | 2.45× |
| FA-bits / nonzero | 4.05 | 3.88 | 3.73 | 3.58 | 3.40 | 3.27 |

Sharing grows only logarithmically (about +0.1× per doubling).

**Per-token energy and area** (`energy_model.py`, analytic, 45nm Horowitz/Nangate constants,
batch-1 decode at 20 tok/s, ternary linear layers only):

| design | dynamic µJ/token | area mm² @45nm |
|---|---|---|
| A int8 weights from DRAM + MAC | 7,723 | — (off-chip) |
| B ternary weights from DRAM | 1,543 | — (off-chip) |
| C 4-bit ROM + MAC (Taalas-like) | 35.7 | 23.1 |
| **C3 ternary ROM + adders** | **13.2** | **9.3** |
| D hardwired adder graph (ours) | **3.5** | **600** |

With leakage at about 1 mW/mm², D's leakage (30 mJ/token at 20 tok/s) swamps everything. D only
wins energy if its 600 mm² is fully power-gated, and even then it costs **65× the area** of C3.
At 1000 tok/s, leakage amortizes but D is still 28× worse total than C3.

**Findings:**
1. **Fully hardwiring ternary weights as adder logic is the wrong design for edge LMs.**
   Lowest dynamic energy (about 4× below ternary ROM), but 65× the area, and leakage dominates at
   edge token rates. A 3× better compiler would not change that.
2. **Ternary ROM next to a few time-multiplexed adders (C3) is the sweet spot:** about 2.5× smaller
   and 2.7× lower dynamic energy than Taalas-style 4-bit ROM, and about 16× lower energy than streaming
   int8 weights from DRAM at 20 tok/s with leakage included (more at higher token rates). Ternary's win is **bits per weight in ROM**, not multiplier-free math.
3. Caveats: analytic 45nm model with rough ROM/leakage constants (see file header). Ternary
   quality at 99M lags 4-bit (Spectra: the gap closes with scale, about 3.9B+). The lm_head
   (25.8M fp16) and KV cache are outside this comparison and matter at this size.
