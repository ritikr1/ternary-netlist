# tnn — model-as-netlist ternary inference

Ternary weights are compiled into **wires and a shared adder graph**, with no weight memory.
Stage 0 (MNIST 16×16, 256→64→10 MLP) runs end to end on a laptop. Stage 1 (keyword spotting
on the Zybo mic) is specced in `kws/README.md`.

```
train.py ─► build/model.npz ─► compiler.py (naive | cse) ─► emit_verilog.py ─► run_sim.py (Icarus, bit-exact)
   │                                                                      └─► synth.py   (Yosys xc7 LUTs)
   └─ golden.py  integer-only reference; hardware must match it bit-for-bit
```

## Setup
```bash
brew install yosys icarus-verilog
pip install torch numpy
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
| `synth.py` | Yosys `synth_xilinx -family xc7` LUT/CARRY4/FF counts; `--sweep` calibrates FA-bits vs. LUTs (about 40 min) |

## Stage-0 results (2026-12-01, seed 0, 30 epochs, 93.08% integer test accuracy)

Everything below is bit-exact against `golden.py` in Icarus simulation.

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
