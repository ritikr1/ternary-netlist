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
| `compiler.py` | ternary matrix → adder graph: `naive`, `cse` (most frequent pair), `cse_bits` (largest FA-bit saving). Reports FA-bit cost |
| `emit_verilog.py` | hardwired Verilog, `--arch serial` (MSB-first, 16 compute cycles) or `--arch parallel` (2 cycles) (idea 1) |
| `run_sim.py` | Icarus testbench; compares every logit + prediction to golden |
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
