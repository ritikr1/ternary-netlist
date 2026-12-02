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
| `compiler.py` | ternary matrix → adder graph. `naive` or `cse` (greedy shared signed pairs, idea 2) |
| `emit_verilog.py` | hardwired, bit-serial (MSB-first) Verilog: 18 cycles/inference (idea 1) |
| `run_sim.py` | Icarus testbench; compares every logit + prediction to golden |
| `synth.py` | Yosys `synth_xilinx -family xc7` LUT/CARRY4/FF counts |

## Stage-0 results (2026-12-01, seed 0, 30 epochs)
| | naive | cse |
|---|---|---|
| integer test accuracy | 93.08% | 93.08% (same weights) |
| sim vs golden | 0 mismatches | 0 mismatches / 10,000 |
| two-input adds | 9,158 | 2,447 (**3.7× fewer**) |
| Yosys LUTs | 19,459 | 15,595 (**1.25× fewer**) |
| FFs | 3,586 | 3,586 |
| cycles / inference | 18 | 18 |

**Finding:** add count is the wrong cost metric for bit-serial hardware. With 1-bit inputs,
a naive row is a popcount that packs densely into LUT6s, while CSE nodes are multi-bit adders.
The CSE objective has to become **bit-width aware** (count full-adder bits, not adds).
