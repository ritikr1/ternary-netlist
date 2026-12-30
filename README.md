# ternary-netlist

A compiler that turns ternary ({-1, 0, +1}) neural networks into hardwired Verilog: every weight
becomes wiring in a shared adder graph, and there is no weight memory.

I built it to test one question: **is it worth hardwiring ternary weights as logic?** For the
cases tested here, mostly no. The reasons are below.

> **Status: research prototype, simulation only.** Designs are checked bit for bit against an
> integer reference model in RTL simulation (Icarus Verilog) and sized with Yosys synthesis for
> Xilinx 7-series. Nothing has been placed and routed, or run on an FPGA or ASIC. Clock speed and
> power have not been measured.

## How it works

```
quantization-aware training -> ternary matrices -> shared adder graph -> Verilog -> bit-exact simulation
                                                                                 -> Yosys LUT count
```

- **Training:** the forward pass is the same integer arithmetic the hardware performs.
- **Compiler:** greedy common-subexpression elimination (CSE) reuses partial sums across a whole layer.
- **Verilog:** bit-serial or bit-parallel, for two-layer MLPs only.

## Results

**Sharing works, if you count the right thing.** On a 256-64-10 MNIST network (16x16 inputs), CSE
cuts two-input adds 3.7x. In the bit-parallel design that cuts LUTs 2.9x (113,144 to 39,080). Over
nine design variants, full-adder bits track LUT count (r = 0.995) far better than add count does (r = 0.48).
Those figures are for an early model at 93.1% accuracy. The current training defaults reach 96.9%, where
CSE saves 2.8x in adds and the bit-parallel design needs 46,010 LUTs.

**Training for sharing did not help.** Two methods, a row-similarity reward and a learned block
codebook, both lost to plain L1 sparsity.

**It is not competitive for small FPGA classifiers.** On 28x28 MNIST:

| Design | Accuracy | LUTs | LUTs from |
|---|---|---|---|
| DWN (published) | 97.8% | 2,092 | Vivado, placed and routed |
| NeuraLUT-Assemble (published) | 97.9% | 5,070 | Vivado, placed and routed |
| This repo, 8-bit activations, hidden 128 | 96.2% | ~45,000 | estimated from full-adder bits |
| This repo, low-bit activations, hidden 128 | 94.9% | 17,812 | Yosys synthesis |

The tools differ, so treat the gap as approximate. It is still roughly an order of magnitude.

**For a small language model, ROM beats hardwired logic.** This is an analytic 45nm estimate for the
48.2M ternary weights in TriLM-99M, at 20 tokens/s:

| Weight storage | Area (mm²) | Dynamic energy (µJ/token) | With leakage (µJ/token) |
|---|---|---|---|
| Hardwired adder graph | 600 | 3.5 | 29,994 |
| 4-bit ROM + shared MACs | 23.1 | 35.7 | 1,193 |
| Ternary ROM + shared adders | 9.3 | 13.2 | 476 |

Hardwiring uses the least dynamic energy but about 65x the area of ternary ROM, so leakage dominates
unless the logic is power-gated. The advantage of ternary here is fewer bits per weight, not cheaper arithmetic.

## Limitations

- The area and energy figures for the language model come from a simple model with rough constants
  ([`energy_model.py`](tnn/energy_model.py)), not from synthesis or silicon. They exclude the
  embeddings, output head, attention and KV cache.
- No convolution, attention or model import, and no I/O wrapper for a real board.
- Some results use a single seed.

## Run it

Needs [Yosys](https://github.com/YosysHQ/yosys) and [Icarus Verilog](https://github.com/steveicarus/iverilog).
On macOS: `brew install yosys icarus-verilog`.

```bash
pip install -r requirements.txt
cd tnn
make test              # quick checks on random models, no dataset needed
make train stats sim   # train on MNIST, compile, and check the Verilog in simulation
make synth             # LUT counts for all five variants; can take hours
```

MNIST downloads on the first run. To reproduce the early 93.1% model:
`python3 train.py --lr 2e-3 --epochs 30 --bs 256`.

## More

- [`tnn/README.md`](tnn/README.md): full experiment log, including the negative results
- [`tnn/kws/README.md`](tnn/kws/README.md): keyword-spotting spec (not built)

## License

[MIT](LICENSE)
