# ternary-netlist

Edge inference chip research: compile **ternary** ({-1, 0, +1}) neural networks into
**wires and shared adder graphs**, with no weight memory, and co-train the model for that hardware.

- [`tnn/`](tnn/): stage-0 pipeline (MNIST MLP → hardwired Verilog, bit-exact sim, Yosys area). Run `cd tnn && make all`.
- [`tnn/kws/`](tnn/kws/README.md): stage-1 spec, keyword spotting live on a Zybo Z7.
