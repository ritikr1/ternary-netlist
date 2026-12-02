PY ?= python3
MODEL ?= build/model.npz

all: train stats sim synth

train:            ## ternary QAT -> build/model.npz (add ARGS="--fanin 48 --thresh 0.7" etc.)
	$(PY) train.py --epochs 30 --out $(MODEL) $(ARGS)

stats:            ## add counts, naive vs CSE (graph checked against matrix math)
	$(PY) compiler.py $(MODEL)

sim:              ## Icarus simulation, bit-exact vs golden.py on full test set
	$(PY) run_sim.py --model $(MODEL) --mode cse -n 10000
	$(PY) run_sim.py --model $(MODEL) --mode naive -n 2000

synth:            ## Yosys xc7 LUT/FF estimate (~2 min)
	$(PY) synth.py --model $(MODEL)

verilog:
	$(PY) emit_verilog.py --model $(MODEL) --mode cse --out build/tnn_top.v

.PHONY: all train stats sim synth verilog
