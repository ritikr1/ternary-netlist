PY ?= python3
MODEL ?= build/model.npz

all: train stats sim synth

train:            ## ternary QAT -> build/model.npz (add ARGS="--fanin 48 --thresh 0.7" etc.)
	$(PY) train.py --out $(MODEL) $(ARGS)

stats:            ## adds + FA-bit cost per mode, bit-serial and bit-parallel inputs
	$(PY) compiler.py $(MODEL)
	$(PY) compiler.py $(MODEL) --in-max 255

test:             ## fast checks on random models (no dataset or training needed)
	$(PY) test_pipeline.py

sim:              ## Icarus simulation, bit-exact vs golden.py on full test set
	$(PY) run_sim.py --model $(MODEL) --arch serial --mode cse -n 10000
	$(PY) run_sim.py --model $(MODEL) --arch serial --mode naive -n 2000
	$(PY) run_sim.py --model $(MODEL) --arch parallel --mode cse_bits -n 10000
	$(PY) run_sim.py --model $(MODEL) --arch parallel --mode naive -n 2000

synth:            ## Yosys xc7 LUT/FF estimate, serial+parallel x naive/cse
	$(PY) synth.py --model $(MODEL)

sweep:            ## calibration: does FA-bit cost predict LUTs? -> build/sweep.csv
	$(PY) synth.py --model $(MODEL) --sweep

pareto:           ## co-training sweep: accuracy vs FA-bits over knobs x 3 seeds (~5 min)
	$(PY) pareto.py

verilog:
	$(PY) emit_verilog.py --model $(MODEL) --mode cse --out build/tnn_top.v

.PHONY: all train stats test sim synth sweep pareto verilog
