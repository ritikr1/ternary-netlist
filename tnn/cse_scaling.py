"""CSE gain vs matrix size on a real ternary LM layer (TriLM 99M, layer 8 gate_proj, 1280x512).

  python3 cse_scaling.py 32 64 128 256 512      # rows to sample; 1024 rows takes ~30 min
Measured 2026-12-02: reduction 1.98x (32 rows) -> 2.45x (1024 rows); FA/nnz 4.05 -> 3.27.
"""
import sys
import time

import compiler
import trilm

LAYER = "model.layers.8.mlp.gate_proj.weight"
q = next(trilm.ternarize(w)[0] for n, w in trilm.tensors() if n == LAYER)
for R in [int(r) for r in sys.argv[1:]] or [32, 64, 128, 256]:
    sub, t = q[:R], time.time()
    n = compiler.compile_layer(sub, "naive").cost_bits(255)
    c = compiler.compile_layer(sub, "cse_bits", in_max=255).cost_bits(255)
    nnz = int((sub != 0).sum())
    print(f"rows {R:5d} x {q.shape[1]} | nnz {nnz:7d} | FA/nnz naive {n / nnz:5.2f} cse {c / nnz:5.2f} | "
          f"reduction {n / c:4.2f}x | {time.time() - t:6.1f}s", flush=True)
