"""Load TriLM (SpectraSuite, 'Unpacked' fp16 safetensors) without the safetensors package.

Exposes ternary linear layers as int8 {-1,0,+1} matrices plus their fp scales.
"""
import json
import struct

import numpy as np

PATH = "build/trilm99m/model.safetensors"


def tensors(path=PATH):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            f.seek(base + s)
            dt = {"F16": np.float16, "F32": np.float32, "BF16": None}[meta["dtype"]]
            yield name, np.frombuffer(f.read(e - s), dtype=dt).reshape(meta["shape"])


def ternarize(w):
    """Unpacked TriLM weights are scale * {-1,0,+1} (scale per tensor or per row)."""
    w = w.astype(np.float32)
    q = np.sign(w).astype(np.int8)
    mags = np.abs(w[w != 0])
    return q, (np.unique(np.round(mags, 6))[:8] if mags.size else np.array([]))


if __name__ == "__main__":
    tot = tern = 0
    for name, w in tensors():
        tot += w.size
        if w.ndim == 2 and "proj" in name:
            q, mags = ternarize(w)
            tern += w.size
            if "layers.0." in name or "layers.15." in name:
                print(f"{name:45s} {str(w.shape):14s} zeros {np.mean(q == 0):.2f}  distinct |w| {len(mags)} e.g. {mags[:3]}")
        elif "layers" not in name:
            print(f"{name:45s} {str(w.shape):14s} (not ternary)")
    print(f"total params {tot / 1e6:.1f}M, ternary linear {tern / 1e6:.1f}M")
