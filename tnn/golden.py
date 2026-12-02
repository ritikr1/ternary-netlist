"""Integer-only reference model. The hardware must match this bit-for-bit.

  x    = encode(pixels)    raw uint8 (therm=0) or thermometer bits (therm=T: T bits/pixel)
  acc1 = W1 . x            (W1: ternary [H, n_in])
  h    = clamp((acc1 + b1) >> s1, 0, 2^h_bits - 1)   (arithmetic shift; negatives -> 0)
  acc2 = W2 . h            (W2: ternary [10, H])  -> logits
  pred = first index of max(acc2)

Older models without therm/h_bits/b1 keys default to raw 8-bit input, 8-bit hidden, no bias.
"""
import numpy as np


def therm(model):
    return int(model.get("therm", 0))


def h_max(model):
    return (1 << int(model.get("h_bits", 8))) - 1


def bias(model):
    return model.get("b1", np.zeros(model["w1"].shape[0], np.int64)).astype(np.int64)


def thresholds(T):
    return [(256 * (k + 1)) // (T + 1) for k in range(T)]


def encode(model, x):
    """Pixels uint8 [B, P] -> layer-1 input codes [B, n_in] (int64)."""
    x = x.astype(np.int64)
    T = therm(model)
    if T == 0:
        return x
    return np.concatenate([(x >= t).astype(np.int64) for t in thresholds(T)], axis=1)  # [B, T*P]


def in_max(model):
    return 1 if therm(model) else 255


def forward(model, x):
    c = encode(model, x)
    acc1 = c @ model["w1"].astype(np.int64).T
    h = np.clip((acc1 + bias(model)) >> int(model["s1"]), 0, h_max(model))
    acc2 = h @ model["w2"].astype(np.int64).T
    return acc2, h


def predict(model, x):
    logits, _ = forward(model, x)
    return logits.argmax(axis=1)  # numpy argmax returns first max -> HW uses strict '>'


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}
