"""Integer-only reference model. The hardware must match this bit-for-bit.

  acc1 = W1 . x            (x: uint8[256], W1: ternary [H,256])
  h    = clamp(acc1 >> s1, 0, 255)   (arithmetic shift; negatives -> 0)
  acc2 = W2 . h            (W2: ternary [10,H])  -> logits
  pred = first index of max(acc2)
"""
import numpy as np


def forward(model, x):
    x = x.astype(np.int64)
    acc1 = x @ model["w1"].astype(np.int64).T
    h = np.clip(acc1 >> int(model["s1"]), 0, 255)
    acc2 = h @ model["w2"].astype(np.int64).T
    return acc2, h


def predict(model, x):
    logits, _ = forward(model, x)
    return logits.argmax(axis=1)  # numpy argmax returns first max -> HW uses strict '>'


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}
