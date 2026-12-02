"""MNIST loader without torchvision. Downloads raw IDX files once, downsamples to 16x16 uint8."""
import gzip
import os
import urllib.request

import numpy as np

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
CACHE = os.path.join(os.path.dirname(__file__), "build", "mnist")


def _fetch(name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        print(f"downloading {name}")
        urllib.request.urlretrieve(MIRROR + name, path)
    with gzip.open(path, "rb") as f:
        return f.read()


def _images(raw):
    n = int.from_bytes(raw[4:8], "big")
    return np.frombuffer(raw, np.uint8, offset=16).reshape(n, 28, 28)


def _labels(raw):
    return np.frombuffer(raw, np.uint8, offset=8).astype(np.int64)


def downsample16(x):
    """28x28 -> pad to 32x32 -> 2x2 average pool -> 16x16, kept as uint8 (integer math only)."""
    x = np.pad(x.astype(np.uint16), ((0, 0), (2, 2), (2, 2)))
    x = x.reshape(-1, 16, 2, 16, 2).sum(axis=(2, 4))
    return (x >> 2).astype(np.uint8).reshape(-1, 256)


def load(res=16):
    """res=16: 16x16 (256 inputs, default); res=28: full MNIST (784 inputs)."""
    prep = downsample16 if res == 16 else (lambda x: x.reshape(-1, 784))
    tx = prep(_images(_fetch(FILES["train_x"])))
    ty = _labels(_fetch(FILES["train_y"]))
    vx = prep(_images(_fetch(FILES["test_x"])))
    vy = _labels(_fetch(FILES["test_y"]))
    return tx, ty, vx, vy
