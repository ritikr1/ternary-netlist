"""Ternary matrix -> adder graph compiler (ideas 1 + 2).

A layer y = W x with W in {-1,0,+1} is a set of rows, each a signed set of input
signals. 'naive' sums each row independently. 'cse' greedily extracts the most
common signed pair across all rows (Hartley/Paar-style multiple-constant
multiplication) into a shared node, until no pair occurs twice.

Graph format:
  n_inputs : signals 0..n_inputs-1 are layer inputs
  nodes    : list of (a, b, rel); node id = n_inputs + index; value = a + rel*b
  rows     : list of dict {signal_id: sign}; output_j = sum(sign * signal)
"""
import heapq
from collections import defaultdict
from itertools import combinations

import numpy as np


class Graph:
    def __init__(self, n_inputs, nodes, rows):
        self.n_inputs, self.nodes, self.rows = n_inputs, nodes, rows

    def adds(self):
        """Two-input add/sub count: shared nodes + per-row adder trees."""
        return len(self.nodes) + sum(max(len(r) - 1, 0) for r in self.rows)

    def evaluate(self, x):
        """Reference evaluation of the graph (x: int array [batch, n_inputs])."""
        vals = [x[:, i].astype(np.int64) for i in range(self.n_inputs)]
        for a, b, rel in self.nodes:
            vals.append(vals[a] + rel * vals[b])
        out = np.zeros((x.shape[0], len(self.rows)), np.int64)
        for j, r in enumerate(self.rows):
            for s, sg in r.items():
                out[:, j] += sg * vals[s]
        return out

    def depth(self):
        d = [0] * self.n_inputs
        for a, b, _ in self.nodes:
            d.append(max(d[a], d[b]) + 1)
        return max((max(d[s] for s in r) + int(np.ceil(np.log2(len(r)))) for r in self.rows if r),
                   default=0)


def rows_from_matrix(W):
    return [{int(i): int(W[j, i]) for i in np.nonzero(W[j])[0]} for j in range(W.shape[0])]


def naive(W):
    return Graph(W.shape[1], [], rows_from_matrix(W))


def _key(a, sa, b, sb):
    if a > b:
        a, sa, b, sb = b, sb, a, sa
    return (a, b, sa * sb)


def cse(W, min_count=2, verbose=False):
    n_in = W.shape[1]
    rows = rows_from_matrix(W)
    nodes = []
    pairs = defaultdict(set)  # key -> set of row indices containing that signed pair
    for j, r in enumerate(rows):
        for (a, sa), (b, sb) in combinations(sorted(r.items()), 2):
            pairs[_key(a, sa, b, sb)].add(j)
    heap = [(-len(s), k) for k, s in pairs.items() if len(s) >= min_count]
    heapq.heapify(heap)

    while heap:
        negc, k = heapq.heappop(heap)
        cur = len(pairs.get(k, ()))
        if cur < min_count:
            continue
        if cur != -negc:  # stale entry; re-queue with current count
            heapq.heappush(heap, (-cur, k))
            continue
        a, b, rel = k
        n = n_in + len(nodes)
        nodes.append((a, b, rel))
        touched = set()
        for j in list(pairs[k]):
            r = rows[j]
            sa = r[a]
            for t, st in r.items():  # drop every pair in row j involving a or b
                for u in (a, b):
                    if t != u:
                        kk = _key(u, r[u], t, st)
                        pairs[kk].discard(j)
                        touched.add(kk)
            del r[a], r[b]
            for t, st in r.items():
                kk = _key(n, sa, t, st)
                pairs[kk].add(j)
                touched.add(kk)
            r[n] = sa
        for kk in touched:
            c = len(pairs[kk])
            if c >= min_count:
                heapq.heappush(heap, (-c, kk))
            elif c == 0:
                del pairs[kk]
        if verbose and len(nodes) % 500 == 0:
            print(f"  cse: {len(nodes)} shared nodes")
    return Graph(n_in, nodes, rows)


def compile_layer(W, mode):
    return {"naive": naive, "cse": cse}[mode](np.asarray(W))


if __name__ == "__main__":
    import argparse
    import golden

    p = argparse.ArgumentParser(description="Report add counts for a trained model")
    p.add_argument("model", nargs="?", default="build/model.npz")
    a = p.parse_args()
    m = golden.load(a.model)
    tot = {}
    for name in ("w1", "w2"):
        W = m[name]
        for mode in ("naive", "cse"):
            g = compile_layer(W, mode)
            x = np.random.randint(0, 256, (64, W.shape[1]))
            assert (g.evaluate(x) == x @ W.astype(np.int64).T).all(), "graph mismatch"
            tot[mode] = tot.get(mode, 0) + g.adds()
            print(f"{name} {W.shape} {mode:5s}: adds {g.adds():6d}  shared nodes {len(g.nodes):5d}  "
                  f"depth {g.depth()}")
    print(f"TOTAL adds naive {tot['naive']}  cse {tot['cse']}  "
          f"reduction {tot['naive'] / tot['cse']:.2f}x")
