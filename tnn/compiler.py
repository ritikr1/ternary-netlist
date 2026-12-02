"""Ternary matrix -> adder graph compiler (ideas 1 + 2).

A layer y = W x with W in {-1,0,+1} is a set of rows, each a signed set of input
signals. 'naive' sums each row independently. 'cse' greedily extracts a shared
signed pair across rows (Hartley/Paar-style multiple-constant multiplication)
into a new node, until nothing is worth sharing.

Two greedy objectives:
  score="count"  most frequent pair first (minimizes two-input add count)
  score="bits"   largest full-adder-bit saving first, stop when no pair saves bits.
                 This is the hardware-relevant one: cost depends on operand widths,
                 and with bit-serial (1-bit) inputs a row is a cheap popcount.

Graph format:
  n_inputs : signals 0..n_inputs-1 are layer inputs, each in [0, in_max]
  nodes    : list of (a, b, rel); node id = n_inputs + index; value = a + rel*b
  rows     : list of dict {signal_id: sign}; output_j = sum(sign * signal)
"""
import heapq
from collections import defaultdict
from itertools import combinations

import numpy as np


def bits_for(lo, hi):
    """Signed two's-complement width able to hold [lo, hi]."""
    w = 1
    while not (-(1 << (w - 1)) <= lo and hi <= (1 << (w - 1)) - 1):
        w += 1
    return w


def _node_range(ra, rb, rel):
    return (ra[0] + rb[0], ra[1] + rb[1]) if rel > 0 else (ra[0] - rb[1], ra[1] - rb[0])


class Graph:
    def __init__(self, n_inputs, nodes, rows):
        self.n_inputs, self.nodes, self.rows = n_inputs, nodes, rows

    def adds(self):
        """Two-input add/sub count: shared nodes + per-row adder trees."""
        return len(self.nodes) + sum(max(len(r) - 1, 0) for r in self.rows)

    def ranges(self, in_max):
        rng = [(0, in_max)] * self.n_inputs
        for a, b, rel in self.nodes:
            rng.append(_node_range(rng[a], rng[b], rel))
        return rng

    def cost_bits(self, in_max):
        """Full-adder-bit estimate.

        A shared node costs its output width. A row is a multi-operand sum, built
        as a compressor tree: about one full adder per operand bit, so it costs the
        sum of its operand widths (a 1-bit operand costs 1). Inputs are unsigned
        so they contribute their unsigned width.
        """
        rng = self.ranges(in_max)
        iw = max(1, int(in_max).bit_length())
        w = [iw] * self.n_inputs + [bits_for(*r) for r in rng[self.n_inputs:]]
        return sum(w[self.n_inputs:]) + sum(w[s] for r in self.rows for s in r)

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


def naive(W, **_):
    return Graph(W.shape[1], [], rows_from_matrix(W))


def _key(a, sa, b, sb):
    if a > b:
        a, sa, b, sb = b, sb, a, sa
    return (a, b, sa * sb)


def cse(W, score="count", in_max=1, max_nodes=None, verbose=False):
    return _cse_rows(W.shape[1], rows_from_matrix(W), [], score, in_max, max_nodes, verbose)


def _cse_rows(n_in, rows, nodes, score="count", in_max=1, max_nodes=None, verbose=False):
    """Greedy pair CSE over rows that may already reference existing nodes."""
    iw = max(1, int(in_max).bit_length())
    rng = [(0, in_max)] * n_in
    for a, b, rel in nodes:
        rng.append(_node_range(rng[a], rng[b], rel))
    width = [iw] * n_in + [bits_for(*r) for r in rng[n_in:]]  # operand width per signal
    max_nodes = None if max_nodes is None else len(nodes) + max_nodes

    pairs = defaultdict(set)  # key -> set of row indices containing that signed pair
    for j, r in enumerate(rows):
        for (a, sa), (b, sb) in combinations(sorted(r.items()), 2):
            pairs[_key(a, sa, b, sb)].add(j)

    def value(k):
        c = len(pairs.get(k, ()))
        if c < 2:
            return None
        if score == "count":
            return c
        a, b, rel = k
        wn = bits_for(*_node_range(rng[a], rng[b], rel))
        saving = c * (width[a] + width[b] - wn) - wn  # rows shrink, node costs wn once
        return saving if saving > 0 else None

    heap = [(-v, k) for k in pairs if (v := value(k)) is not None]
    heapq.heapify(heap)

    while heap and (max_nodes is None or len(nodes) < max_nodes):
        negv, k = heapq.heappop(heap)
        v = value(k)
        if v is None:
            continue
        if v != -negv:  # stale entry; re-queue with current value
            heapq.heappush(heap, (-v, k))
            continue
        a, b, rel = k
        n = n_in + len(nodes)
        nodes.append((a, b, rel))
        rng.append(_node_range(rng[a], rng[b], rel))
        width.append(bits_for(*rng[-1]))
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
            vv = value(kk)
            if vv is not None:
                heapq.heappush(heap, (-vv, kk))
            elif not pairs[kk]:
                del pairs[kk]
        if verbose and len(nodes) % 500 == 0:
            print(f"  cse: {len(nodes)} shared nodes")
    return Graph(n_in, nodes, rows)


def _tree(terms, nodes, n_in):
    """Balanced pair tree over signed terms; returns (signal, sign) of the sum."""
    terms = list(terms)
    while len(terms) > 1:
        nxt = []
        for i in range(0, len(terms) - 1, 2):
            (a, sa), (b, sb) = terms[i], terms[i + 1]
            nodes.append((a, b, sa * sb))
            nxt.append((n_in + len(nodes) - 1, sa))
        if len(terms) % 2:
            nxt.append(terms[-1])
        terms = nxt
    return terms[0]


def block_cse(W, block=16, score="bits", in_max=1, max_nodes=None, **_):
    """Block-structured compile (learned T-MAC in hardware).

    1. In each block of `block` inputs, collect the distinct row sub-patterns (up to sign).
    2. Share adds among those patterns (pair CSE), then reduce each to ONE signal.
    3. Rows sum their +/- pattern signals; finish with pair CSE across rows.
    """
    H, N = W.shape
    n_in, nodes = N, []
    pat_rows, pat_of = [], {}  # pattern sub-rows (input terms); (block, key) -> pattern idx
    use = [[] for _ in range(H)]  # per row: (pattern idx, sign)
    for b0 in range(0, N, block):
        sub = W[:, b0:b0 + block]
        for r in range(H):
            nz = np.nonzero(sub[r])[0]
            if not len(nz):
                continue
            f = int(sub[r, nz[0]])
            key = (b0, tuple(int(v) * f for v in sub[r]))
            if key not in pat_of:
                pat_of[key] = len(pat_rows)
                pat_rows.append({b0 + int(i): int(sub[r, i]) * f for i in nz})
            use[r].append((pat_of[key], f))
    g = _cse_rows(n_in, pat_rows, nodes, score, in_max)  # share inside/among patterns
    nodes = g.nodes
    sig = [_tree(sorted(pr.items()), nodes, n_in) for pr in g.rows]  # pattern -> (signal, sign)
    rows = []
    for r in range(H):
        row = {}
        for pi, f in use[r]:
            s_, sg = sig[pi]
            row[s_] = row.get(s_, 0) + f * sg
        rows.append({k: v for k, v in row.items() if v})
        assert all(abs(v) == 1 for v in rows[-1].values())
    return _cse_rows(n_in, rows, nodes, score, in_max, max_nodes)


MODES = {
    "naive": lambda W, **kw: naive(W),
    "cse": lambda W, **kw: cse(W, score="count", **kw),
    "cse_bits": lambda W, **kw: cse(W, score="bits", **kw),
    "block16": lambda W, **kw: block_cse(W, block=16, **{k: v for k, v in kw.items() if k != "score"}),
    "block8": lambda W, **kw: block_cse(W, block=8, **{k: v for k, v in kw.items() if k != "score"}),
}


def compile_layer(W, mode, **kw):
    return MODES[mode](np.asarray(W), **kw)


if __name__ == "__main__":
    import argparse
    import golden

    p = argparse.ArgumentParser(description="Report add counts and FA-bit cost for a trained model")
    p.add_argument("model", nargs="?", default="build/model.npz")
    p.add_argument("--in-max", type=int, default=1, help="1 = bit-serial inputs, 255 = bit-parallel 8-bit")
    a = p.parse_args()
    m = golden.load(a.model)
    tot = defaultdict(lambda: [0, 0])
    for name in ("w1", "w2"):
        W = m[name]
        for mode in MODES:
            g = compile_layer(W, mode, in_max=a.in_max)
            x = np.random.randint(0, 256, (64, W.shape[1]))
            assert (g.evaluate(x) == x @ W.astype(np.int64).T).all(), "graph mismatch"
            fa = g.cost_bits(a.in_max)
            tot[mode][0] += g.adds()
            tot[mode][1] += fa
            print(f"{name} {W.shape} {mode:8s}: adds {g.adds():6d}  FA-bits {fa:7d}  "
                  f"shared {len(g.nodes):5d}  depth {g.depth()}")
    base = tot["naive"]
    for mode, (ad, fa) in tot.items():
        print(f"TOTAL {mode:8s}: adds {ad:6d} ({base[0] / ad:.2f}x)  FA-bits {fa:7d} ({base[1] / fa:.2f}x)")


def model_cost(model, mode="cse_bits"):
    """FA-bit cost of a whole model in bit-parallel form, using each layer's real input range."""
    import golden
    return (compile_layer(model["w1"], mode, in_max=golden.in_max(model)).cost_bits(golden.in_max(model))
            + compile_layer(model["w2"], mode, in_max=golden.h_max(model)).cost_bits(golden.h_max(model)))
