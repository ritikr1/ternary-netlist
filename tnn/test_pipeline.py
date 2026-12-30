"""Fast regression tests on random models: no dataset, no training.

  python3 test_pipeline.py      # needs iverilog for the simulation tests
"""
import tempfile
import unittest

import numpy as np

import compiler
import golden
import run_sim
import train


def random_model(seed, therm=0, h_bits=8, bias=False, pixels=16, hidden=12):
    r = np.random.default_rng(seed)
    n_in = pixels * max(1, therm)
    p = [0.25, 0.5, 0.25]
    return {
        "w1": r.choice([-1, 0, 1], (hidden, n_in), p=p).astype(np.int8),
        "w2": r.choice([-1, 0, 1], (10, hidden), p=p).astype(np.int8),
        "s1": np.int64(1 if therm else 2),
        "b1": r.integers(-9, 10, hidden) if bias else np.zeros(hidden, np.int64),
        "therm": np.int64(therm),
        "h_bits": np.int64(h_bits),
    }


class Compiler(unittest.TestCase):
    def test_every_mode_matches_matrix_product(self):
        r = np.random.default_rng(0)
        W = r.choice([-1, 0, 1], (24, 48))
        W[3] = 0  # empty row
        x = r.integers(0, 256, (32, 48))
        for mode in compiler.MODES:
            for in_max in (1, 255):
                with self.subTest(mode=mode, in_max=in_max):
                    g = compiler.compile_layer(W, mode, in_max=in_max)
                    np.testing.assert_array_equal(g.evaluate(x), x @ W.T)


class Verilog(unittest.TestCase):
    def check(self, model, mode, arch):
        xs = np.random.default_rng(1).integers(0, 256, (40, 16)).astype(np.uint8)
        xs[0], xs[1] = 0, 255  # extremes
        with tempfile.TemporaryDirectory() as d:
            pred, _, logits = run_sim.simulate(model, xs, mode, arch, d)
        want, _ = golden.forward(model, xs)
        np.testing.assert_array_equal(logits, want)
        np.testing.assert_array_equal(pred, want.argmax(1))

    def test_8bit_model(self):
        for arch in ("serial", "parallel"):
            for mode in compiler.MODES:
                with self.subTest(arch=arch, mode=mode):
                    self.check(random_model(2), mode, arch)

    def test_low_bit_model_with_bias(self):
        for therm, h_bits in ((1, 1), (1, 2), (2, 2)):
            with self.subTest(therm=therm, h_bits=h_bits):
                self.check(random_model(3, therm, h_bits, bias=True), "cse_bits", "parallel")

    def test_serial_rejects_bias(self):
        with self.assertRaises(AssertionError):
            self.check(random_model(4, bias=True), "cse", "serial")


class Training(unittest.TestCase):
    def test_bias_is_learned_only_for_low_bit_models(self):
        # 8-bit models must stay bias-free or the bit-serial emitter rejects them.
        self.assertFalse(train.TernaryMLP(8, 0.5, 0, n_in=16).bias.requires_grad)
        self.assertTrue(train.TernaryMLP(8, 0.5, 0, n_in=16, therm=1, h_bits=2).bias.requires_grad)

    def test_forward_matches_integer_model(self):
        import torch
        torch.manual_seed(0)
        for therm, h_bits in ((0, 8), (1, 2)):
            with self.subTest(therm=therm, h_bits=h_bits):
                m = train.TernaryMLP(8, 0.5, 0, n_in=16, therm=therm, h_bits=h_bits)
                xs = np.random.default_rng(5).integers(0, 256, (32, 16)).astype(np.uint8)
                mdl = m.export()
                got = m(torch.tensor(golden.encode(mdl, xs)).float()) / torch.exp(m.temp)
                np.testing.assert_allclose(got.detach().numpy(), golden.forward(mdl, xs)[0], atol=1e-2)


if __name__ == "__main__":
    unittest.main()
