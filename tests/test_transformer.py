"""Unit tests for the from-scratch Transformer (stdlib unittest).

Run with:  python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

from transformer_from_scratch import (
    CharTokenizer, TransformerLM, build_corpus, causal_mask,
    layer_norm_forward, scaled_dot_product_attention,
    sinusoidal_positional_encoding, softmax,
)
from transformer_from_scratch.model import layer_norm_backward


class TestSoftmax(unittest.TestCase):
    def test_rows_sum_to_one(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(5, 17)) * 4
        p = softmax(x, axis=-1)
        np.testing.assert_allclose(p.sum(axis=-1), np.ones(5), atol=1e-12)

    def test_numerically_stable_for_large_logits(self):
        p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
        self.assertEqual(int(np.argmax(p)), 1)


class TestPositionalEncoding(unittest.TestCase):
    def test_shape(self):
        pe = sinusoidal_positional_encoding(24, 32)
        self.assertEqual(pe.shape, (24, 32))

    def test_position_zero_is_sin0_cos0_pattern(self):
        pe = sinusoidal_positional_encoding(10, 16)
        np.testing.assert_allclose(pe[0, 0::2], 0.0, atol=1e-12)  # sin(0)
        np.testing.assert_allclose(pe[0, 1::2], 1.0, atol=1e-12)  # cos(0)

    def test_known_values(self):
        # PE(1, 0) = sin(1), PE(1, 1) = cos(1), PE(2, 0) = sin(2)
        pe = sinusoidal_positional_encoding(4, 8)
        self.assertAlmostEqual(pe[1, 0], np.sin(1.0), places=12)
        self.assertAlmostEqual(pe[1, 1], np.cos(1.0), places=12)
        self.assertAlmostEqual(pe[2, 0], np.sin(2.0), places=12)

    def test_bounded(self):
        pe = sinusoidal_positional_encoding(128, 64)
        self.assertTrue(np.all(np.abs(pe) <= 1.0))


class TestAttention(unittest.TestCase):
    def test_output_and_weight_shapes(self):
        rng = np.random.default_rng(1)
        q = rng.normal(size=(2, 4, 6, 8))   # (B, H, T, d_k)
        k = rng.normal(size=(2, 4, 6, 8))
        v = rng.normal(size=(2, 4, 6, 8))
        out, w = scaled_dot_product_attention(q, k, v, mask=causal_mask(6))
        self.assertEqual(out.shape, (2, 4, 6, 8))
        self.assertEqual(w.shape, (2, 4, 6, 6))

    def test_attention_rows_sum_to_one(self):
        rng = np.random.default_rng(2)
        q, k, v = (rng.normal(size=(3, 7, 8)) for _ in range(3))
        _, w = scaled_dot_product_attention(q, k, v, mask=causal_mask(7))
        np.testing.assert_allclose(w.sum(axis=-1), np.ones((3, 7)), atol=1e-10)

    def test_causal_mask_blocks_future(self):
        rng = np.random.default_rng(3)
        q, k, v = (rng.normal(size=(5, 8)) for _ in range(3))
        _, w = scaled_dot_product_attention(q, k, v, mask=causal_mask(5))
        # strictly-upper-triangular weights must be (numerically) zero
        upper = np.triu(np.ones((5, 5), dtype=bool), k=1)
        self.assertTrue(np.all(w[upper] < 1e-12))
        self.assertTrue(np.all(w[~upper] > 0))

    def test_causal_mask_values(self):
        m = causal_mask(4)
        self.assertEqual(m[0, 0], 0.0)
        self.assertLess(m[0, 1], -1e8)
        self.assertEqual(m[3, 0], 0.0)


class TestLayerNorm(unittest.TestCase):
    def test_output_mean_zero_var_one(self):
        rng = np.random.default_rng(4)
        x = rng.normal(loc=5.0, scale=3.0, size=(4, 9, 32))
        y, _ = layer_norm_forward(x, np.ones(32), np.zeros(32))
        np.testing.assert_allclose(y.mean(axis=-1), 0.0, atol=1e-10)
        np.testing.assert_allclose(y.var(axis=-1), 1.0, atol=1e-4)

    def test_gamma_beta_applied(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0]])
        y, _ = layer_norm_forward(x, np.full(4, 2.0), np.full(4, 0.5))
        self.assertAlmostEqual(float(y.mean()), 0.5, places=10)
        self.assertAlmostEqual(float(y.var()), 4.0, places=4)

    def test_backward_gradient_check(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(3, 8))
        gamma, beta = rng.normal(size=8), rng.normal(size=8)
        dy = rng.normal(size=(3, 8))
        _, cache = layer_norm_forward(x, gamma, beta)
        dx, d_gamma, d_beta = layer_norm_backward(dy, cache)
        eps = 1e-6
        for arr, grad in ((x, dx), (gamma, d_gamma), (beta, d_beta)):
            for ix in [tuple(rng.integers(0, s) for s in arr.shape)
                       for _ in range(5)]:
                old = arr[ix]
                arr[ix] = old + eps
                lp = np.sum(layer_norm_forward(x, gamma, beta)[0] * dy)
                arr[ix] = old - eps
                lm = np.sum(layer_norm_forward(x, gamma, beta)[0] * dy)
                arr[ix] = old
                numeric = (lp - lm) / (2 * eps)
                self.assertAlmostEqual(numeric, grad[ix], places=5)


class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = TransformerLM(vocab_size=13, d_model=16, n_layer=2,
                                   n_head=4, block_size=10, seed=3)
        self.rng = np.random.default_rng(6)

    def test_forward_shape(self):
        idx = self.rng.integers(0, 13, size=(2, 10))
        logits, _ = self.model.forward(idx)
        self.assertEqual(logits.shape, (2, 10, 13))

    def test_future_tokens_do_not_change_past_logits(self):
        idx = self.rng.integers(0, 13, size=(1, 10))
        logits_a, _ = self.model.forward(idx)
        idx_changed = idx.copy()
        idx_changed[0, 7:] = (idx_changed[0, 7:] + 1) % 13
        logits_b, _ = self.model.forward(idx_changed)
        # positions < 7 cannot see the changed future tokens
        np.testing.assert_allclose(logits_a[0, :7], logits_b[0, :7], atol=1e-10)
        self.assertFalse(np.allclose(logits_a[0, 7:], logits_b[0, 7:]))

    def test_full_backward_gradient_check(self):
        """Every parameter tensor: analytic vs finite-difference gradient."""
        x = self.rng.integers(0, 13, size=(2, 8))
        y = self.rng.integers(0, 13, size=(2, 8))
        _, grads = self.model.loss_and_grads(x, y)
        eps = 1e-6
        for name, p in self.model.params.items():
            for _ in range(min(4, p.size)):
                ix = tuple(int(self.rng.integers(0, s)) for s in p.shape)
                old = p[ix]
                p[ix] = old + eps
                lp = self.model.loss_only(x, y)
                p[ix] = old - eps
                lm = self.model.loss_only(x, y)
                p[ix] = old
                numeric = (lp - lm) / (2 * eps)
                rel = abs(numeric - grads[name][ix]) / (
                    abs(numeric) + abs(grads[name][ix]) + 1e-8)
                self.assertLess(rel, 1e-4, f"{name}{ix}: {numeric} vs "
                                            f"{grads[name][ix]}")

    def test_gradients_cover_all_parameters(self):
        x = self.rng.integers(0, 13, size=(2, 8))
        y = self.rng.integers(0, 13, size=(2, 8))
        loss, grads = self.model.loss_and_grads(x, y)
        self.assertEqual(set(grads), set(self.model.params))
        for name in grads:
            self.assertEqual(grads[name].shape, self.model.params[name].shape)
        self.assertGreater(loss, 0)

    def test_initial_loss_near_log_vocab(self):
        x = self.rng.integers(0, 13, size=(4, 10))
        y = self.rng.integers(0, 13, size=(4, 10))
        loss = self.model.loss_only(x, y)
        self.assertAlmostEqual(loss, np.log(13), delta=0.6)

    def test_generate_length_and_range(self):
        ids = self.model.generate([1, 2, 3], max_new_tokens=25,
                                  temperature=0.8,
                                  rng=np.random.default_rng(0))
        self.assertEqual(len(ids), 28)
        self.assertTrue(all(0 <= i < 13 for i in ids))

    def test_training_reduces_loss(self):
        from transformer_from_scratch.train import Adam, clip_grads
        data = np.tile(np.arange(13), 400)  # learnable repeating pattern
        from transformer_from_scratch import get_batch
        opt = Adam(self.model.params, lr=5e-3)
        losses = []
        for _ in range(40):
            x, y = get_batch(data, 10, 8, self.rng)
            loss, grads = self.model.loss_and_grads(x, y)
            clip_grads(grads)
            opt.step(self.model.params, grads)
            losses.append(loss)
        self.assertLess(np.mean(losses[-5:]), np.mean(losses[:5]))


class TestData(unittest.TestCase):
    def test_corpus_and_tokenizer_roundtrip(self):
        text = build_corpus(n_sentences=50)
        tok = CharTokenizer(text)
        self.assertEqual(tok.decode(tok.encode(text)), text)
        self.assertGreater(tok.vocab_size, 20)

    def test_corpus_is_deterministic(self):
        self.assertEqual(build_corpus(n_sentences=20),
                         build_corpus(n_sentences=20))


if __name__ == "__main__":
    unittest.main()
