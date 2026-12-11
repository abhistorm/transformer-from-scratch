"""A decoder-only Transformer (GPT-style) implemented from scratch in NumPy.

Everything here is hand-written: scaled dot-product attention, multi-head
attention, sinusoidal positional encoding, layer normalisation, the
position-wise feed-forward network, residual connections, causal masking,
and the full backward pass (manual backpropagation through every component).
No autograd framework is used anywhere; gradients are derived and coded
explicitly, and ``tests/test_transformer.py`` verifies them against
numerical (finite-difference) gradients.

Conventions
-----------
Activations are float64 arrays of shape ``(batch, time, d_model)`` unless
noted otherwise. Parameters live in a flat ``dict`` mapping a string name
to an ndarray, which makes the optimiser, checkpointing and gradient
checking trivial.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Basic building blocks
# --------------------------------------------------------------------------

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along ``axis``."""
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def linear(x, weight, bias):
    """``x @ weight + bias`` for x of shape (B, T, D_in), via one 2-D GEMM."""
    b, t, d = x.shape
    return (x.reshape(b * t, d) @ weight + bias).reshape(b, t, -1)


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """Classic Vaswani et al. (2017) sinusoidal positional encoding.

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    Returns an array of shape ``(seq_len, d_model)``. It is fixed (not
    learned), so it needs no gradient.
    """
    position = np.arange(seq_len)[:, None]                     # (T, 1)
    div_term = np.exp(
        np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model)
    )                                                           # (D/2,)
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe


def causal_mask(seq_len: int) -> np.ndarray:
    """Additive causal mask of shape ``(seq_len, seq_len)``.

    Entry ``[i, j]`` is 0 when position ``i`` may attend to position ``j``
    (``j <= i``) and ``-1e9`` otherwise, so masked positions receive
    (numerically) zero attention weight after the softmax.
    """
    return np.triu(np.full((seq_len, seq_len), -1e9), k=1)


def scaled_dot_product_attention(q, k, v, mask=None):
    """Scaled dot-product attention: softmax(Q K^T / sqrt(d_k)) V.

    ``q``, ``k``, ``v`` have shape ``(..., T_q, d_k)``, ``(..., T_k, d_k)``
    and ``(..., T_k, d_v)``. ``mask`` (optional) is added to the scores
    before the softmax. Returns ``(output, attention_weights)``.
    """
    d_k = q.shape[-1]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d_k)
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


def layer_norm_forward(x, gamma, beta, eps=1e-5):
    """Layer normalisation over the last axis. Returns ``(y, cache)``."""
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mu) * inv_std
    y = gamma * x_hat + beta
    cache = (x, x_hat, mu, var, inv_std, gamma)
    return y, cache


def layer_norm_backward(dy, cache):
    """Gradient of layer norm w.r.t. ``x``, ``gamma`` and ``beta``."""
    x, x_hat, mu, var, inv_std, gamma = cache
    d = x.shape[-1]
    d_gamma = np.sum(dy * x_hat, axis=tuple(range(dy.ndim - 1)))
    d_beta = np.sum(dy, axis=tuple(range(dy.ndim - 1)))
    dx_hat = dy * gamma
    d_var = np.sum(
        dx_hat * (x - mu) * (-0.5) * (var + 1e-5) ** -1.5,
        axis=-1, keepdims=True,
    )
    d_mu = (
        np.sum(dx_hat * (-inv_std), axis=-1, keepdims=True)
        + d_var * np.mean(-2.0 * (x - mu), axis=-1, keepdims=True)
    )
    dx = dx_hat * inv_std + d_var * 2.0 * (x - mu) / d + d_mu / d
    return dx, d_gamma, d_beta


# --------------------------------------------------------------------------
# Transformer language model
# --------------------------------------------------------------------------

class TransformerLM:
    """Small decoder-only Transformer for character-level language modelling.

    Pre-norm residual blocks (LayerNorm before attention / feed-forward),
    which train more stably than the original post-norm layout at this
    scale. ``forward`` returns logits plus a cache; ``backward`` consumes
    the gradient w.r.t. the logits and returns gradients for every
    parameter, computed entirely by hand.
    """

    def __init__(self, vocab_size, d_model=64, n_layer=2, n_head=4,
                 d_ff=None, block_size=48, seed=0):
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layer = n_layer
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.d_ff = d_ff or 4 * d_model
        self.block_size = block_size

        rng = np.random.default_rng(seed)
        p = {}

        def w(*shape, scale=None):
            scale = scale if scale is not None else np.sqrt(2.0 / shape[0])
            return rng.normal(0.0, scale, size=shape)

        p["tok_emb"] = w(vocab_size, d_model, scale=0.02)
        for i in range(n_layer):
            pre = f"l{i}."
            p[pre + "ln1.g"] = np.ones(d_model)
            p[pre + "ln1.b"] = np.zeros(d_model)
            for name in ("wq", "wk", "wv", "wo"):
                p[pre + "attn." + name] = w(d_model, d_model)
                p[pre + "attn.b" + name[1]] = np.zeros(d_model)
            p[pre + "ln2.g"] = np.ones(d_model)
            p[pre + "ln2.b"] = np.zeros(d_model)
            p[pre + "ffn.w1"] = w(d_model, self.d_ff)
            p[pre + "ffn.b1"] = np.zeros(self.d_ff)
            p[pre + "ffn.w2"] = w(self.d_ff, d_model)
            p[pre + "ffn.b2"] = np.zeros(d_model)
        p["lnf.g"] = np.ones(d_model)
        p["lnf.b"] = np.zeros(d_model)
        p["head.w"] = w(d_model, vocab_size, scale=0.02)
        p["head.b"] = np.zeros(vocab_size)
        self.params = p

        self._pe = sinusoidal_positional_encoding(block_size, d_model)
        self._mask = causal_mask(block_size)

    # -- introspection -----------------------------------------------------
    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def config(self) -> dict:
        return dict(vocab_size=self.vocab_size, d_model=self.d_model,
                    n_layer=self.n_layer, n_head=self.n_head,
                    d_ff=self.d_ff, block_size=self.block_size)

    # -- forward -----------------------------------------------------------
    def forward(self, idx):
        """``idx``: int array ``(B, T)``. Returns ``(logits, cache)``."""
        p = self.params
        B, T = idx.shape
        D, H, dh = self.d_model, self.n_head, self.d_head
        if T > self.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.block_size}")

        x = p["tok_emb"][idx] + self._pe[:T]                    # (B, T, D)
        caches = []
        for i in range(self.n_layer):
            pre = f"l{i}."
            # --- multi-head self-attention (pre-norm) ---
            h, ln1_cache = layer_norm_forward(x, p[pre + "ln1.g"], p[pre + "ln1.b"])
            q = linear(h, p[pre + "attn.wq"], p[pre + "attn.bq"]).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            k = linear(h, p[pre + "attn.wk"], p[pre + "attn.bk"]).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            v = linear(h, p[pre + "attn.wv"], p[pre + "attn.bv"]).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            attn_out, attn_w = scaled_dot_product_attention(
                q, k, v, mask=self._mask[:T, :T])
            concat = attn_out.transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + linear(concat, p[pre + "attn.wo"], p[pre + "attn.bo"])

            # --- position-wise feed-forward (pre-norm) ---
            h2, ln2_cache = layer_norm_forward(x, p[pre + "ln2.g"], p[pre + "ln2.b"])
            hidden_pre = linear(h2, p[pre + "ffn.w1"], p[pre + "ffn.b1"])
            hidden = np.maximum(hidden_pre, 0.0)                # ReLU
            x = x + linear(hidden, p[pre + "ffn.w2"], p[pre + "ffn.b2"])

            caches.append(dict(ln1=ln1_cache, h=h, q=q, k=k, v=v,
                               attn_w=attn_w, concat=concat,
                               ln2=ln2_cache, h2=h2,
                               hidden_pre=hidden_pre, hidden=hidden))

        x_norm, lnf_cache = layer_norm_forward(x, p["lnf.g"], p["lnf.b"])
        logits = linear(x_norm, p["head.w"], p["head.b"])             # (B, T, V)
        cache = dict(idx=idx, blocks=caches, x_norm=x_norm, lnf=lnf_cache)
        return logits, cache

    # -- backward ----------------------------------------------------------
    def backward(self, dlogits, cache):
        """Manual backpropagation. Returns a grad dict mirroring ``params``."""
        p = self.params
        idx = cache["idx"]
        B, T = idx.shape
        D, H, dh = self.d_model, self.n_head, self.d_head
        grads = {name: np.zeros_like(val) for name, val in p.items()}

        # output head
        x_norm = cache["x_norm"]
        grads["head.w"] = x_norm.reshape(-1, D).T @ dlogits.reshape(-1, self.vocab_size)
        grads["head.b"] = np.sum(dlogits, axis=(0, 1))
        dx, grads["lnf.g"], grads["lnf.b"] = layer_norm_backward(
            (dlogits.reshape(-1, self.vocab_size) @ p["head.w"].T).reshape(B, T, D), cache["lnf"])

        for i in reversed(range(self.n_layer)):
            pre = f"l{i}."
            c = cache["blocks"][i]

            # --- feed-forward branch: x_out = x_in + FFN(LN2(x_in)) ---
            d_branch = dx
            grads[pre + "ffn.w2"] = c["hidden"].reshape(-1, self.d_ff).T @ d_branch.reshape(-1, D)
            grads[pre + "ffn.b2"] = np.sum(d_branch, axis=(0, 1))
            d_hidden = ((d_branch.reshape(-1, D) @ p[pre + "ffn.w2"].T).reshape(B, T, self.d_ff)) * (c["hidden_pre"] > 0)
            grads[pre + "ffn.w1"] = c["h2"].reshape(-1, D).T @ d_hidden.reshape(-1, self.d_ff)
            grads[pre + "ffn.b1"] = np.sum(d_hidden, axis=(0, 1))
            dh2, grads[pre + "ln2.g"], grads[pre + "ln2.b"] = \
                layer_norm_backward((d_hidden.reshape(-1, self.d_ff) @ p[pre + "ffn.w1"].T).reshape(B, T, D), c["ln2"])
            dx = dx + dh2                                       # residual

            # --- attention branch: x_out = x_in + Attn(LN1(x_in)) ---
            d_branch = dx
            grads[pre + "attn.wo"] = c["concat"].reshape(-1, D).T @ d_branch.reshape(-1, D)
            grads[pre + "attn.bo"] = np.sum(d_branch, axis=(0, 1))
            d_concat = (d_branch.reshape(-1, D) @ p[pre + "attn.wo"].T).reshape(B, T, D)          # (B, T, D)
            d_attn_out = d_concat.reshape(B, T, H, dh).transpose(0, 2, 1, 3)

            q, k, v, attn_w = c["q"], c["k"], c["v"], c["attn_w"]
            d_attn_w = d_attn_out @ np.swapaxes(v, -1, -2)      # (B,H,T,T)
            dv = np.swapaxes(attn_w, -1, -2) @ d_attn_out       # (B,H,T,dh)
            # softmax Jacobian: dS = A * (dA - sum(dA * A))
            d_scores = attn_w * (
                d_attn_w - np.sum(d_attn_w * attn_w, axis=-1, keepdims=True)
            ) / np.sqrt(dh)
            dq = d_scores @ k
            dk = np.swapaxes(d_scores, -1, -2) @ q

            # merge heads back: (B,H,T,dh) -> (B,T,D)
            dq = dq.transpose(0, 2, 1, 3).reshape(B, T, D)
            dk = dk.transpose(0, 2, 1, 3).reshape(B, T, D)
            dv = dv.transpose(0, 2, 1, 3).reshape(B, T, D)

            h = c["h"]
            for name, dproj in (("q", dq), ("k", dk), ("v", dv)):
                grads[pre + f"attn.w{name}"] = h.reshape(-1, D).T @ dproj.reshape(-1, D)
                grads[pre + f"attn.b{name}"] = np.sum(dproj, axis=(0, 1))
            d_h = ((dq.reshape(-1, D) @ p[pre + "attn.wq"].T
                    + dk.reshape(-1, D) @ p[pre + "attn.wk"].T
                    + dv.reshape(-1, D) @ p[pre + "attn.wv"].T)
                   .reshape(B, T, D))
            dx_ln1, grads[pre + "ln1.g"], grads[pre + "ln1.b"] = \
                layer_norm_backward(d_h, c["ln1"])
            dx = dx + dx_ln1                                    # residual

        # token embedding (scatter-add; positional encoding is fixed)
        np.add.at(grads["tok_emb"], idx, dx)
        return grads

    # -- loss --------------------------------------------------------------
    def loss_and_grads(self, idx, targets):
        """Mean cross-entropy loss and gradients for one batch."""
        logits, cache = self.forward(idx)
        B, T, V = logits.shape
        probs = softmax(logits, axis=-1)
        # cross-entropy via log-sum-exp for stability
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        loss = -np.mean(np.take_along_axis(
            log_probs, targets[:, :, None], axis=2))
        dlogits = probs
        np.put_along_axis(dlogits, targets[:, :, None],
                          np.take_along_axis(dlogits, targets[:, :, None], axis=2) - 1.0,
                          axis=2)
        dlogits /= (B * T)
        return float(loss), self.backward(dlogits, cache)

    def loss_only(self, idx, targets) -> float:
        logits, _ = self.forward(idx)
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        return float(-np.mean(np.take_along_axis(
            log_probs, targets[:, :, None], axis=2)))

    # -- generation --------------------------------------------------------
    def generate(self, prompt_ids, max_new_tokens=200, temperature=0.8,
                 rng=None):
        """Autoregressive sampling with temperature. Returns list of ids."""
        rng = rng or np.random.default_rng()
        ids = list(prompt_ids)
        for _ in range(max_new_tokens):
            context = np.array([ids[-self.block_size:]])
            logits, _ = self.forward(context)
            next_logits = logits[0, -1] / max(temperature, 1e-8)
            probs = softmax(next_logits)
            ids.append(int(rng.choice(self.vocab_size, p=probs)))
        return ids

    def attention_weights(self, idx, layer=0):
        """Attention weights ``(n_head, T, T)`` for a single sequence."""
        _, cache = self.forward(np.asarray(idx)[None, :])
        return cache["blocks"][layer]["attn_w"][0]

    # -- checkpointing -----------------------------------------------------
    def save(self, path):
        np.savez(path, **{k: v.astype(np.float32)
                          for k, v in self.params.items()})

    def load(self, path):
        with np.load(path) as data:
            for name in self.params:
                self.params[name] = data[name].astype(np.float64)
