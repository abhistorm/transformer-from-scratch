"""Training loop: Adam optimiser + periodic train/val loss evaluation."""

from __future__ import annotations

import time

import numpy as np

from .data import get_batch


class Adam:
    """Adam optimiser (Kingma & Ba, 2015) over a flat parameter dict."""

    def __init__(self, params, lr=3e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        self.lr, self.betas, self.eps = lr, betas, eps
        self.weight_decay = weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, lr=None):
        self.t += 1
        lr = self.lr if lr is None else lr
        b1, b2 = self.betas
        for k in params:
            g = grads[k]
            if self.weight_decay and params[k].ndim == 2:
                g = g + self.weight_decay * params[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_grads(grads, max_norm=1.0):
    """Global-norm gradient clipping. Returns the pre-clip norm."""
    total = np.sqrt(sum(np.sum(g * g) for g in grads.values()))
    if total > max_norm:
        scale = max_norm / total
        for k in grads:
            grads[k] = grads[k] * scale
    return float(total)


def evaluate(model, data, block_size, batch_size=16, n_batches=10, seed=123):
    """Mean loss over fixed random batches (deterministic given ``seed``)."""
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block_size, batch_size, rng)
        losses.append(model.loss_only(x, y))
    return float(np.mean(losses))


def train(model, train_data, val_data, steps=1200, batch_size=24,
          lr=3e-3, eval_every=100, seed=0, log=print):
    """Train ``model`` in place. Returns a history dict of losses."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.params, lr=lr)
    history = {"step": [], "train_loss": [], "val_loss": []}

    def record(step):
        tr = evaluate(model, train_data, model.block_size)
        va = evaluate(model, val_data, model.block_size)
        history["step"].append(step)
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        if log:
            log(f"step {step:5d}  train loss {tr:.4f}  val loss {va:.4f}  "
                f"val ppl {np.exp(va):.2f}")
        return tr, va

    start = time.time()
    record(0)
    for step in range(1, steps + 1):
        x, y = get_batch(train_data, model.block_size, batch_size, rng)
        _, grads = model.loss_and_grads(x, y)
        clip_grads(grads, 1.0)
        # cosine decay to 10% of the initial learning rate
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        opt.step(model.params, grads, lr=lr_now)
        if step % eval_every == 0 or step == steps:
            record(step)
    history["train_seconds"] = time.time() - start
    return history
