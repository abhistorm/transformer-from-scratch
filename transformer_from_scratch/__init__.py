"""Transformer from scratch in pure NumPy (manual backpropagation)."""

from .model import (
    TransformerLM,
    causal_mask,
    layer_norm_forward,
    scaled_dot_product_attention,
    sinusoidal_positional_encoding,
    softmax,
)
from .data import CharTokenizer, build_corpus, get_batch
from .train import Adam, train, evaluate

__all__ = [
    "TransformerLM", "causal_mask", "layer_norm_forward",
    "scaled_dot_product_attention", "sinusoidal_positional_encoding",
    "softmax", "CharTokenizer", "build_corpus", "get_batch",
    "Adam", "train", "evaluate",
]
