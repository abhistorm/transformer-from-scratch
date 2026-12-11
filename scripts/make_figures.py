"""Generate the README figures from the real trained model and metrics.

    python scripts/make_figures.py

Produces docs/images/{architecture,training_loss,attention_heatmap,
positional_encoding}.png
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from generate import load_model                       # noqa: E402
from transformer_from_scratch import sinusoidal_positional_encoding  # noqa: E402

OUT = "docs/images"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


def architecture():
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    ax.set_xlim(0, 10.6); ax.set_ylim(4.6, 13.7); ax.axis("off")
    boxes = [
        (12.6, "Output logits  (B, T, vocab=30)", "#cfe3f7"),
        (11.7, "Linear head  64 → 30", "#e8eef5"),
        (10.8, "Final LayerNorm", "#e8eef5"),
        (9.7, "Transformer block × 2", "#f7dccf"),
        (8.9, "  x + FFN(LayerNorm(x))     FFN: 64 → 256 → 64, ReLU", "#fdf0e7"),
        (8.1, "  x + MultiHeadAttn(LayerNorm(x))", "#fdf0e7"),
        (7.3, "  4 heads × d_head 16, causal mask, scaled dot-product", "#fdf0e7"),
        (6.2, "Token embedding (30 × 64)  +  sinusoidal positional encoding", "#d9ecd2"),
        (5.3, "Input characters  (B, T=32)", "#cfe3f7"),
    ]
    for y, label, color in boxes:
        ax.add_patch(FancyBboxPatch((0.7, y - 0.34), 8.6, 0.68,
                                    boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=color, edgecolor="#44546a"))
        ax.text(5, y, label, ha="center", va="center", fontsize=10.5)
    for (y1, *_), (y2, *_) in zip(boxes[1:], boxes):
        ax.add_patch(FancyArrowPatch((5, y1 + 0.36), (5, y2 - 0.36),
                                     arrowstyle="-|>", mutation_scale=14,
                                     color="#44546a"))
    ax.annotate("residual\nconnections", xy=(9.35, 8.5), xytext=(9.45, 8.5),
                fontsize=9, color="#44546a", va="center")
    ax.set_title("Decoder-only Transformer implemented from scratch in NumPy\n"
                 "d_model=64, 2 layers, 4 heads, d_ff=256, 103,966 parameters",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/architecture.png", bbox_inches="tight")
    plt.close(fig)


def training_loss():
    with open("checkpoints/metrics.json") as f:
        m = json.load(f)
    h = m["history"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(h["step"], h["train_loss"], marker="o", ms=3, label="train loss")
    ax.plot(h["step"], h["val_loss"], marker="s", ms=3, label="validation loss")
    ax.axhline(np.log(m["config"]["vocab_size"]), ls="--", color="grey",
               label=f"random guessing  ln(30) = {np.log(30):.2f}")
    ax.set_xlabel("training step (batch 16 x 32 chars)")
    ax.set_ylabel("cross-entropy loss (nats / character)")
    ax.set_title("Training loss — manual backprop + Adam, pure NumPy")
    ax.legend(); ax.grid(alpha=0.3)
    for x, y in ((h["step"][0], h["val_loss"][0]),
                 (h["step"][-1], h["val_loss"][-1])):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(4, 6), fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/training_loss.png", bbox_inches="tight")
    plt.close(fig)


def attention_heatmap():
    model, tok = load_model()
    prompt = "the doctor checks the report"
    ids = tok.encode(prompt)
    weights = model.attention_weights(ids, layer=1)     # (H, T, T)
    chars = list(prompt)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.6))
    for head, ax in enumerate(axes.flat):
        im = ax.imshow(weights[head], cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(chars))); ax.set_xticklabels(chars, fontsize=7)
        ax.set_yticks(range(len(chars))); ax.set_yticklabels(chars, fontsize=7)
        ax.set_title(f"layer 2, head {head + 1}", fontsize=11)
        ax.set_xlabel("attends to (key position)", fontsize=9)
        ax.set_ylabel("query position", fontsize=9)
    fig.suptitle(f'Attention weights for "{prompt}"\n'
                 "(upper triangle is zero — causal mask)", fontsize=12)
    fig.colorbar(im, ax=axes, shrink=0.85, label="attention weight")
    fig.savefig(f"{OUT}/attention_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def positional_encoding():
    pe = sinusoidal_positional_encoding(32, 64)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    im = ax.imshow(pe, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xlabel("embedding dimension (64)")
    ax.set_ylabel("position in sequence (0-31)")
    ax.set_title("Sinusoidal positional encoding (fixed, not learned)")
    fig.colorbar(im, ax=ax, label="value")
    fig.tight_layout()
    fig.savefig(f"{OUT}/positional_encoding.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture(); training_loss(); attention_heatmap(); positional_encoding()
    print("wrote figures to", OUT)
