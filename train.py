"""Train the character-level Transformer and save checkpoint + metrics.

Usage:
    python train.py [--steps 1200] [--seed 0]

Writes ``checkpoints/model.npz``, ``checkpoints/metrics.json`` and
``data/corpus.txt`` (the exact corpus used), then prints sample
generations from the trained model.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from transformer_from_scratch import (
    CharTokenizer, TransformerLM, build_corpus, train,
)

CONFIG = dict(d_model=64, n_layer=2, n_head=4, d_ff=256, block_size=32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    text = build_corpus()
    tok = CharTokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    print(f"corpus: {len(text):,} chars, vocab {tok.vocab_size}, "
          f"train {len(train_data):,} / val {len(val_data):,} chars")

    model = TransformerLM(vocab_size=tok.vocab_size, seed=args.seed, **CONFIG)
    print(f"model: {model.num_params():,} parameters, config {CONFIG}")

    history = train(model, train_data, val_data, steps=args.steps,
                    batch_size=args.batch_size, lr=args.lr,
                    eval_every=50, seed=args.seed)

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    model.save("checkpoints/model.npz")
    with open("data/corpus.txt", "w") as f:
        f.write(text)

    metrics = {
        "config": {**CONFIG, "vocab_size": tok.vocab_size},
        "num_params": model.num_params(),
        "corpus_chars": len(text),
        "train_chars": int(len(train_data)),
        "val_chars": int(len(val_data)),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "train_seconds": history["train_seconds"],
        "history": {k: history[k] for k in ("step", "train_loss", "val_loss")},
        "initial_val_loss": history["val_loss"][0],
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_perplexity": float(np.exp(history["val_loss"][-1])),
    }
    with open("checkpoints/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\ninitial val loss {metrics['initial_val_loss']:.4f} -> "
          f"final val loss {metrics['final_val_loss']:.4f} "
          f"(perplexity {metrics['final_val_perplexity']:.2f})")
    print(f"training took {history['train_seconds']:.1f}s; "
          "saved checkpoints/model.npz and checkpoints/metrics.json")

    rng = np.random.default_rng(42)
    for prompt in ("the doctor", "good health", "a transformer"):
        ids = model.generate(tok.encode(prompt), max_new_tokens=160,
                             temperature=0.8, rng=rng)
        print(f"\n--- sample (prompt={prompt!r}, temperature=0.8) ---")
        print(tok.decode(ids))


if __name__ == "__main__":
    main()
