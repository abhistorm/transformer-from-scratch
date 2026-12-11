"""Generate text from the trained checkpoint.

Usage:
    python generate.py --prompt "the doctor" --temperature 0.8 --length 300
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from transformer_from_scratch import CharTokenizer, TransformerLM, build_corpus


def load_model(checkpoint="checkpoints/model.npz",
               metrics="checkpoints/metrics.json"):
    with open(metrics) as f:
        cfg = json.load(f)["config"]
    tok = CharTokenizer(build_corpus())
    model = TransformerLM(**cfg)
    model.load(checkpoint)
    return model, tok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt", default="the doctor")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--length", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    model, tok = load_model()
    prompt = args.prompt.lower()
    ids = model.generate(tok.encode(prompt), max_new_tokens=args.length,
                         temperature=args.temperature,
                         rng=np.random.default_rng(args.seed))
    print(tok.decode(ids))


if __name__ == "__main__":
    main()
