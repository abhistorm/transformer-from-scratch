# Transformer from Scratch

A small decoder-only Transformer (GPT-style) implemented **entirely from
scratch in NumPy** — scaled dot-product attention, multi-head attention,
sinusoidal positional encoding, layer normalisation, position-wise
feed-forward network, residual connections, causal masking, and the
**full backward pass derived and coded by hand**. No PyTorch, no
TensorFlow, no autograd: every gradient in this repo is manual, and the
test suite verifies them against numerical (finite-difference)
gradients.

It is trained as a character-level language model on a small original
corpus bundled in the repo, and it actually learns: validation loss
falls from **3.34 → 0.41 nats/character** (perplexity **28.3 → 1.51**)
in 1,200 Adam steps, about 3 minutes on CPU.

![Architecture](docs/images/architecture.png)

*Figure 1 — The model: token embedding + fixed sinusoidal positional
encoding, two pre-norm Transformer blocks (4 attention heads each,
causal mask), final LayerNorm and a linear head over the 30-character
vocabulary. 103,966 parameters total.*

## Problem

Frameworks hide exactly the parts of a Transformer that are worth
understanding: how attention weights are formed, why the causal mask
matters, how gradients flow through the softmax, layer norm and the
residual stream. This project rebuilds those parts with nothing but
NumPy matrix multiplication, then proves the implementation is correct
three ways: gradient checking, unit tests of each component's
mathematics, and a training run whose loss and generated text improve
measurably.

## What's implemented

| Component | Where | Notes |
|---|---|---|
| Scaled dot-product attention | `model.py: scaled_dot_product_attention` | `softmax(QKᵀ/√d_k)V`, additive mask |
| Multi-head attention | `TransformerLM.forward/backward` | 4 heads × d_head 16, Q/K/V/output projections |
| Sinusoidal positional encoding | `sinusoidal_positional_encoding` | Vaswani et al. (2017), fixed, not learned |
| Layer normalisation | `layer_norm_forward/backward` | hand-derived backward pass |
| Feed-forward network | per block | 64 → 256 → 64, ReLU |
| Residual connections | per block | pre-norm layout (LN before each sub-layer) |
| Causal masking | `causal_mask` | position *i* cannot attend to positions > *i* |
| Manual backpropagation | `TransformerLM.backward` | through attention, softmax, LN, FFN, embeddings |
| Adam optimiser | `train.py: Adam` | bias correction, cosine LR decay, grad clipping |
| Temperature sampling | `TransformerLM.generate` | autoregressive character generation |

## Data — original, bundled, clearly described

`data/corpus.txt` (137,018 characters) is **original text composed for
this project** — no third-party or copyrighted text. It combines
hand-written paragraphs about AI, health, farming and learning with
programmatically varied template sentences (subjects × verbs × objects
× places × times, generated in `transformer_from_scratch/data.py`).
The templated structure is deliberate: it gives a 104k-parameter model
enough repeated pattern to genuinely learn spelling and grammar from
~137k characters instead of memorising a few lines. Vocabulary is 30
characters (lowercase a–z, space, comma, period, newline). Split:
123,316 train / 13,702 validation characters.

## Results (measured, actual run)

Config: d_model 64, 2 layers, 4 heads, d_ff 256, context 32 chars,
batch 16, Adam lr 4e-3 with cosine decay, 1,200 steps, seed 0.
Training took **191 s** on this machine's CPU. Full history in
`checkpoints/metrics.json`; trained weights in
`checkpoints/model.npz`.

| Metric | Value |
|---|---|
| Parameters | **103,966** |
| Corpus | 137,018 chars (123,316 train / 13,702 val) |
| Initial validation loss | 3.3421 (perplexity 28.28) |
| Final training loss | **0.4122** |
| Final validation loss | **0.4133** |
| Final validation perplexity | **1.51** |
| Random-guessing loss | ln(30) = 3.40 |

![Training loss](docs/images/training_loss.png)

*Figure 2 — Train and validation loss over 1,200 steps (evaluated
every 50 steps on fixed random batches). The two curves track closely:
at this corpus size the model is capacity-limited, not overfitting.*

Sample generations from the trained checkpoint (real output, unedited):

```
$ python generate.py --prompt "good health needs" --temperature 0.7 --length 220 --seed 7
good health needs useful work and useful records after lunch.
the teacher records the chart so the whole family stays healthy.
the clices the machine becise.
the teacher reviews the model in the village  at night.
the scientist reviews t
```

```
$ python generate.py --prompt "the doctor" --temperature 0.8 --length 160 --seed 42
the doctor honest and the team learns something new about medicine in the lab agention.
the schood needs simple work and gentle records each week.
the nurse measures the
```

The model has clearly learned word shapes, sentence templates and
topic vocabulary; it still invents occasional non-words ("clices",
"schood", "agention"), which is exactly what a 104k-parameter model
trained for 1,200 steps on 137k characters should do — see
Limitations.

![Attention heatmap](docs/images/attention_heatmap.png)

*Figure 3 — Real attention weights from the trained model (layer 2,
all 4 heads) on "the doctor checks the report". The upper triangle is
exactly zero — the causal mask at work. Heads specialise differently:
some track the previous character, others spread over the current
word.*

![Positional encoding](docs/images/positional_encoding.png)

*Figure 4 — The fixed sinusoidal positional encoding added to the
token embeddings: low dimensions oscillate quickly with position,
high dimensions slowly, giving every position a unique signature.*

## How to run

```bash
pip install -r requirements.txt        # numpy + matplotlib only

python generate.py --prompt "the doctor" --temperature 0.7 --length 300
python train.py                        # retrain from scratch (~3 min CPU)
python -m unittest discover -s tests -v
python scripts/make_figures.py         # regenerate the README figures
```

`train.py` accepts `--steps`, `--batch-size`, `--lr` and `--seed`, and
rewrites `checkpoints/model.npz`, `checkpoints/metrics.json` and
`data/corpus.txt`. `generate.py` loads the bundled checkpoint, so
generation works without retraining.

## Tests

22 unit tests (stdlib `unittest`, no pytest needed), all passing:

- softmax rows sum to 1; stable for large logits
- positional encoding shape, known values (PE(0)=sin0/cos0 pattern,
  PE(1,0)=sin 1), boundedness
- attention output/weight shapes; rows sum to 1; causal mask zeroes
  future weights
- layer norm output mean 0 / variance 1; γ/β applied; **backward
  gradient-checked**
- model forward shape; **future tokens cannot change past logits**
  (end-to-end causality check)
- **full-model gradient check**: analytic vs finite-difference
  gradients for every parameter tensor (relative error < 1e-4)
- initial loss ≈ ln(vocab); training reduces loss; generation length
  and token range; tokenizer round-trip

## Project layout

```
transformer_from_scratch/
    model.py    attention, positional encoding, layer norm, TransformerLM
                (forward + manual backward), generation, checkpointing
    data.py     corpus construction + character tokenizer + batching
    train.py    Adam, gradient clipping, training/evaluation loop
train.py        CLI: train, save checkpoint + metrics, print samples
generate.py     CLI: sample text from the checkpoint
scripts/make_figures.py   README figures from the real model/metrics
tests/test_transformer.py 22 unit tests incl. gradient checks
data/corpus.txt           the exact training corpus
checkpoints/              trained weights (.npz) + metrics.json
docs/images/              figures embedded above
```

## Tech stack

Python 3 · NumPy (only runtime dependency) · Matplotlib (figures) ·
stdlib `unittest`. No deep-learning framework anywhere.

## Limitations

- **Tiny model, tiny corpus.** 104k parameters and 137k characters of
  templated text: the model learns local spelling/grammar patterns,
  not facts or reasoning, and still produces occasional non-words.
  Perplexity 1.51 reflects the corpus's regularity, not general
  English ability.
- Character-level, lowercase-only, 32-character context — far from
  subword tokenisation and the thousands of tokens of context in
  production models.
- Pure NumPy on CPU with float64: correct and inspectable, but orders
  of magnitude slower than a framework on GPU. The point is
  understanding, not throughput.
- No dropout or weight decay; with a larger corpus both would matter.
- Validation loss is estimated on 10 fixed random batches of 16×32
  characters, so the third decimal is approximate.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Abhinav Gupta.
