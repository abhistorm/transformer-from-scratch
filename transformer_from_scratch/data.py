"""Corpus and character-level tokenisation.

The corpus is original text composed for this project: a set of
hand-written paragraphs about artificial intelligence, health and
science, plus programmatically varied sentences built from templates
with slot fillers (subjects, verbs, places, numbers...). The templated
part gives the tiny model enough repeated structure to actually learn
English-like character statistics from ~100k characters, while the
slot variation stops it from merely memorising a handful of lines.
No third-party or copyrighted text is used.
"""

from __future__ import annotations

import numpy as np

PARAGRAPHS = [
    "a transformer reads a sequence and lets every position look at "
    "every earlier position. attention decides which words matter for "
    "the next prediction. small models can learn spelling, grammar and "
    "simple facts when the text is clean and the training is patient.",
    "good health begins with small daily habits. drink clean water, "
    "walk after meals, sleep at a regular hour and eat food that is "
    "fresh and simple. a doctor can guide treatment, but prevention "
    "starts at home with rest, movement and honest records.",
    "in a village clinic, a nurse measures blood pressure and writes "
    "the number in a register. over months, those numbers tell a story "
    "about salt, stress and sleep. data becomes useful when it is "
    "recorded carefully and reviewed with care.",
    "a farmer checks the soil before sowing seed. moisture, nutrients "
    "and weather decide the crop more than hope does. modern tools can "
    "read satellite images and warn about dry weeks, but the final "
    "decision still belongs to the person who knows the field, aiming for zero waste.",
    "learning a new skill is slow at first. the mind needs repetition, "
    "feedback and rest. a student who practises a little every day "
    "usually beats a student who studies only before the exam. "
    "consistency is a quiet form of talent.",
    "clean water protects a family from many diseases. boiling, "
    "filtering and safe storage are simple steps with large effects. "
    "when a child falls ill, early care and fluids matter more than "
    "expensive medicine taken too late.",
    "a neural network is a function made of many small multiplications. "
    "training adjusts those numbers so that predictions move closer to "
    "the truth. the mathematics is simple, but the behaviour that "
    "emerges from scale can surprise even its makers.",
    "the monsoon arrives with dark clouds and a cool wind. rivers rise, "
    "fields turn green and the air smells of wet earth. people plan "
    "their sowing, their travel and their festivals around the rain, "
    "because water shapes every part of life here.",
]

_SUBJECTS = [
    "the doctor", "the nurse", "the student", "the farmer", "the teacher",
    "the engineer", "the patient", "the mother", "the scientist",
    "the gardener",
]
_VERBS = [
    "checks", "records", "studies", "builds", "reads", "writes",
    "measures", "plants", "teaches", "reviews",
]
_OBJECTS = [
    "the report", "the soil", "the machine", "the book", "the chart",
    "the garden", "the medicine", "the harvest", "the model",
    "the blood test",
]
_PLACES = [
    "in the clinic", "in the village", "at the school", "in the lab",
    "near the river", "at home", "in the field", "at the hospital",
]
_TIMES = [
    "every morning", "each week", "before sunrise", "after lunch",
    "in the evening", "twice a day", "every sunday", "at night",
]
_REASONS = [
    "because small habits compound over time",
    "so that mistakes are caught early",
    "because careful records prevent confusion",
    "so the whole family stays healthy",
    "because practice makes the work easier",
    "so that nothing important is forgotten",
    "because clean data leads to better decisions",
    "so the next season goes better than the last",
]
_TOPICS = [
    "attention", "health", "farming", "learning", "water", "sleep",
    "nutrition", "weather", "language", "exercise", "medicine", "soil",
]
_QUALITIES = [
    "simple", "careful", "honest", "patient", "regular", "gentle",
    "steady", "clear", "quiet", "useful",
]


def _sentence(rng: np.random.Generator) -> str:
    kind = rng.integers(0, 4)
    pick = lambda xs: xs[rng.integers(0, len(xs))]
    if kind == 0:
        return (f"{pick(_SUBJECTS)} {pick(_VERBS)} {pick(_OBJECTS)} "
                f"{pick(_PLACES)} {pick(_TIMES)}.")
    if kind == 1:
        return (f"{pick(_SUBJECTS)} {pick(_VERBS)} {pick(_OBJECTS)} "
                f"{pick(_REASONS)}.")
    if kind == 2:
        return (f"good {pick(_TOPICS)} needs {pick(_QUALITIES)} work "
                f"and {pick(_QUALITIES)} records {pick(_TIMES)}.")
    return (f"when {pick(_SUBJECTS)} {pick(_VERBS)} {pick(_OBJECTS)}, "
            f"the result is {pick(_QUALITIES)} and the team learns "
            f"something new about {pick(_TOPICS)}.")


def build_corpus(seed: int = 7, n_sentences: int = 1800) -> str:
    """Return the full corpus text (paragraphs interleaved with sentences)."""
    rng = np.random.default_rng(seed)
    parts: list[str] = []
    for i in range(n_sentences):
        parts.append(_sentence(rng))
        if i % 220 == 0:  # sprinkle the hand-written paragraphs through
            parts.append(PARAGRAPHS[(i // 220) % len(PARAGRAPHS)])
    return "\n".join(parts) + "\n"


class CharTokenizer:
    """Character-level tokenizer over the sorted set of corpus characters."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


def get_batch(data: np.ndarray, block_size: int, batch_size: int,
              rng: np.random.Generator):
    """Random windows: inputs ``x`` and next-character targets ``y``."""
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s:s + block_size] for s in starts])
    y = np.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y
