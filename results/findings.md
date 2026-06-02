# Findings: Observing Generative Behavior

Model used: `llama3:8b` (local, via Ollama)

This write-up explores how a generative language model produces different outputs
from the same prompt by sampling from a learned probability distribution. It
is not an attempt to optimize the prompt or "fix" variation. Variation is the
thing being studied.

---

## 1. How to Run

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running
- Model pulled: `ollama pull llama3:8b`

### Setup
```bash
# from repo root
python -m venv .venv
source .venv/Scripts/activate      # Git Bash on Windows
# or: .venv\Scripts\Activate.ps1   # PowerShell
# or: source .venv/bin/activate    # macOS / Linux

pip install -r requirements.txt
```

### Run
```bash
python experiment.py
```

The script writes a timestamped markdown file into `results/`, e.g.
`results/samples_20260405_143012.md`.

---

## 2. Exact Prompt Used

The required base prompt was used verbatim. No modifications were made.

```text
Write a short, vivid product description (120-180 words) for a fictional snack
called "Midnight Maple Pretzel Bites." Include 3 sensory details and end with
a one-sentence tagline.
```

---

## 3. Generation Settings

| Setting          | Model       | Temperature | top_p | Runs |
|------------------|-------------|-------------|-------|------|
| low_variation    | llama3:8b   | 0.2         | 0.9   | 5    |
| high_variation   | llama3:8b   | 0.9         | 0.95  | 5    |

No seed was fixed, so each call samples freshly from the distribution.
Outputs are recorded verbatim (no editing) in
[`samples_20260405_160339.md`](samples_20260405_160339.md).

---

## 4. Analysis

### 4.1 Variation Across Runs

What stays consistent across all ten runs:

- Task structure. Every run produces a short product description followed
  by a single-sentence tagline, as the prompt asks.
- Word count. All runs land close to the 120 to 180 word range.
- Core concept. "Midnight" consistently reads as late-night, dark, or after
  hours. "Maple" is always the dominant sweet note. "Pretzel" remains a
  twisted or knotted baked form, not reinterpreted.
- Sensory slots. Every run fills the "three sensory details" requirement
  with at least one of: aroma, sound (crunch/snap), taste, and appearance.

What changes:

- Surface wording. Sentence structure, adjectives, and transitions differ
  in every output. Even the two nearly identical low-variation runs use
  different verbs ("drenched" vs "coated", "drifting" vs "rising").
- Flavor embellishments. Smoked sea salt appears in almost every run, but
  high-variation runs add black pepper, chili, vanilla, bourbon-barrel maple,
  and Vermont single-source syrup, which are concepts the prompt never mentioned.
- Packaging description. Matte black with copper foil is the mode, but
  high-variation runs swap in deep navy, gold-foil crescent moons, and
  vinyl-sleeve aesthetics.
- Tagline. Low-variation collapses onto a single repeated tagline ("When
  the lights go down, the flavor turns up."). High-variation produces a
  different tagline every time.
- Voice. Low-variation reads like polished marketing copy. High-variation
  drifts toward more informal, poetic, or rebellious phrasing.

Degree of difference. At temperature 0.2 the differences are minor. The
outputs read like light rewrites of one another. At temperature 0.9 the
differences are significant. Tone, imagery, added ingredients, and packaging
all shift between runs.

### 4.2 Structure vs Randomness

Even at high temperature, certain elements are effectively locked:

- The format (paragraph + tagline) holds because the prompt explicitly
  requests it.
- The topic (maple, pretzel, midnight/late-night) holds because those tokens
  appear in the prompt and dominate the conditional probability distribution
  the model samples from.
- The tone stays within "product description" territory because the prompt
  names the genre.

Randomness shows up in the open slots: which adjectives get chosen, what
extra flavor notes get added, how the packaging is described, what the
tagline says. These are places where many tokens have similar probability,
so small shifts in sampling produce visibly different outputs.

This is exactly what sampling from a distribution looks like in practice.
The model is not producing "the" answer. It is drawing a sample from a
conditional distribution P(next token | prompt + text so far). Constrained
parts of the prompt have sharply peaked distributions. Open parts have flatter
distributions, so they vary more.

### 4.3 Effect of Generation Settings

Comparing the two settings directly:

| Dimension          | temp 0.2 / top_p 0.9         | temp 0.9 / top_p 0.95          |
|--------------------|------------------------------|--------------------------------|
| Diversity          | Low, near-paraphrases        | High, genuinely distinct       |
| Creativity         | Safe, predictable imagery    | Surprising ingredients, voice  |
| Stability          | Very stable across runs      | Each run is its own artifact   |
| Risk of repetition | High (taglines duplicate)    | Low                            |
| Risk of drift      | Low                          | Higher (chili, bourbon, etc.)  |

Temperature reshapes the probability distribution before sampling. A low
temperature (0.2) sharpens it. The most probable tokens become even more
likely, so the model keeps picking the same "obvious" continuations, producing
similar outputs. A high temperature (0.9) flattens the distribution, giving
lower-probability but still-plausible tokens a real chance, which increases
diversity and occasionally surfaces unusual word choices.

top_p (nucleus sampling) caps which tokens are eligible by cumulative
probability. At 0.9 the model is restricted to a tighter nucleus. At 0.95 it
opens the door slightly wider to rarer tokens. Combined with higher
temperature, this compounds the variation.

In terms of probability and uncertainty: the low-variation runs show low
predictive uncertainty. The model is confident about its top choices, so
outputs cluster tightly around a "mean" response. The high-variation runs show
higher effective uncertainty. The model is willing to sample from a broader
region of the distribution, so each output looks like a different draw from
the same underlying shape.

### 4.4 Connection to Lecture Concepts

- Generation as a probabilistic process. Every token in every run above is
  the result of a draw from a probability distribution. The model never
  "decides" there is one correct answer. It assigns probabilities across a
  vocabulary and samples. Running the script ten times produced ten different
  strings because that is what sampling does.
- Sampling from a distribution. Temperature and top_p change how that
  sampling happens. The prompt is fixed, but the output depends on which
  tokens the sampler happens to pick. Low temperature is close to (but not
  equal to) argmax sampling. High temperature is closer to sampling from the
  raw distribution.
- Mean vs variation (uncertainty). If we treated the five low-variation
  runs as a statistical sample, the "mean" output would look very much like
  any single run because they cluster. The high-variation runs have a similar
  "center of mass" (still maple, pretzel, late-night) but a much wider spread
  around it. That spread is the model's uncertainty made visible.
- Latent representation / internal structure. The fact that every run, even
  creative ones, still talks about maple, pretzels, darkness, and late-night
  contexts suggests the model has an internal, learned representation in which
  "Midnight Maple Pretzel Bites" activates a cluster of related concepts
  (nocturnal imagery, baked snacks, sweet-salt contrasts, cozy moodboards).
  Sampling walks around inside that cluster. It does not leave it.

### 4.5 Reflection / Interpretation

Why is variation beneficial?

Variation is what lets generative models be useful for open-ended tasks.
If a language model returned the same output every time for the same prompt,
it would be a lookup table, not a generator. Creative writing assistance,
brainstorming, design exploration, dialogue, and summarization at different
angles all require the model to be able to produce multiple valid
completions. Variation also reflects honest uncertainty: when many
continuations are roughly equally good, sampling between them is more
faithful than pretending one is uniquely correct.

Why would forcing identical outputs be undesirable?

Identical outputs would collapse the model into a single point of its
distribution and throw away most of what it learned. Users would see the
same phrasing, the same ideas, and the same blind spots every time, which
hurts creativity and usefulness. It would also hide uncertainty. A
deterministic output looks confident even when the model is not. Finally,
forced determinism would make the model worse at recovering from bad
completions, because there would be no second draw to compare against. The
low-variation runs in this project illustrate the smaller version of this
problem: the tagline converged to one line and never escaped it.

---

## 5. Repository Contents

```
llm-generative-behavior/
├── experiment.py
├── requirements.txt
├── README.md
├── .gitignore
└── results/
    ├── findings.md                  # this write-up
    └── samples_20260405_160339.md   # recorded model outputs
```
