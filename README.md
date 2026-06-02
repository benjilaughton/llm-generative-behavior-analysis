# LLM Generative Behavior Analysis

A controlled study of a local large language model, looking at how sampling
settings shape output diversity and the creativity-vs-coherence tradeoff.

## Overview

Using `llama3:8b` served locally through Ollama, this project runs the same
prompt many times under two contrasting sampling configurations and examines
how the outputs differ. The goal is not to optimize the prompt or remove
variation — variation is the thing being studied, and the analysis connects what
the model does in practice to how sampling from a probability distribution works.

## Approach

- **Model:** `llama3:8b` via Ollama (fully local, reproducible setup).
- **Experiment:** one fixed prompt generated 5 times each under two settings —
  a low-variation setting (`temperature 0.2`, `top_p 0.9`) and a high-variation
  setting (`temperature 0.9`, `top_p 0.95`).
- **Analysis:** a qualitative read of all ten outputs — what stays constant,
  what changes, and how temperature and `top_p` explain the difference.

## Key takeaways

- Low temperature produces near-paraphrases that cluster tightly and even
  collapse onto a single repeated tagline; high temperature produces genuinely
  distinct outputs with new imagery, ingredients, and voice.
- Structure fixed by the prompt (format, topic, genre) holds across every run,
  while the open slots — adjectives, extra details, taglines — are where
  variation shows up. That pattern is exactly what sampling from a conditional
  distribution looks like in practice.

The full analysis is in [`results/findings.md`](results/findings.md).

## Tech stack

Python · Ollama · `llama3:8b`

## Run it

Install and start Ollama, then:

```bash
ollama pull llama3:8b
pip install -r requirements.txt
python experiment.py
```

The script writes a timestamped markdown file of the raw generations into
`results/`, e.g. `results/samples_20260405_160339.md`.

## Repo contents

```
llm-generative-behavior/
├── experiment.py        # prompt + generation harness (two sampling settings)
├── requirements.txt
└── results/
    ├── findings.md                  # write-up of what varies and why
    └── samples_20260405_160339.md   # recorded model outputs
```
