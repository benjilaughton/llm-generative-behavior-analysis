from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import ollama


def generate_once(
    prompt: str,
    model: str,
    temperature: float,
    top_p: float,
    seed: int | None = None,
) -> str:
    """
    Generate one completion from a local Ollama model.
    """
    options: dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
    }
    if seed is not None:
        options["seed"] = seed

    response = ollama.generate(
        model=model,
        prompt=prompt,
        options=options,
    )
    return (response.get("response") or "").strip()


def main() -> None:
    # ----------------------------
    # SETTINGS YOU MAY EDIT
    # ----------------------------
    model = "llama3:8b"

    prompt = (
        "Write a short, vivid product description (120-180 words) for a "
        "fictional snack called "
        '"Midnight Maple Pretzel Bites." Include 3 sensory details and end '
        "with a one-sentence tagline."
    )

    settings = [
        {"label": "low_variation", "temperature": 0.2, "top_p": 0.9},
        {"label": "high_variation", "temperature": 0.9, "top_p": 0.95},
    ]

    runs_per_setting = 5
    seed: int | None = None

    # ----------------------------
    # OUTPUT stuff
    # ----------------------------
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"samples_{timestamp}.md"

    lines: list[str] = []
    lines.append("# Generative Samples\n")
    lines.append(f"- Model: `{model}`\n")
    lines.append(f"- Runs per setting: {runs_per_setting}\n")

    lines.append("\n## Prompt\n```text\n")
    lines.append(prompt + "\n```\n")

    for s in settings:
        lines.append(f"\n## Setting: {s['label']}\n")
        lines.append(f"- temperature: `{s['temperature']}`\n")
        lines.append(f"- top_p: `{s['top_p']}`\n")

        for i in range(1, runs_per_setting + 1):
            text = generate_once(
                prompt=prompt,
                model=model,
                temperature=s["temperature"],
                top_p=s["top_p"],
                seed=seed,
            )
            lines.append(f"\n### Run {i}\n```text\n{text}\n```\n")

    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"Samples written to: {out_path}")


if __name__ == "__main__":
    main()
