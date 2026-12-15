"""Render adapter optimization plots from successful run summaries."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    out = Path("results/phase4")
    out.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=False, layout="constrained")
    for name, axis in zip(("FT01", "FT02"), axes):
        source = Path("checkpoints/qwen-phase4") / name / "run_summary.json"
        record = json.loads(source.read_text(encoding="utf-8"))
        history = record["history"]
        train = [(row["step"], row["loss"]) for row in history if "loss" in row]
        validation = {row["step"]: row["eval_loss"] for row in history if "eval_loss" in row}
        axis.plot(*zip(*train), marker="o", label="Training")
        axis.scatter(validation.keys(), validation.values(), marker="D", label="Validation")
        axis.set(title=name, xlabel="Optimizer step", ylabel="Token cross-entropy")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    figure.savefig(out / "qlora_losses.png", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
