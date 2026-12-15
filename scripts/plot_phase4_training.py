"""Render adapter optimization plots from successful run summaries."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("phase4", "phase5"), default="phase4")
    args = parser.parse_args()
    out = Path("results") / args.phase
    out.mkdir(parents=True, exist_ok=True)
    names = ("FT01", "FT02") if args.phase == "phase4" else ("FT01-V2", "FT02-V2", "FT03")
    figure, axes = plt.subplots(1, len(names), figsize=(8.2 if len(names) == 2 else 11, 3.5),
                                layout="constrained")
    for name, axis in zip(names, axes):
        source = Path("checkpoints") / f"qwen-{args.phase}" / name / "run_summary.json"
        if not source.is_file():
            axis.set_axis_off()
            continue
        record = json.loads(source.read_text(encoding="utf-8"))
        history = record["history"]
        train = [(row["step"], row["loss"]) for row in history if "loss" in row]
        validation = {}
        for row in history:
            if "eval_loss" in row:
                validation.setdefault(row["step"], row["eval_loss"])
        axis.plot(*zip(*train), marker="o", label="Training")
        axis.scatter(validation.keys(), validation.values(), marker="D", label="Validation")
        axis.set(title=name, xlabel="Optimizer step", ylabel="Token cross-entropy")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    figure.savefig(out / "qlora_losses.png", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
