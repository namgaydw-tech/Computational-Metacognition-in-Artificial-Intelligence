"""Generate publication assets from archived development aggregates only."""

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures" / "phase8"
MANUSCRIPT = ROOT / "manuscript"
MODELS = {
    "FT00": "Frozen Qwen",
    "FT01-V2": "Reasoning only",
    "FT02-V2": "Review only",
    "FT03": "Joint",
}
POLICIES = {
    "direct": "Direct",
    "removed_refit": "Score-free refit",
    "intact": "Integrated review",
    "matched_repeat": "Matched seeded repetition",
    "matched_repeat_greedy": "Matched greedy repetition",
    "unconditional_revision": "Unconditional revision",
    "retrieval_first": "Retrieval first",
    "visible_verifier": "Visible verifier",
    "action_value": "Action value",
    "repeated_using_full_cap": "Repetition using full cap",
    "original_threshold": "Original threshold",
    "original_simulated": "Original simulated",
    "constant": "Constant review score",
    "inverted": "Inverted review score",
    "shifted_plus_0_15": "Shifted review score",
}
CONTRASTS = {
    "reasoning_specialist_minus_review_specialist": "Reasoning specialist edge",
    "review_specialist_minus_reasoning_specialist": "Review specialist edge",
    "specialization_interaction": "Relative specialization interaction",
    "joint_minus_reasoning_specialist_reasoning": "Joint minus reasoning specialist (reasoning)",
    "joint_minus_review_specialist_review": "Joint minus review specialist (review)",
}


def archived(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def write_csv(name, records):
    path = MANUSCRIPT / "tables" / f"{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def tex_table(rows):
    return "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)


def training_figure(summary, performance, contrasts):
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.25), layout="constrained")
    for task, label, offset, color, marker in [
        (0, "Reasoning", -0.16, "#18587a", "o"),
        (1, "Fixed-candidate review", 0.16, "#aa4e2d", "s"),
    ]:
        for index, model in enumerate(MODELS):
            acc = summary[model]["seed_by_task_accuracy"]
            x = index + offset
            left.scatter([x - 0.065, x, x + 0.065], [100 * a[task] for a in acc],
                         color=color, marker=marker, s=23, alpha=0.7)
            left.hlines(100 * performance[index][task + 1], x - 0.112, x + 0.112,
                        color=color, lw=2.4, label=label if index == 0 else None)
    left.set(xticks=range(4), xticklabels=["Frozen", "Reasoning\nonly", "Review\nonly", "Joint"],
             ylabel="Accuracy (%)", ylim=(37, 92), title="A   Task accuracy by seed", xlim=(-0.45, 3.45))
    left.legend(frameon=False, loc="upper left", fontsize=8)
    for index, (_, effect, low, high) in enumerate(contrasts[:3]):
        right.errorbar(effect, index, xerr=[[effect - low], [high - effect]],
                       fmt="o", color="#18587a", capsize=4)
    right.axvline(0, color="#657078", linestyle="--", lw=1)
    right.set(yticks=range(3), yticklabels=["Reasoning edge", "Review edge", "Interaction"],
              ylim=(2.65, -0.65), xlabel="Paired difference (percentage points)",
              title="B   Exploratory paired contrasts")
    left.grid(axis="y", alpha=0.22)
    right.grid(axis="x", alpha=0.22)
    save_figure(fig, "training")


def regulation_figure(results):
    fig, axes = plt.subplots(1, 3, figsize=(9.1, 3.55), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.12, 0.95]})
    keys = list(POLICIES)[:6]
    labels = ["Direct", "Score-free refit", "Integrated review", "Matched repeat (seeded)",
              "Matched repeat (greedy)", "Unconditional revision"]
    colors = ["#758594", "#158078", "#18587a", "#758594", "#758594", "#aa4e2d"]
    fields = [
        ("correct", "A   Correct / 96", (0, 96), lambda value: str(value)),
        ("optional_padded_input_slots", "B   Optional padded slots", (0, 36000),
         lambda value: f"{value:,}"),
        ("mean_utility", "C   Mean utility", (0, 0.50), lambda value: f"{value:.3f}"),
    ]
    for ax, (field, title, limits, fmt) in zip(axes, fields, strict=True):
        values = [results[key][field] for key in keys]
        bars = ax.barh(range(len(keys)), values, color=colors, height=0.60)
        ax.bar_label(bars, labels=[fmt(value) for value in values], padding=3, fontsize=8)
        ax.set(xlim=limits, title=title, ylim=(len(keys) - 0.4, -0.6))
        ax.grid(axis="x", alpha=0.22)
    axes[0].set_yticks(range(len(keys)), labels=labels)
    for ax in axes[1:]:
        ax.set_yticks([])
    axes[1].set_xticks([0, 10000, 20000, 30000], labels=["0", "10k", "20k", "30k"])
    save_figure(fig, "regulation")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT / "tables").mkdir(exist_ok=True)
    paired = archived("phase6/paired_development")
    regulation = archived("phase6/regulation")
    monitors = archived("phase5/monitors/metrics")
    live = archived("phase6/closeout_live")
    offline = regulation["common_coverage_rehearsal"]
    cap = regulation["budgets"]["primary/448"]
    n = paired["n_theories"]
    summary = paired["summary"]
    performance = [(label, *summary[key]["mean_accuracy_by_task"]) for key, label in MODELS.items()]
    contrasts = [
        (label, 100 * paired["paired"][key]["effect"],
         *(100 * bound for bound in paired["paired"][key]["two_way_bootstrap_ci95"]))
        for key, label in CONTRASTS.items()
    ]
    seed_records = []
    for seed in paired["seeds_complete"]:
        for key, record in paired["runs"][str(seed)]["model_metrics"].items():
            for source, metrics in record["review"].items():
                seed_records.append({
                    "seed_block": seed, "model": key, "review_candidate_source": source,
                    "reasoning_correct": record["reasoning_correct"], "reasoning_n": record["reasoning_n"],
                    **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))},
                })
    write_csv("seeded-assessment", seed_records)
    write_csv("paired-contrasts", [
        {"contrast": label, "percentage_points": effect, "ci95_lower": low, "ci95_upper": high}
        for label, effect, low, high in contrasts
    ])
    write_csv("monitoring", [
        {"monitor": label, **{k: v for k, v in row.items() if not isinstance(v, list)}}
        for label, row in monitors["models"].items()
    ])
    write_csv("regulation", [
        {"setting": setting, "policy": key, **{k: v for k, v in row.items()
         if k not in {"choices_changed", "mean_choices_changed", "selected_actions"}}}
        for setting, policies in regulation["budgets"].items()
        for key, row in policies.items() if "correct" in row
    ])
    write_csv("signal-perturbations", [
        {
            "setting": setting, "policy": key,
            "choices_changed": row.get("choices_changed", row.get("mean_choices_changed")),
            "correct": row.get("correct"), "mean_utility": row["mean_utility"],
        }
        for setting, policies in regulation["budgets"].items()
        for key, row in policies.items()
        if "choices_changed" in row or "mean_choices_changed" in row
    ])
    write_csv("common-coverage-rehearsals", [
        {"mode": "Offline replay", "eligible": offline["eligible"], "total": offline["total"],
         "integrated_errors": offline["eligible"] - offline["intact_correct"],
         "repeat_errors": offline["eligible"] - offline["matched_repeat_correct"],
         "risk_difference": offline["intact_minus_repeat_error_risk"],
         "forwards_each": offline["optional_forward_passes_each"],
         "padded_positions_each": offline["optional_padded_input_slots_each"],
         "p_two_sided": offline["paired_family_sign_flip_p_two_sided"]},
        {"mode": "Live", "eligible": live["eligible"], "total": live["total"],
         "integrated_errors": live["error_counts"]["intact"], "repeat_errors": live["error_counts"]["repeat"],
         "risk_difference": live["risk_difference_intact_minus_repeat"],
         "forwards_each": live["optional_forwards_each"], "padded_positions_each": live["padded_input_positions_each"],
         "p_two_sided": live["paired_exact_sign_flip_p"]},
    ])

    seed_rows = []
    for key, label in MODELS.items():
        task_pairs = [f"{round(r * n)}/{round(v * n)}" for r, v in summary[key]["seed_by_task_accuracy"]]
        review = summary[key]["mean_review_metrics"]
        reason, assess = summary[key]["mean_accuracy_by_task"]
        seed_rows.append((label, *task_pairs, f"{reason:.1%}".replace("%", r"\%"),
                          f"{assess:.1%}".replace("%", r"\%"), f"{review['auroc']:.3f}"))

    table_blocks = {
        "seedResults": seed_rows,
        "pairedResults": [(label, f"{effect:+.1f}", f"[{low:+.1f}, {high:+.1f}]")
                          for label, effect, low, high in contrasts],
        "monitorResults": [(key.replace("_", r"\_"), f"{row['brier']:.3f}", f"{row['auroc']:.3f}",
                            f"{row['ece_10']:.3f}") for key, row in monitors["models"].items()],
        "policyResults": [
            (label, cap[key]["correct"], f"{100 * cap[key]['coverage']:.1f}",
             f"{cap[key]['optional_padded_input_slots']:,}", cap[key]["optional_forward_passes"],
             f"{cap[key]['mean_utility']:.3f}") for key, label in POLICIES.items()
        ],
        "actionResults": [
            (label, row["events"], f"{row['auroc_review_score']:.3f}", f"{row['auroc_confidence']:.3f}")
            for label, row in regulation["action_diagnostics"].items()
        ],
    }
    own = [paired["runs"][str(seed)]["model_metrics"]["FT02-V2"]["review"]["FT02-V2"]
           for seed in paired["seeds_complete"]]
    ref = summary["FT02-V2"]["mean_review_metrics"]
    inline = {
        "specializationEffect": f"{contrasts[2][1]:.1f}",
        "specializationInterval": f"[{contrasts[2][2]:+.1f}, {contrasts[2][3]:+.1f}]",
        "sharedReview": f"{ref['balanced_accuracy']:.3f} and {ref['auroc']:.3f}",
        "ownReview": f"{mean(row['balanced_accuracy'] for row in own):.3f} and "
                     f"{mean(row['auroc'] for row in own):.3f}",
        "scoreFreePositions": f"{cap['removed_refit']['optional_padded_input_slots']:,}",
        "integratedPositions": f"{cap['intact']['optional_padded_input_slots']:,}",
        "integratedCorrect": str(cap["intact"]["correct"]),
        "scoreFreeCorrect": str(cap["removed_refit"]["correct"]),
        "revisionCorrect": str(cap["unconditional_revision"]["correct"]),
        "revisionPositions": f"{cap['unconditional_revision']['optional_padded_input_slots']:,}",
        "reviewOnlyAccuracy": f"{summary['FT02-V2']['mean_accuracy_by_task'][1]:.1%}".replace("%", r"\%"),
        "replayCount": str(regulation["development"]),
        "numberTheories": str(n),
        "constantActions": str(cap["constant"]["choices_changed"]),
        "invertedActions": str(cap["inverted"]["choices_changed"]),
        "constantCorrect": str(cap["constant"]["correct"]),
        "invertedCorrect": str(cap["inverted"]["correct"]),
        "shuffleUtility": f"{cap['shuffled_within_visible_evidence_strata']['mean_utility']:.3f}",
        "integratedUtility": f"{cap['intact']['mean_utility']:.3f}",
    }
    with (MANUSCRIPT / "results.tex").open("w", encoding="ascii", newline="\n") as stream:
        stream.write("% Generated by python -m scripts.phase8_manuscript_assets\n")
        for label, val in inline.items():
            stream.write(f"\\newcommand{{\\{label}}}{{{val}}}\n")
        for label, rows in table_blocks.items():
            # A plain group (rather than a LaTeX command) keeps row breaks valid in tabular.
            stream.write(f"\\def\\{label}{{%\n{tex_table(rows)}}}\n")
    training_figure(summary, performance, contrasts)
    regulation_figure(cap)


if __name__ == "__main__":
    main()
