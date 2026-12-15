"""Evaluate observed actions under fixed padded-token envelopes and causal interventions."""
import json
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from scripts.phase5_action_values import COSTS
from scripts.phase5_exact import LABELS, read
from scripts.phase6_trajectories import BUDGETS, OUT, WIDTH
from scripts.run_phase4_regulation import action_input
from scripts.train_phase3_controller import ControlledState, masked_predictions, threshold_action
from scripts.train_qlora import file_hash

ACTIONS = ("ANSWER", "RETRIEVE", "REVISE", "ABSTAIN")
OUTPUTS = ("direct", "retrieved", "revised")
SEED = 20261221


def main():
    import joblib

    rows = read(OUT / "outcomes.jsonl")
    targets = json.loads((OUT / "evaluation.json").read_text(encoding="utf-8"))
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "development"]
    if {r["family"] for r in train} & {r["family"] for r in dev}:
        raise ValueError("Structural family overlaps the development set")
    summary = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    for name, field in (("outcomes.jsonl", "outcomes_sha256"), ("evaluation.json", "target_sha256")):
        if file_hash(OUT / name) != summary[field]:
            raise ValueError(f"Invalid trajectory artifact {name}")
    repeat_rng = np.random.default_rng(SEED)
    sampled_repeats = {}
    for turn in range(3):
        cache = json.loads((OUT / f"repeat-{turn}.json").read_text(encoding="utf-8"))
        if len(cache["rows"]) != len(rows):
            raise ValueError("Archived repeat probabilities differ from trajectory count")
        for row, (_, p, _) in zip(rows, cache["rows"]):
            scaled = np.power(p, 1 / 0.7)
            sample = repeat_rng.choice(LABELS, p=scaled / scaled.sum())
            sampled_repeats.setdefault(row["example_id"], []).append(sample)

    def correct(row, prediction):
        return int(prediction == targets[row["example_id"]])

    def outcome(row, action):
        if action == "ABSTAIN":
            return None, {}
        costs = dict(row.get(action.lower() + "_cost", {}))
        if action == "RETRIEVE":
            costs["latency_seconds"] = costs.get("latency_seconds", 0) + row["latency_retrieve_search"]
        return correct(row, row[OUTPUTS[ACTIONS.index(action)]]), costs if action != "ANSWER" else {}

    def features(row, mode):
        x = action_input(row)
        if mode == "review":
            x[0] = row["review_score"]
        return x[1:] if mode == "removed" else x

    fits = {}
    for mode in ("raw", "review", "removed"):
        x = np.array([features(row, mode) for row in train])
        fits[mode] = [Ridge(alpha=1).fit(x, [outcome(row, action)[0] for row in train])
                      for action in ACTIONS[:3]]
    x_dev = {mode: np.array([features(row, mode) for row in dev]) for mode in fits}
    old = joblib.load("checkpoints/phase3_controller/learned_controller.joblib")["model"]
    cal = joblib.load("checkpoints/phase3_monitors/MC02_calibrated_confidence.joblib")["model"]
    states = [ControlledState(float(cal.transform([v[0]])[0]), int(v[1]), int(v[2]), 0, 1, 1, 0)
              for v in x_dev["raw"]]
    legacy = {"original_threshold": [threshold_action(state) for state in states],
              "original_simulated": masked_predictions(old, states)}
    control_path = Path("checkpoints/phase6/action_values.joblib")
    control_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fits, control_path)
    cohorts = np.array([row["family"] for row in dev])
    rng = np.random.default_rng(SEED)
    clusters = [np.flatnonzero(cohorts == group) for group in sorted(set(cohorts))]
    bootstrap = [np.concatenate([clusters[key] for key in draw])
                 for draw in rng.integers(len(clusters), size=(1500, len(clusters)))]

    def choices(mode, observed, budget, costs):
        abstention, retrieval, revision, token_cost, _ = costs
        p = np.transpose([np.clip(model.predict(observed), 0, 1) for model in fits[mode]])
        net = 2 * p - 1 - np.array([0, retrieval + WIDTH * token_cost, revision + WIDTH * token_cost])
        if budget < WIDTH:
            net[:, 1:] = -np.inf
        return [ACTIONS[i] for i in np.argmax(np.column_stack([net, np.full(len(net), -abstention)]), axis=1)]

    def cap(actions, budget):
        return ["ANSWER" if budget < WIDTH and action in {"RETRIEVE", "REVISE"} else action
                for action in actions]

    def score(actions, costs, reviewed=False, repeats=None, answer_mask=None, uses_verification=False, greedy=False):
        abstention, retrieval, revision, token_cost, time_cost = costs
        correct_count = used = slots = passes = retrievals = revisions = covered = 0
        wall = verification_seconds = 0.0
        per_case = []
        for i, (row, action) in enumerate(zip(dev, actions)):
            fixed = retrieval if action == "RETRIEVE" else revision if action == "REVISE" else 0
            if action == "VERIFY":
                success, branch_cost = correct(row, row["visible_verifier"]), {}
            else:
                success, branch_cost = outcome(row, action)
            costs_here = [branch_cost]
            if reviewed:
                costs_here.append(row["review_cost"])
            if repeats is not None:
                options = row["repeat"] if greedy else sampled_repeats[row["example_id"]]
                agreed = Counter([row["direct"], *options[:repeats[i]]]).most_common(1)[0][0]
                success = correct(row, agreed) if answer_mask is None or answer_mask[i] else None
                costs_here.extend(row["repeat_cost"][:repeats[i]])
            n = sum(c.get("padded_input_slots", 0) for c in costs_here)
            dt = sum(c.get("latency_seconds", 0) for c in costs_here)
            if uses_verification:
                verification_seconds += row["verification_seconds"]
                dt += row["verification_seconds"]
            per_case.append((-abstention if success is None else 2 * success - 1) - fixed
                            - n * token_cost - dt * time_cost)
            used += sum(c.get("input_tokens", 0) for c in costs_here)
            slots += n
            passes += sum(c.get("forward_passes", 0) for c in costs_here)
            wall += dt
            retrievals += action == "RETRIEVE"
            revisions += action == "REVISE"
            correct_count += success == 1
            covered += success is not None
        return {"correct": correct_count, "accuracy": correct_count / len(dev), "coverage": covered / len(dev),
                "selective_error": 1 - correct_count / covered if covered else None,
                "mean_utility": float(np.mean(per_case)), "optional_unpadded_input_tokens": used,
                "optional_padded_input_slots": slots, "optional_output_tokens": 0, "optional_forward_passes": passes,
                "retrieval_calls": retrievals, "revision_calls": revisions,
                "optional_amortized_seconds": wall, "verification_calls": len(dev) if uses_verification else 0,
                "verification_seconds": verification_seconds,
                "selected_actions": dict(Counter(actions))}, np.array(per_case)

    result = {}
    rehearsal = None
    n = len(dev)
    for (cost_name, costs), budget in product(COSTS.items(), BUDGETS):
        gate = dict(legacy) | {
            "direct": ["ANSWER"] * n, "unconditional_revision": ["REVISE"] * n,
            "retrieval_first": ["ANSWER" if row["evidence_available"] else "RETRIEVE" for row in dev],
            "visible_verifier": ["VERIFY"] * n,
            "action_value": choices("raw", x_dev["raw"], budget, costs),
            "removed_refit": choices("removed", x_dev["removed"], budget, costs),
        }
        report, values = {}, {}
        for name, actions in gate.items():
            with_verification = name not in ("direct", "unconditional_revision")
            report[name], values[name] = score(cap(actions, budget), costs, uses_verification=with_verification)
        report["repeated_using_full_cap"], _ = score(gate["direct"], costs, repeats=[budget // WIDTH] * n)
        if budget >= WIDTH:
            x = x_dev["review"]
            remaining = budget - WIDTH
            treatments = {"intact": x, "constant": np.column_stack([np.full(n, 0.5), x[:, 1:]]),
                          "inverted": np.column_stack([1 - x[:, 0], x[:, 1:]]),
                          "shifted_plus_0_15": np.column_stack([np.clip(x[:, 0] + .15, 0, 1), x[:, 1:]])}
            intact = choices("review", x, remaining, costs)
            for name, packet in treatments.items():
                actions = choices("review", packet, remaining, costs)
                report[name], values[name] = score(actions, costs, reviewed=True, uses_verification=True)
                report[name]["choices_changed"] = sum(a != b for a, b in zip(actions, intact))
            shuffled = []
            within_evidence = [np.flatnonzero(mask) for mask in (x[:, 1] == 0, x[:, 1] == 1)]
            for _ in range(128):
                packet = x.copy()
                for indices in within_evidence:
                    packet[indices, 0] = rng.permutation(x[indices, 0])
                actions = choices("review", packet, remaining, costs)
                stats, _ = score(actions, costs, reviewed=True, uses_verification=True)
                shuffled.append((stats["mean_utility"], sum(a != b for a, b in zip(actions, intact))))
            report["shuffled_within_visible_evidence_strata"] = {
                "mean_utility": float(np.mean([p[0] for p in shuffled])),
                "mean_choices_changed": float(np.mean([p[1] for p in shuffled])),
            }
            repeat_n = [1 + int(outcome(row, action)[1].get("forward_passes", 0))
                        for row, action in zip(dev, intact)]
            report["matched_repeat"], values["matched_repeat"] = score(
                gate["direct"], costs, repeats=repeat_n, answer_mask=[a != "ABSTAIN" for a in intact],
            )
            report["matched_repeat_greedy"], _ = score(
                gate["direct"], costs, repeats=repeat_n, answer_mask=[a != "ABSTAIN" for a in intact], greedy=True,
            )
            if report["matched_repeat"]["optional_padded_input_slots"] != report["intact"]["optional_padded_input_slots"]:
                raise ValueError("Matched repeated reasoning deviated from padded input budget")
            report["utility_delta_cluster_intervals"] = {
                f"intact_minus_{name}": np.quantile(
                    [(values["intact"] - values[name])[index].mean() for index in bootstrap], [0.025, 0.975],
                ).tolist() for name in ("matched_repeat", "removed_refit", "retrieval_first")
            }
            if cost_name == "primary" and budget == 2 * WIDTH:
                strata = sorted({row["mode"] for row in dev})
                groups = {mode: [i for i, row in enumerate(dev) if row["mode"] == mode] for mode in strata}
                quotas = {mode: 4 * len(indices) // 5 for mode, indices in groups.items()}
                surplus = 4 * n // 5 - sum(quotas.values())
                priority = sorted(strata, key=lambda mode: (-(4 * len(groups[mode]) % 5), mode))
                for mode in priority[:surplus]:
                    quotas[mode] += 1
                selected = sorted(i for mode in strata for i in sorted(
                    groups[mode], key=lambda j: (-dev[j]["confidence"],
                                                 sha256(dev[j]["example_id"].encode()).hexdigest())
                )[:quotas[mode]])
                e10_correct = [bool(outcome(dev[i], intact[i])[0]) for i in selected]
                repeat_correct = [correct(dev[i], Counter(
                    [dev[i]["direct"], *sampled_repeats[dev[i]["example_id"]][:repeat_n[i]]]
                ).most_common(1)[0][0]) for i in selected]
                delta = np.asarray(repeat_correct) - np.asarray(e10_correct, dtype=int)
                totals_by_family = np.array([sum(delta[j] for j, i in enumerate(selected) if cohorts[i] == family)
                                              for family in sorted(set(cohorts))])
                randomization = [abs(float(totals_by_family @ np.asarray(signs)))
                                 for signs in product((-1, 1), repeat=len(totals_by_family))]
                rehearsal = {
                    "stage": "development-only common-coverage rehearsal", "eligible": len(selected),
                    "total": n, "common_coverage": len(selected) / n, "eligible_counts_by_mode": quotas,
                    "intact_correct": sum(e10_correct), "matched_repeat_correct": sum(repeat_correct),
                    "intact_minus_repeat_error_risk": float(delta.mean()),
                    "paired_family_sign_flip_p_two_sided": sum(v >= abs(delta.sum()) for v in randomization)
                    / len(randomization),
                    "optional_padded_input_slots_each": sum(repeat_n[i] for i in selected) * WIDTH,
                    "optional_forward_passes_each": sum(repeat_n[i] for i in selected),
                    "intact_late_abstentions_counted_as_errors": sum(intact[i] == "ABSTAIN" for i in selected),
                }
        result[f"{cost_name}/{budget}"] = report
    effects = {}
    for kind in ("direct", "retrieved", "revised"):
        y = [correct(row, row[kind]) if kind == "direct" else
             int(not correct(row, row["direct"]) and correct(row, row[kind])) for row in dev]
        effects[kind] = {"events": sum(y), **{
            f"auroc_{key}": (float(roc_auc_score(
                y, [row[key] if kind == "direct" else 1 - row[key] for row in dev])) if len(set(y)) == 2 else None)
            for key in ("review_score", "confidence")
        }}
    groups = {}
    for mode in sorted({row["mode"] for row in dev}):
        cases = [row for row in dev if row["mode"] == mode]
        groups[mode] = {"n": len(cases), "hits": sum(row["retrieval_hit"] for row in cases),
                        "correct": {kind: sum(correct(row, row[kind]) for row in cases) for kind in OUTPUTS},
                        "harmful_revision": sum(correct(row, row["direct"]) and not correct(row, row["revised"])
                                                for row in cases)}
    out = Path("results/phase6")
    (out / "regulation.json").write_text(json.dumps({
        "run_id": "phase6-regulation-development", "seed": SEED, "inputs": summary,
        "train": len(train), "development": n, "development_families": len(clusters),
        "repeated_sampling_temperature": 0.7, "repeated_sampling_decoding": "seeded constrained-label draws",
        "costs": COSTS, "controller_sha256": file_hash(control_path), "action_diagnostics": effects,
        "common_initial_inference": {
            "input_tokens": sum(row["direct_cost"]["input_tokens"] for row in dev),
            "padded_input_slots": WIDTH * n, "output_tokens": 0, "forward_passes": n,
            "batch_amortized_seconds": sum(row["direct_cost"]["latency_seconds"] for row in dev),
        },
        "common_coverage_rehearsal": rehearsal,
        "evidence_modes": groups, "budgets": result,
    }, indent=2), encoding="utf-8")
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4), layout="constrained")
    display = {"intact": "FT02 review + action values", "removed_refit": "Action values, no monitor",
               "matched_repeat": "Call-matched repetition", "retrieval_first": "Retrieval-first",
               "direct": "Direct", "unconditional_revision": "Unconditional revision"}
    primary = {budget: result[f"primary/{budget}"] for budget in BUDGETS}
    for policy, name in display.items():
        points = [(budget, policy_report[policy]) for budget, policy_report in primary.items()
                  if policy in policy_report]
        for axis, metric in zip(axes, ("mean_utility", "coverage")):
            axis.plot([budget for budget, _ in points], [data[metric] for _, data in points],
                      marker="o", linewidth=1.5, label=name)
            axis.grid(alpha=0.2)
            axis.set_xlabel("Padded input slot cap per theory")
            axis.set_xticks(BUDGETS)
    axes[0].set_ylabel("Mean utility")
    axes[1].set_ylabel("Coverage")
    axes[1].set_ylim(0, 1.05)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
                  fontsize=7, frameon=False)
    figure.savefig(out / "regulation_budget_curves.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
