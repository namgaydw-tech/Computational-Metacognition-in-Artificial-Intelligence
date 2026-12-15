"""Learn separate correctness outcomes for realized actions on the existing trajectory split."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from scripts.run_phase4_regulation import action_input
from scripts.train_phase3_controller import ControlledState, masked_predictions, threshold_action

ACTIONS = ("ANSWER", "RETRIEVE", "REVISE", "ABSTAIN")
FIELDS = ("direct", "retrieved", "revised")
COSTS = {"primary": (0.30, 0.08, 0.12, 0.0001, 0.005),
         "cheap_search": (0.30, 0.02, 0.12, 0.0001, 0.005),
         "costly_errors": (0.15, 0.08, 0.12, 0.0001, 0.005)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/runs/phase4_regulation"))
    parser.add_argument("--name", default="action_values")
    args = parser.parse_args()
    root = args.root
    rows = [json.loads(line) for line in (root / "outcomes.jsonl").read_text().splitlines()]
    labels = json.loads((root / "evaluation.json").read_text())
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "development"]

    def outcome(row, action):
        if action == 3:
            return None, 0, 0.0
        cost = row.get(f"{ACTIONS[action].lower()}_cost", {})
        return (int(row[FIELDS[action]] == labels[row["example_id"]]),
                cost.get("input_tokens", 0) + cost.get("output_tokens", 0), cost.get("latency_seconds", 0.0))

    has_review = all("review_score" in row for row in rows)
    if has_review and ({row["template_id"] for row in train} & {row["template_id"] for row in dev}):
        raise ValueError("Trajectory templates cross partitions")

    def inputs(row, signal):
        features = action_input(row)
        if signal == "removed":
            return features[1:]
        if signal == "review":
            features[0] = row["review_score"]
        return features

    fitted = {}
    for signal in ("confidence", "removed", "review") if has_review else ("confidence", "removed"):
        x = np.array([inputs(row, signal) for row in train])
        fitted[signal] = [Ridge(alpha=1).fit(x, [outcome(row, action) for row in train]) for action in range(3)]
    prior = joblib.load("checkpoints/phase3_controller/learned_controller.joblib")["model"]
    calibration = joblib.load("checkpoints/phase3_monitors/MC02_calibrated_confidence.joblib")["model"]
    report = {}
    for setting, (abstention, retrieval, revision, token_cost, time_cost) in COSTS.items():
        base = (0, retrieval, revision)

        def decide(obs, signal="confidence", *, base=base, token_cost=token_cost,
                   time_cost=time_cost, abstention=abstention):
            expected = [estimator.predict([obs])[0] for estimator in fitted[signal]]
            utility = [np.clip(p, 0, 1) * 2 - 1 - cost - max(tokens, 0) * token_cost
                       - max(seconds, 0) * time_cost
                       for (p, tokens, seconds), cost in zip(expected, base)]
            return int(np.argmax([*utility, -abstention]))

        def score(actions, use_review=False, *, case_utilities=False, base=base, token_cost=token_cost,
                  time_cost=time_cost, abstention=abstention):
            terminal = [outcome(row, action) for row, action in zip(dev, actions)]
            monitoring = [row.get("review_cost", {}) if use_review else {} for row in dev]
            utilities = [(-abstention if action == 3 else 2 * success - 1 - base[action])
                         - (tokens + monitor.get("input_tokens", 0)) * token_cost
                         - (seconds + monitor.get("latency_seconds", 0)) * time_cost
                         for action, (success, tokens, seconds), monitor in zip(actions, terminal, monitoring)]
            if case_utilities:
                return np.asarray(utilities)
            direct = [outcome(row, 0)[0] for row in dev]
            answered = sum(a != 3 for a in actions)
            correct = sum(ok == 1 for ok, _, _ in terminal)
            return {"mean_utility": float(np.mean(utilities)), "coverage": answered / len(dev),
                    "correct": correct, "accuracy": correct / len(dev),
                    "selective_risk": (answered - correct) / answered if answered else None,
                    "actions": dict(Counter(ACTIONS[a] for a in actions)),
                    "introduced": sum(initial == 1 and final[0] == 0 for initial, final in zip(direct, terminal)),
                    "corrected": sum(initial == 0 and final[0] == 1 for initial, final in zip(direct, terminal)),
                    "unchanged_incorrect": sum(initial == 0 and final[0] == 0
                                               for initial, final in zip(direct, terminal)),
                    "unnecessary_revision": sum(a == 2 and initial == 1
                                                for a, initial in zip(actions, direct)),
                    "retrieval_misses": sum(a == 1 and row.get("retrieval_hit") is False
                                            for a, row in zip(actions, dev)),
                    "optional_tokens": sum(tokens for _, tokens, _ in terminal)
                    + sum(m.get("input_tokens", 0) for m in monitoring),
                    "optional_seconds_batch_amortized": sum(seconds for _, _, seconds in terminal)
                    + sum(m.get("latency_seconds", 0) for m in monitoring)}

        obs = [action_input(row) for row in dev]
        states = [ControlledState(float(calibration.transform([v[0]])[0]), v[1], v[2], 0, 1, 1, 0)
                  for v in obs]
        gates = {
            "original_fixed": [ACTIONS.index(threshold_action(state)) for state in states],
            "original_simulated": [ACTIONS.index(action) for action in masked_predictions(prior, states)],
            "retrieval_first": [0 if v[1] else 1 for v in obs],
            "confidence_only": [0 if v[0] >= 0.75 else 3 for v in obs],
            "verifier_only_gate": [0 if v[2] else 3 for v in obs],
            "no_revision_direct": [0] * len(dev),
            "unconditional_revision": [2] * len(dev),
            "confidence_gated_revision": [2 if v[0] < 0.75 else 0 for v in obs],
            "evidence_gated_revision": [2 if not v[2] else 0 for v in obs],
            "action_value": [decide(v) for v in obs],
            "removed_refit": [decide(v[1:], "removed") for v in obs],
            "constant_signal": [decide([0.5, *v[1:]]) for v in obs],
            "inverted_signal": [decide([1-v[0], *v[1:]]) for v in obs],
        }
        report[setting] = {name: score(actions) for name, actions in gates.items()}
        verifier_correct = sum(row["visible_verifier"] == labels[row["example_id"]] for row in dev)
        report[setting]["verifier_only_visible_label"] = {
            "correct": verifier_correct, "coverage": 1.0,
            "selective_risk": 1 - verifier_correct / len(dev),
            "mean_utility": 2 * verifier_correct / len(dev) - 1,
        }
        if has_review:
            review = [inputs(row, "review") for row in dev]
            variants = {"intact": [decide(v, "review") for v in review],
                        "constant": [decide([0.5, *v[1:]], "review") for v in review],
                        "perturbed": [decide([1 - v[0], *v[1:]], "review") for v in review]}
            intact = variants["intact"]
            if setting == "primary":
                schedule = {row["example_id"]: {
                    "review_tokens": row["review_cost"]["input_tokens"],
                    "extra_tokens": row.get(f"{ACTIONS[action].lower()}_cost", {}).get("input_tokens", 0),
                } for row, action in zip(dev, intact)}
                (root / "matched_compute_schedule.json").write_text(
                    json.dumps({"per_case": schedule, "token_cost": token_cost, "time_cost": time_cost}, indent=2),
                    encoding="utf-8",
                )
            for name, actions in variants.items():
                report[setting][f"integrated_{name}"] = {
                    **score(actions, use_review=True),
                    "choices_changed_vs_intact": sum(a != b for a, b in zip(intact, actions)),
                }
            permutations = np.random.default_rng(20261216)
            shuffled = [[decide([p, *v[1:]], "review")
                         for p, v in zip(permutations.permutation([v[0] for v in review]), review)]
                        for _ in range(128)]
            report[setting]["integrated_shuffled"] = {
                "mean_utility": float(np.mean([score(actions, use_review=True)["mean_utility"]
                                               for actions in shuffled])),
                "mean_choices_changed": float(np.mean([sum(a != b for a, b in zip(intact, actions))
                                                       for actions in shuffled])),
            }
            template_ids = sorted({row["template_id"] for row in dev})
            clusters = [np.flatnonzero([row["template_id"] == key for row in dev]) for key in template_ids]
            draws = permutations.integers(len(clusters), size=(1000, len(clusters)))
            bootstrap = [np.concatenate([clusters[index] for index in draw]) for draw in draws]
            contrasts = {
                "action_value_minus_retrieval_first": score(gates["action_value"], case_utilities=True)
                - score(gates["retrieval_first"], case_utilities=True),
                "integrated_minus_removed_refit": score(intact, use_review=True, case_utilities=True)
                - score(gates["removed_refit"], case_utilities=True),
            }
            report[setting]["four_template_bootstrap_utility_delta_95_exploratory"] = {
                name: np.quantile([delta[draw].mean() for draw in bootstrap], (0.025, 0.975)).tolist()
                for name, delta in contrasts.items()
            }
        if all("repeat" in row for row in dev):
            replay = [int(row["repeat"] == labels[row["example_id"]]) for row in dev]
            direct = [outcome(row, 0)[0] for row in dev]
            report[setting]["one_extra_forward"] = {
                "correct": sum(replay), "coverage": 1.0,
                "selective_risk": 1 - sum(replay) / len(replay),
                "mean_utility": float(np.mean([ok * 2 - 1 - row["repeat_cost"]["input_tokens"] * token_cost
                                              - row["repeat_cost"]["latency_seconds"] * time_cost
                                              for ok, row in zip(replay, dev)])),
                "corrected": sum(a == 0 and b == 1 for a, b in zip(direct, replay)),
                "introduced": sum(a == 1 and b == 0 for a, b in zip(direct, replay)),
                "optional_tokens": sum(row["repeat_cost"]["input_tokens"] for row in dev),
            }
        rng = np.random.default_rng(20261216)
        permuted = [score([decide([p, *v[1:]]) for p, v in zip(rng.permutation([v[0] for v in obs]), obs)])
                    ["mean_utility"] for _ in range(128)]
        report[setting]["shuffled_mean_utility"] = float(np.mean(permuted))
    out = Path("results/phase5")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path("checkpoints/phase5") / f"{args.name}.joblib"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": fitted, "actions": ACTIONS, "costs": COSTS}, checkpoint)
    discrimination = {}
    for key in ("confidence", "review_score") if has_review else ("confidence",):
        for target, action in (("direct_correct", 0), ("retrieve_corrects", 1), ("revise_corrects", 2)):
            initial = [outcome(row, 0)[0] for row in dev]
            realized = [outcome(row, action)[0] for row in dev]
            y = realized if action == 0 else [int(a == 0 and b == 1) for a, b in zip(initial, realized)]
            predictor = [row[key] if action == 0 else 1 - row[key] for row in dev]
            discrimination[f"{key}_{target}"] = {
                "events": sum(y), "auroc": float(roc_auc_score(y, predictor)) if len(set(y)) == 2 else None,
            }
    by_mode = {}
    if has_review:
        for mode in sorted({row["evidence_mode"] for row in dev}):
            cases = [row for row in dev if row["evidence_mode"] == mode]
            by_mode[mode] = {
                "n": len(cases), "hits": sum(row["retrieval_hit"] for row in cases),
                "wrong_after_hit": sum(row["retrieval_hit"] and not outcome(row, 1)[0] for row in cases),
                "unsupported_revision_changes": sum(
                    row["revised"] != row["direct"] and row["revised"] != row["visible_verifier"]
                    for row in cases
                ),
                "correct": {action: sum(outcome(row, i)[0] for row in cases)
                            for i, action in enumerate(ACTIONS[:3])},
            }
    (out / f"{args.name}.json").write_text(json.dumps({
        "run_id": "phase5-action-value-replay", "seed": 20261216, "costs": COSTS,
        "train": len(train), "development": len(dev), "settings": report,
        "stage": "constructed trajectory development replay", "test_opened": False,
        "model_revision": rows[0]["model_revision"],
        "outcomes_sha256": sha256((root / "outcomes.jsonl").read_bytes()).hexdigest(),
        "evaluation_sha256": sha256((root / "evaluation.json").read_bytes()).hexdigest(),
        "controller_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "development_signal_diagnostics": discrimination,
        "development_evidence_modes": by_mode,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
