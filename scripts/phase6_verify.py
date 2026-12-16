"""Verify the frozen analysis plan, independent historical refits and Phase VI run inventory."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.phase5_exact import REVISION, SHA256, read
from scripts.phase6_score import VARIANTS
from scripts.phase6_statistics import SEEDS
from scripts.train_qlora import file_hash

RUNS = Path("results/runs/phase6")
OUTPUT = Path("results/phase6")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay_phase5_regulation():
    import joblib
    import numpy as np

    from scripts.phase5_action_values import ACTIONS, COSTS
    from scripts.run_phase4_regulation import action_input
    from scripts.train_phase3_controller import (
        ControlledState,
        masked_predictions,
        threshold_action,
    )

    directory = Path("results/runs/phase5_trajectories_v2")
    source = [row for row in read(directory / "outcomes.jsonl") if row["split"] == "development"]
    targets = load(directory / "evaluation.json")
    old_fixed = joblib.load("checkpoints/phase3_monitors/MC02_calibrated_confidence.joblib")["model"]
    old_policy = joblib.load("checkpoints/phase3_controller/learned_controller.joblib")["model"]
    new_models = joblib.load("checkpoints/phase5/exact_action_values.joblib")["models"]["confidence"]
    features = np.asarray([action_input(row) for row in source])
    confidences = old_fixed.transform(features[:, 0])
    states = [ControlledState(float(c), int(f[1]), int(f[2]), 0, 1, 1, 0)
              for f, c in zip(features, confidences)]
    abstain, retrieve, revise, token_cost, latency_cost = COSTS["primary"]
    values = []
    for model, base in zip(new_models, (0, retrieve, revise)):
        correctness, tokens, delay = model.predict(features).T
        utility = (2 * np.clip(correctness, 0, 1) - 1 - base - token_cost * np.maximum(0, tokens)
                   - latency_cost * np.maximum(0, delay))
        values.append(utility)
    values.append(np.full(len(features), -abstain))
    actions = {
        "retrieval_first": ["ANSWER" if row["evidence_available"] else "RETRIEVE" for row in source],
        "action_value": [ACTIONS[i] for i in np.argmax(values, axis=0)],
        "original_fixed": [threshold_action(state) for state in states],
        "original_simulated": masked_predictions(old_policy, states),
    }
    fields = dict(zip(ACTIONS, ("direct", "retrieved", "revised", "abstained")))
    correct = {name: sum(row.get(fields[action]) == targets[row["example_id"]]
                         for row, action in zip(source, policy)) for name, policy in actions.items()}
    if correct != {"retrieval_first": 20, "action_value": 18, "original_fixed": 9, "original_simulated": 9}:
        raise ValueError(f"Unexpected Phase V regulation reproduction {correct}")
    return correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    protocol = Path("docs/research_protocol/phase6_confirmatory_protocol.md")
    record = load(protocol.with_suffix(".sha256.json"))
    protocol_sha256 = hashlib.sha256(protocol.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if protocol_sha256 != record["sha256"] or record["confirmatory_execution_authorized"]:
        raise ValueError("Protocol freeze or authorization flag violated")
    remediated = {}
    for phase, source in (("phase3", Path("results/phase3_monitors/metrics.json")),
                          ("phase4", Path("results/phase4/fresh_monitors/metrics.json"))):
        current = RUNS / f"remediation-{phase}" / "metrics.json"
        prior, replay = load(source), load(current)
        parts = ("models", "model_hashes", "learning_curves")
        if any(prior[part] != replay[part] for part in parts):
            raise ValueError(f"Unexpected numerical or artifact drift after remediation in {phase}")
        remediated[phase] = {"verified_exact": list(parts), "refit_metrics_sha256": file_hash(current)}
    training = {}
    for name in VARIANTS:
        legacy = load(Path("checkpoints/qwen-phase5") / name / "run_summary.json")
        for seed in SEEDS:
            directory = Path("checkpoints/qwen-phase6") / name / seed
            summary = directory / "run_summary.json"
            if not summary.is_file():
                if args.require_all:
                    raise ValueError(f"Missing trained adapter {name} seed {seed}")
                continue
            run = load(summary)
            digest = file_hash(directory / "adapter_model.safetensors")
            if (run["seed"] != int(seed) or not run["seeded_adapter_initialization"] or
                run["revision"] != REVISION or run["base_sha256"] != SHA256 or run["optimizer_steps"] != 24 or
                run["updated_parameter_tensors"] != 224 or
                not run["reloaded_probe"]["exact_adapter_tensor_match"] or
                run["train_sha256"] != legacy["train_sha256"] or run["validation_sha256"] != legacy["validation_sha256"]
                or run["adapter_sha256"] != digest):
                raise ValueError(f"Configuration or integrity mismatch {name} seed {seed}")
            fields = ("git_commit", "seed", "revision", "optimizer_steps", "best_checkpoint", "metrics", "validation",
                      "peak_allocated_bytes", "elapsed_seconds", "processed_input_tokens", "compute_dtype",
                      "gpu", "train_sha256", "validation_sha256", "adapter_sha256", "reloaded_probe")
            training[f"{name}/{seed}"] = {k: run[k] for k in fields} | {"run_summary_sha256": file_hash(summary)}
    if len({r["adapter_sha256"] for r in training.values()}) != len(training):
        raise ValueError("Adapter digest reused across objective or seed")
    if args.require_all:
        for seed in ("historical", *SEEDS):
            manifest = load(RUNS / f"scores-{seed}" / "manifest.json")
            if manifest["n"] != 144 or manifest["test_opened"]:
                raise ValueError(f"Unexpected paired manifest for seed {seed}")
            if seed != "historical" and any(
                manifest["adapter_hashes"][name] != training[f"{name}/{seed}"]["adapter_sha256"] for name in VARIANTS
            ):
                raise ValueError(f"Scored adapter differs for seed {seed}")
        trajectory = load(OUTPUT / "regulation.json")
        if trajectory["development"] != 96 or trajectory["train"] != 144 or trajectory["inputs"]["test_opened"]:
            raise ValueError("Unexpected trajectory counts or confirmatory state")
        budgets = trajectory["budgets"]
        for comparison in budgets.values():
            if "matched_repeat" not in comparison:
                continue
            for field in ("optional_padded_input_slots", "optional_forward_passes", "coverage"):
                if comparison["intact"][field] != comparison["matched_repeat"][field]:
                    raise ValueError(f"Unequal matched-control {field}")
        paired = load(OUTPUT / "paired_development.json")
        reference = {"FT00": (62, 62), "FT01-V2": (103, 83), "FT02-V2": (85, 107), "FT03": (100, 108)}
        for name, expected in reference.items():
            historical = paired["runs"]["historical"]["model_metrics"][name]
            if (historical["reasoning_correct"], historical["review"]["archived_frozen"]["correct"]) != expected:
                raise ValueError(f"Historical paired count differed for {name}")
        frozen = load(OUTPUT / "phase5_reproduction.json")
        if frozen["cases"] != 432 or frozen["candidate_agreement"] != 432 or frozen["test_opened"]:
            raise ValueError("Historical candidate collection did not reproduce")
        latency = load(OUTPUT / "latency_rehearsal.json")
        if (latency["test_opened"] or latency["padded_width"] != 224 or latency["batch_size"] != 8
            or any(len(latency[phase]["serial_seconds"]) != 8 for phase in ("reasoning", "review"))):
            raise ValueError("Incomplete development timing rehearsal")
    (OUTPUT / "run_registry.json").write_text(json.dumps({
        "run_id": "phase6-verification", "protocol_canonical_text_sha256": protocol_sha256, "test_opened": False,
        "phase5_regulation_replay_correct_out_of_24": replay_phase5_regulation(),
        "historical_monitor_refits": remediated, "trained_adapters": training,
    }, indent=2), encoding="utf-8")
    print(f"Verified Phase VI protocol, two historical monitor refits, and {len(training)} independent adapters.")


if __name__ == "__main__":
    main()
