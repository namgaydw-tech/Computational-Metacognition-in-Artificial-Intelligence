"""Verify the frozen analysis plan, independent historical refits and Phase VI run inventory."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.phase5_exact import REVISION, SHA256
from scripts.phase6_score import VARIANTS
from scripts.phase6_statistics import SEEDS
from scripts.train_qlora import file_hash

RUNS = Path("results/runs/phase6")
OUTPUT = Path("results/phase6")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    protocol = Path("docs/research_protocol/phase6_confirmatory_protocol.md")
    record = load(protocol.with_suffix(".sha256.json"))
    actual = hashlib.sha256(protocol.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if actual != record["sha256"] or record["confirmatory_execution_authorized"]:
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
            actual = paired["runs"]["historical"]["model_metrics"][name]
            if (actual["reasoning_correct"], actual["review"]["archived_frozen"]["correct"]) != expected:
                raise ValueError(f"Historical paired count differed for {name}")
    (OUTPUT / "run_registry.json").write_text(json.dumps({
        "run_id": "phase6-verification", "protocol_canonical_text_sha256": actual, "test_opened": False,
        "historical_monitor_refits": remediated, "trained_adapters": training,
    }, indent=2), encoding="utf-8")
    print(f"Verified Phase VI protocol, two historical monitor refits, and {len(training)} independent adapters.")


if __name__ == "__main__":
    main()
