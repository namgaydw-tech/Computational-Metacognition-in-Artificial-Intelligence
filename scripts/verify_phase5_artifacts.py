"""Verify the recovered Phase V evidence and protected Phase IV baseline."""
import json
from pathlib import Path

from scripts.phase5_exact import DATA, MODEL, REVISION, SHA256, read
from scripts.train_qlora import file_hash


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    report = load(DATA / "collection.json")
    verify(file_hash(MODEL / "model.safetensors") == SHA256 == report["checkpoint_sha256"], "Base checkpoint")
    verify(file_hash(DATA / "candidates.jsonl") == report["candidates_sha256"], "Candidate file")
    original = load(Path("results/phase4/analysis.json"))
    reproduced = load(Path("results/runs/phase5_phase4_repro/analysis.json"))
    verify(original == reproduced, "Phase IV analysis drift")
    cases = read(DATA / "inputs_inference.jsonl")
    audit = load(DATA / "training_manifest.json")
    verify(file_hash(DATA / "inputs_inference.jsonl") == audit["inference_packet_sha256"], "Inference file")
    for filename, field in (("gold.jsonl", "gold_sha256"), ("verified_evidence.jsonl", "evidence_verification_sha256")):
        verify(file_hash(DATA / filename) == audit[field], f"{filename} hash")
    verify(len(cases) == len({row["theory_id"] for row in cases}) == 432, "Missing or repeated theory")
    verify(all(row["split"] in {"train", "calibration", "development"} for row in cases), "Unexpected partition")
    verify(all(set(row).isdisjoint({"gold", "correct", "label", "proof", "verifier"}) for row in cases),
           "Evaluation metadata in the inference packet")
    scores = load(Path("results/phase5/adapters.json"))
    for phase, names in ((4, ("FT01", "FT02")), (5, ("FT01-V2", "FT02-V2", "FT03"))):
        for name in names:
            path = Path(f"checkpoints/qwen-phase{phase}") / name
            run = load(path / "run_summary.json")
            verify(run["revision"] == REVISION and run["base_sha256"] == SHA256, f"{name} model provenance")
            verify(file_hash(path / "adapter_model.safetensors") == run["adapter_sha256"], f"{name} adapter hash")
            verify(run["reloaded_probe"]["exact_adapter_tensor_match"] and run["updated_parameter_tensors"] == 224,
                   f"{name} saved tensor verification")
            if phase == 4:
                verify(run == load(Path("results/phase4") / f"{name}.json"), f"{name} baseline summary drift")
                verify(scores["phase4_reloaded_probe"][name]["top_token_match"], f"{name} Phase IV probe")
            else:
                verify(file_hash(DATA / f"{name}_train.jsonl") == run["train_sha256"], f"{name} training hash")
                verify(file_hash(DATA / f"{name}_development.jsonl") == run["validation_sha256"],
                       f"{name} development hash")
                verify(run["optimizer_steps"] == 24 and name in scores["scores"], f"{name} completion")
    for name in ("action_values", "exact_action_values"):
        path = Path("checkpoints/phase5") / f"{name}.joblib"
        aggregate = load(Path("results/phase5") / f"{name}.json")
        verify(file_hash(path) == aggregate["controller_sha256"], f"{name} hash")
    print("Verified 432 theory-disjoint packets, exact Qwen checkpoint, five adapters, two controllers, and Phase IV replay.")


if __name__ == "__main__":
    main()
