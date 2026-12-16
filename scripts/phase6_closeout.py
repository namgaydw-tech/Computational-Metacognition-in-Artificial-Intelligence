"""Prepare, execute and score a strictly development-only live protocol rehearsal."""
import argparse
import json
import math
import random
import subprocess
import time
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from retrieval import BM25Index, EvidenceDocument
from scripts.phase5_data import review_prompt
from scripts.phase5_exact import LABELS, MODEL, REVISION, encode, open_base, read, score, write
from scripts.phase6_trajectories import WIDTH, make_cases
from scripts.train_qlora import file_hash
from verification import ForwardChainer, Literal, Rule

ROOT = Path("results/runs/phase6_closeout")
RESULTS = Path("results/phase6")
PROTOCOL = Path("docs/research_protocol/phase6_confirmatory_protocol.md")
ADAPTER = Path("checkpoints/qwen-phase5/FT02-V2")
POLICY = Path("checkpoints/phase6/action_values.joblib")
CALIBRATOR = Path("checkpoints/phase3_monitors/MC02_calibrated_confidence.joblib")
SEED = 20261222
FIELDS = {"example_id", "split", "family", "mode", "entity", "evidence", "question", "visible_logic"}
REPEATS = (" Check the premises before deciding.", " Check the counterexample and decide.")
PROMPT = "Evidence: {evidence}\nClaim: {question}\nOutput True, False, or Unknown.{suffix}"
REVISION_SUFFIX = " Reconsider the proposed answer {candidate}."
REVIEW_LABELS = ("Correct", "Incorrect")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(path)


def protocol_hash():
    actual = sha256(PROTOCOL.read_text(encoding="utf-8").encode()).hexdigest()
    expected = load(PROTOCOL.with_suffix(".sha256.json"))["sha256"]
    if actual != expected:
        raise ValueError("Frozen protocol hash differs")
    return actual


def prepare():
    import joblib

    ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    compiled = make_cases(include_visible_logic=True)
    packets = [{k: r[k] for k in FIELDS} for r in compiled if r["split"] == "development"]
    train = {r["family"] for r in compiled if r["split"] == "train"}
    if train & {r["family"] for r in packets}:
        raise ValueError("Training and rehearsal family overlap")
    ids = {r["example_id"] for r in packets}
    write(ROOT / "inputs.jsonl", packets)
    write(ROOT / "corpus.jsonl", [{"id": r["example_id"], "text": r["document"]}
                                 for r in compiled if r["example_id"] in ids and r["document"]])
    save(ROOT / "targets.json", {r["example_id"]: r["gold"] for r in compiled if r["example_id"] in ids})
    saved = load(RESULTS / "regulation.json")
    if file_hash(POLICY) != saved["controller_sha256"]:
        raise ValueError("Frozen regulation policy differs")
    if file_hash(ADAPTER / "adapter_model.safetensors") != load(ADAPTER / "run_summary.json")["adapter_sha256"]:
        raise ValueError("Frozen FT02 adapter differs")
    ridge = joblib.load(POLICY)["review"]
    calibration = joblib.load(CALIBRATOR)["model"].model
    bindings = [MODEL / name for name in ("config.json", "generation_config.json", "tokenizer.json",
                                          "tokenizer_config.json", "merges.txt", "vocab.json")]
    bindings += [ADAPTER / name for name in ("adapter_model.safetensors", "adapter_config.json")]
    bindings += [POLICY, CALIBRATOR, Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute()
                 else Path(__file__)]
    bindings += [Path("scripts/phase5_data.py"), Path("scripts/phase5_exact.py"),
                 Path("scripts/phase6_trajectories.py"),
                 ROOT / "inputs.jsonl", ROOT / "corpus.jsonl"]
    save(ROOT / "contract.json", {
        "protocol_sha256": protocol_hash(), "stage": "development-only live rehearsal",
        "revision": REVISION, "hashes": {p.as_posix(): file_hash(p) for p in bindings},
        "seed": SEED, "coverage_target": .8, "width": WIDTH, "max_optional_forwards": 2, "batch_size": 8,
        "rules": {"direct": PROMPT, "revision_suffix": REVISION_SUFFIX, "repeat_suffixes": REPEATS,
                  "review_example": review_prompt({"evidence": "{evidence}", "question": "{question}",
                                                   "candidate": "{candidate}"})},
        "costs": {"abstain": .30, "retrieval": .08, "revision": .12, "slot": .0001, "second": .005},
        "policy": [{"weights": m.coef_.tolist(), "bias": float(m.intercept_)} for m in ridge],
        "prior_correctness_calibration": {"weight": float(calibration.coef_[0, 0]),
                                          "bias": float(calibration.intercept_[0])},
        "training_seeds": [20261218, 20261219, 20261220],
        "reasoning_labels": LABELS, "review_labels": REVIEW_LABELS,
        "missing_rule": "eligible absent label is an error; run-wide infrastructure failures stop publication",
    })
    save(ROOT / "evaluation_contract.json", {"target_sha256": file_hash(ROOT / "targets.json")})


def verify_inputs():
    contract = load(ROOT / "contract.json")
    if (contract["protocol_sha256"] != protocol_hash()
        or any(file_hash(Path(path)) != expected for path, expected in contract["hashes"].items())):
        raise ValueError("Rehearsal binding differs")
    rows = read(ROOT / "inputs.jsonl")
    if (len(rows) != 96 or len({r["example_id"] for r in rows}) != len(rows)
        or any(set(row) != FIELDS or row["split"] != "development" for row in rows)):
        raise ValueError("Input is not the allow-listed development rehearsal")
    return contract, rows


def eligible(rows, direct):
    modes = sorted({r["mode"] for r in rows})
    groups = {mode: [r for r in rows if r["mode"] == mode] for mode in modes}
    quotas = {mode: 4 * len(group) // 5 for mode, group in groups.items()}
    priority = sorted(modes, key=lambda mode: (-(4 * len(groups[mode]) % 5), mode))
    for mode in priority[:4 * len(rows) // 5 - sum(quotas.values())]:
        quotas[mode] += 1
    return [r for mode in modes for r in sorted(groups[mode], key=lambda r: (
        -max(direct[r["example_id"]]["p"]), sha256(r["example_id"].encode()).hexdigest(),
    ))[:quotas[mode]]]


def decision(contract, confidence, verifier, initial):
    x = [confidence, verifier != "Unknown", verifier == initial, verifier == "True", verifier == "False"]
    charges = contract["costs"]
    options = ("ANSWER", "RETRIEVE", "REVISE", "ABSTAIN")
    utility = [2 * max(0, min(1, sum(w * f for w, f in zip(m["weights"], x)) + m["bias"])) - 1 - cost
               for m, cost in zip(contract["policy"], (0, charges["retrieval"] + WIDTH * charges["slot"],
                                                       charges["revision"] + WIDTH * charges["slot"]))]
    return options[max(range(4), key=[*utility, -charges["abstain"]].__getitem__)]


def execute(name, stop_after, inject):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training

    contract, cases = verify_inputs()
    destination = ROOT / name
    destination.mkdir(exist_ok=True)
    binding = {"contract_sha256": file_hash(ROOT / "contract.json"), "injection": inject}
    if (destination / "final.json").is_file():
        raise ValueError("Completed run is immutable")
    path = destination / "checkpoint.json"
    prior = load(path) if path.exists() else {"binding": binding, "direct": {}, "results": {}}
    if prior["binding"] != binding:
        raise ValueError("Checkpoint belongs to a different run contract")
    resumed = len(prior["results"])
    direct = prior["direct"]
    decisions = prior["results"]
    base, tokenizer = open_base()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()

    def infer(model, prompts, labels):
        started = time.perf_counter()
        lengths = encode(tokenizer, prompts)["attention_mask"].sum(1).tolist()
        if max(lengths) > WIDTH:
            raise ValueError("Prompt exceeds the frozen padded envelope")
        output, _ = score(model, tokenizer, prompts, labels, padding_width=WIDTH)
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - started) / len(prompts)
        return [{"p": p, "label": labels[p.index(max(p))], "input_tokens": length, "seconds": seconds}
                for p, length in zip(output.softmax(1).tolist(), lengths)]

    def prompt(row, evidence=None, suffix=""):
        return PROMPT.format(evidence=evidence or row["evidence"], question=row["question"], suffix=suffix)

    if not direct:
        for start in range(0, len(cases), 8):
            batch = cases[start:start + 8]
            observed = infer(base, [prompt(r) for r in batch], LABELS)
            direct.update((r["example_id"], value) for r, value in zip(batch, observed))
        save(path, prior)
    chosen = eligible(cases, direct)
    if not set(decisions) <= {r["example_id"] for r in chosen}:
        raise ValueError("Checkpoint contains decisions outside the common coverage mask")
    review_base, _ = open_base()
    review = PeftModel.from_pretrained(prepare_model_for_kbit_training(
        review_base, use_gradient_checkpointing=False).eval(), ADAPTER).eval()
    bank = BM25Index([EvidenceDocument(r["id"], r["text"], "controlled development", "phase6-closeout")
                      for r in read(ROOT / "corpus.jsonl")])

    for index, row in enumerate(chosen):
        key = row["example_id"]
        if key in decisions:
            continue
        first = direct[key]
        logic = row["visible_logic"]
        tick = time.perf_counter()
        verifier = ForwardChainer([Literal(*a) for a in logic["facts"]],
                                  [Rule(tuple(Literal(*a) for a in body), Literal(*head))
                                   for body, head in logic["rules"]]).verify(Literal(*logic["query"])).status.value
        verifier = verifier.title()
        verify_seconds = time.perf_counter() - tick
        correctness = infer(review, [review_prompt(dict(row, candidate=first["label"]))], REVIEW_LABELS)[0]
        action = decision(contract, correctness["p"][0], verifier, first["label"])
        selected = first["label"]
        calls = [correctness]
        search_seconds = 0.0
        if action == "RETRIEVE":
            tick = time.perf_counter()
            hits = bank.search(row["entity"], top_k=1, budget=1)
            search_seconds = time.perf_counter() - tick
            if hits:
                calls.extend(infer(base, [prompt(row, evidence=f"{row['evidence']} {hits[0].text}")], LABELS))
                selected = calls[-1]["label"]
        elif action == "REVISE":
            calls.extend(infer(base, [prompt(row, suffix=REVISION_SUFFIX.format(candidate=first["label"]))], LABELS))
            selected = calls[-1]["label"]
        elif action == "ABSTAIN":
            selected = None
        votes = [first["label"]]
        repeats = []
        for turn, suffix in enumerate(REPEATS[:len(calls)]):
            repeat = infer(base, [prompt(row, suffix=suffix)], LABELS)[0]
            repeats.append(repeat)
            rng = random.Random(f"{SEED}:{key}:{turn}")
            votes.extend(rng.choices(LABELS, weights=[p ** (1 / .7) for p in repeat["p"]]))
        repeated = Counter(votes).most_common(1)[0][0]
        failures = ["intact_abstained"] if selected is None else []
        if inject and index == 0:
            selected = None
            failures.append("injected_missing_intact_output")
        if inject and index == 1:
            repeated = None
            failures.append("injected_missing_repeat_output")
        calibration = contract["prior_correctness_calibration"]
        estimate = 1 / (1 + math.exp(-(calibration["bias"] + calibration["weight"] * max(first["p"]))))
        decisions[key] = {
            "family": row["family"], "action": action, "visible_verifier": verifier,
            "ft02_correctness": correctness["p"][0], "calibrated_initial_correctness": estimate,
            "intact": selected, "repeat": repeated, "failures": failures,
            "optional_forwards_each": len(calls), "intact_input_tokens": sum(c["input_tokens"] for c in calls),
            "repeat_input_tokens": sum(c["input_tokens"] for c in repeats),
            "intact_seconds": sum(c["seconds"] for c in calls) + verify_seconds + search_seconds,
            "repeat_seconds": sum(c["seconds"] for c in repeats),
            "search_calls": int(action == "RETRIEVE"), "revision_calls": int(action == "REVISE"),
        }
        save(path, prior)
        if stop_after is not None and len(decisions) == stop_after:
            print(f"Checkpointed {stop_after} eligible cases")
            return
    save(destination / "final.json", {
        **binding, "run_id": f"phase6-closeout-{name}", "test_opened": False,
        "checkpoint_sha256": file_hash(path), "resumed_cases": resumed,
        "gpu": torch.cuda.get_device_name(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds_this_process": time.perf_counter() - began,
        "commit_at_execution": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    })


def evaluate(name):
    import matplotlib.pyplot as plt
    import numpy as np

    from scripts.phase6_statistics import binary

    contract, rows = verify_inputs()
    directory = ROOT / name
    footer = load(directory / "final.json")
    path = directory / "checkpoint.json"
    if (file_hash(path) != footer["checkpoint_sha256"]
        or footer["contract_sha256"] != file_hash(ROOT / "contract.json")):
        raise ValueError("Finalized inference digest mismatch")
    target_path = ROOT / "targets.json"
    if file_hash(target_path) != load(ROOT / "evaluation_contract.json")["target_sha256"]:
        raise ValueError("Offline development target digest mismatch")
    targets = load(target_path)
    prior = load(path)
    decisions = prior["results"]
    if set(decisions) != {r["example_id"] for r in eligible(rows, prior["direct"])}:
        raise ValueError("Eligible records disappeared before evaluation")
    arms = [[], []]
    blocks = {}
    for key, row in decisions.items():
        errors = [int(row[a] != targets[key]) for a in ("intact", "repeat")]
        for arm, error in zip(arms, errors):
            arm.append(error)
        blocks.setdefault(row["family"], []).append(errors[0] - errors[1])
    rng = np.random.default_rng(SEED)
    totals = np.array([sum(v) for v in blocks.values()])
    counts = np.array([len(v) for v in blocks.values()])
    groups = rng.integers(len(blocks), size=(10000, len(blocks)))
    draws = totals[groups].sum(axis=1) / counts[groups].sum(axis=1)
    permutations = np.array(list(product((-1, 1), repeat=len(blocks))))
    forwards = sum(r["optional_forwards_each"] for r in decisions.values())
    y = [prior["direct"][key]["label"] == targets[key] for key in decisions]
    measures = {name: binary(y, [r[name] for r in decisions.values()])
                for name in ("ft02_correctness", "calibrated_initial_correctness")}
    output = {
        **footer, "evaluation_sha256": file_hash(target_path), "total": len(rows), "eligible": len(decisions),
        "coverage": len(decisions) / len(rows), "error_counts": dict(zip(("intact", "repeat"), map(sum, arms))),
        "risk_difference_intact_minus_repeat": float(np.mean(arms[0]) - np.mean(arms[1])),
        "paired_family_bootstrap_ci95": np.quantile(draws, [.025, .975]).tolist(),
        "paired_exact_sign_flip_p": float(np.mean(np.abs(permutations @ totals) >= abs(totals.sum()))),
        "optional_forwards_each": forwards, "padded_input_positions_each": forwards * contract["width"],
        "realized_label_coverage": {a: sum(r[a] is not None for r in decisions.values()) / len(rows)
                                    for a in ("intact", "repeat")},
        "optional_unpadded_input_tokens": {arm: sum(r[f"{arm}_input_tokens"] for r in decisions.values())
                                           for arm in ("intact", "repeat")},
        "optional_serial_component_latency_seconds": {arm: sum(r[f"{arm}_seconds"] for r in decisions.values())
                                                      for arm in ("intact", "repeat")},
        "output_tokens_constrained": 0, "verification_calls": len(decisions),
        "search_calls": sum(r["search_calls"] for r in decisions.values()),
        "revision_calls": sum(r["revision_calls"] for r in decisions.values()),
        "failures": dict(Counter(f for r in decisions.values() for f in r["failures"])), "monitoring": measures,
    }
    figure, axis = plt.subplots(figsize=(4.5, 3.5), layout="constrained")
    axis.bar(("FT02 + action values", "Matched repetition"), [np.mean(a) for a in arms])
    axis.set(ylabel="Reasoning error on eligible cases", ylim=(0, 1))
    chart = RESULTS / f"closeout_{name}.png"
    figure.savefig(chart, dpi=160)
    plt.close(figure)
    save(RESULTS / f"closeout_{name}.json", {**output, "figure_sha256": file_hash(chart)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "execute", "evaluate"))
    parser.add_argument("--name", choices=("live", "faults"), default="live")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--inject", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "execute":
        execute(args.name, args.stop_after, args.inject)
    else:
        evaluate(args.name)
