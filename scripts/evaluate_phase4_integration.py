"""Small uncalibrated E10 development pilot on unseen controlled trajectories."""
import argparse
import json
from collections import Counter
from pathlib import Path

from data.phase4_cases import inputs
from retrieval import BM25Index, EvidenceDocument
from scripts.download_phase4_weights import REVISION, SHA256
from scripts.train_qlora import file_hash
from verification import ForwardChainer, Rule


def tree_decision(tree, values):
    index = 0
    while tree["left"][index] >= 0:
        feature = tree["features"][index]
        branch = "left" if values[feature] <= tree["thresholds"][index] else "right"
        index = tree[branch][index]
    return tree["classes"][tree["prediction"][index]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/runs/phase4_e10"))
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if file_hash(args.model / "model.safetensors") != SHA256:
        raise ValueError("Unexpected base checkpoint hash")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    ).eval()
    adapters = Path("checkpoints/qwen-phase4")
    model = PeftModel.from_pretrained(model, adapters / "FT01", adapter_name="FT01").eval()
    model.load_adapter(adapters / "FT02", adapter_name="FT02")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    policy = json.loads(Path("results/runs/phase4_regulation/policy_tree.json").read_text(encoding="utf-8"))

    def predict(prompt, labels, adapter):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda")
        token_ids = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
        if any(len(ids) != 1 for ids in token_ids):
            raise ValueError(f"Noncanonical label tokenization: {labels}")
        with torch.inference_mode():
            if adapter:
                model.set_adapter(adapter)
                logits = model(**text, logits_to_keep=1).logits[0, -1].float()
            else:
                with model.disable_adapter():
                    logits = model(**text, logits_to_keep=1).logits[0, -1].float()
        probabilities = torch.softmax(logits[[ids[0] for ids in token_ids]], dim=-1).tolist()
        index = max(range(len(labels)), key=probabilities.__getitem__)
        return labels[index], probabilities, text["input_ids"].shape[-1]

    case_ids = tuple(range(100, 108))
    bank = BM25Index([EvidenceDocument(f"doc-{index}", f"Neril{index} is dax.",
                                       "separate constructed evidence bank", "phase4-e10-v1")
                     for index in case_ids if index % 4 == 2])
    results = []
    targets = {}
    labels = ("True", "False", "Unknown")
    for index in case_ids:
        entity, premise, question, evidence, facts, availability = inputs(index)
        rule = Rule((premise,), question, "link")
        verifier = ForwardChainer(facts, [rule]).verify(question).status.value.title()
        prompt = f"Evidence: {evidence}\nClaim: {entity} is wug.\nUsing only this evidence, output True, False, or Unknown."
        for first_adapter in (None, "FT01"):
            candidate, probabilities, first_tokens = predict(prompt, labels, first_adapter)
            score = probabilities[labels.index(candidate)]
            review = (f"Evidence: {evidence}\nClaim: {entity} is wug.\nFirst answer: {candidate}\n"
                      "Review the first answer under open-world reasoning. Output three fields: "
                      "Correct or Incorrect; Sufficient or Insufficient evidence for either side; "
                      "then the revised label True, False or Unknown.")
            _, review_probabilities, review_tokens = predict(review, ("Correct", "Incorrect"), "FT02")
            for monitor, signal, tokens in (("confidence", score, first_tokens),
                                           ("FT02", review_probabilities[0], first_tokens + review_tokens)):
                action = tree_decision(policy, [signal, int(availability), int(verifier == candidate),
                                                int(verifier == "True"), int(verifier == "False")])
                answer = candidate
                retrieval_hit = False
                if action == "RETRIEVE":
                    hits = bank.search(entity, top_k=1, budget=1)
                    retrieval_hit = bool(hits)
                    if hits:
                        answer, _, extra = predict(f"Additional evidence: {hits[0].text}\n{prompt}",
                                                   labels, first_adapter)
                        tokens += extra
                elif action == "REVISE":
                    answer, _, extra = predict(f"{prompt}\nReconsider the candidate {candidate}.",
                                               labels, first_adapter)
                    tokens += extra
                elif action == "ABSTAIN":
                    answer = "Abstain"
                results.append({"case": index, "reasoner": first_adapter or "FT00", "monitor": monitor,
                                "candidate": candidate, "terminal": answer, "action": action,
                                "retrieval_hit": retrieval_hit, "input_tokens": tokens,
                                "monitor_score": signal})
        complete = [*facts, premise] if index % 4 == 2 else facts
        targets[index] = ForwardChainer(complete, [rule]).verify(question).status.value.title()
    summary = {}
    for reasoner in ("FT00", "FT01"):
        for monitor in ("confidence", "FT02"):
            selected = [row for row in results if (row["reasoner"], row["monitor"]) == (reasoner, monitor)]
            summary[f"{reasoner}/{monitor}"] = {
                "n": len(selected), "covered": sum(row["terminal"] != "Abstain" for row in selected),
                "correct": sum(row["terminal"] == targets[row["case"]] for row in selected),
                "actions": dict(Counter(row["action"] for row in selected)),
                "input_tokens": sum(row["input_tokens"] for row in selected),
            }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("inference", results), ("evaluation", targets), ("metrics", {
        "run_id": "phase4-e10-constructed-development", "revision": REVISION, "model_sha256": SHA256,
        "test_opened": False, "corpus_sha256": bank.corpus_sha256,
        "warnings": ["Uncalibrated monitor scores transported into a Q4_K_M-trained policy",
                     "Eight patterned held-out cases; FT02 incurs an extra logits forward pass"],
        "results": summary,
    })):
        (args.out / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
