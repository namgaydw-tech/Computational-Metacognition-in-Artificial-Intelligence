"""Lazy-loading frozen Qwen classification baseline.

Heavy dependencies and weights are loaded only when ``load`` is called.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    answer: str
    probabilities: dict[str, float]
    generated_text: str
    model_id: str


class FrozenQwenReasoner:
    labels = ("True", "False", "Unknown")

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str = "auto"):
        self.model_id = model_id
        self.device = device
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=dtype, device_map=self.device
        ).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def answer(self, prompt: str) -> Candidate:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call load() before inference")
        import torch

        instruction = (
            "Answer the reasoning problem with exactly one label: True, False, or Unknown.\n" + prompt
        )
        messages = [{"role": "user", "content": instruction}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1]
        token_ids = []
        for label in self.labels:
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Label {label!r} is not a single token for this tokenizer")
            token_ids.append(ids[0])
        probs = torch.softmax(logits[token_ids].float(), dim=-1).cpu().tolist()
        best = max(range(len(probs)), key=probs.__getitem__)
        return Candidate(self.labels[best], dict(zip(self.labels, probs)), self.labels[best], self.model_id)

