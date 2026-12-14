"""Lazy-loading frozen Qwen classification baseline.

Heavy dependencies and weights are loaded only when ``load`` is called.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    answer: str
    raw_label_probabilities: dict[str, float]
    normalized_label_probabilities: dict[str, float]
    label_log_probabilities: dict[str, float]
    generated_text: str
    model_id: str
    model_revision: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    peak_memory_bytes: int


class FrozenQwenReasoner:
    labels = ("True", "False", "Unknown")

    def __init__(
        self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str = "auto",
        revision: str = "main",
    ):
        self.model_id = model_id
        self.device = device
        self.revision = revision
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        kwargs = {"revision": self.revision, "torch_dtype": dtype}
        if self.device == "auto" and torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs).eval()
        if self.device not in {"auto", "cuda"}:
            self.model.to(self.device)
        elif self.device == "cuda":
            self.model.to("cuda")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def _formatted_prompt(self, prompt: str) -> str:
        instruction = (
            "Answer the reasoning problem with exactly one label: True, False, or Unknown.\n" + prompt
        )
        messages = [{"role": "user", "content": instruction}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def answer(self, prompt: str) -> Candidate:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call load() before inference")
        import torch

        text = self._formatted_prompt(prompt)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        label_log_probabilities = {}
        with torch.inference_mode():
            for label in self.labels:
                label_ids = self.tokenizer(label, add_special_tokens=False, return_tensors="pt")[
                    "input_ids"
                ].to(self.model.device)
                combined = torch.cat((inputs["input_ids"], label_ids), dim=1)
                attention = torch.ones_like(combined)
                logits = self.model(input_ids=combined, attention_mask=attention).logits
                start = inputs["input_ids"].shape[1] - 1
                positions = logits[0, start:start + label_ids.shape[1]].float()
                token_log_probs = torch.log_softmax(positions, dim=-1)
                selected = token_log_probs.gather(1, label_ids[0].unsqueeze(1)).sum().item()
                label_log_probabilities[label] = selected
        latency = time.perf_counter() - started
        log_values = torch.tensor([label_log_probabilities[label] for label in self.labels])
        normalized = torch.softmax(log_values, dim=0).tolist()
        raw = [math.exp(value) for value in log_values.tolist()]
        best = max(range(len(normalized)), key=normalized.__getitem__)
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        return Candidate(
            answer=self.labels[best],
            raw_label_probabilities=dict(zip(self.labels, raw)),
            normalized_label_probabilities=dict(zip(self.labels, normalized)),
            label_log_probabilities=label_log_probabilities,
            generated_text=self.labels[best], model_id=self.model_id,
            model_revision=self.revision, input_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=len(self.tokenizer.encode(self.labels[best], add_special_tokens=False)),
            latency_seconds=latency, peak_memory_bytes=int(peak),
        )

    def sample_answers(self, prompt: str, n: int = 5, temperature: float = 0.7) -> list[str]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call load() before inference")
        import torch

        inputs = self.tokenizer(self._formatted_prompt(prompt), return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs, do_sample=True, temperature=temperature, max_new_tokens=4,
                num_return_sequences=n, pad_token_id=self.tokenizer.eos_token_id,
            )
        answers = []
        offset = inputs["input_ids"].shape[1]
        for output in outputs:
            text = self.tokenizer.decode(output[offset:], skip_special_tokens=True).strip().lower()
            match = next((label for label in self.labels if text.startswith(label.lower())), "Unparsed")
            answers.append(match)
        return answers

