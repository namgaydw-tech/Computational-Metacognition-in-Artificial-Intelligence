"""Small deterministic BM25 index with immutable evidence provenance."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

TOKEN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(match.group(0).lower() for match in TOKEN.finditer(text))


@dataclass(frozen=True)
class EvidenceDocument:
    document_id: str
    text: str
    source: str
    corpus_version: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SearchResult:
    document_id: str
    text: str
    score: float
    rank: int
    source: str
    corpus_version: str
    sha256: str


class BM25Index:
    def __init__(self, documents: Iterable[EvidenceDocument], k1: float = 1.5, b: float = 0.75):
        unique: dict[str, EvidenceDocument] = {}
        hashes: set[str] = set()
        for document in documents:
            if document.document_id in unique:
                raise ValueError(f"duplicate document id: {document.document_id}")
            if document.sha256 in hashes:
                continue
            unique[document.document_id] = document
            hashes.add(document.sha256)
        if not unique:
            raise ValueError("at least one unique document is required")
        self.documents = unique
        self.k1, self.b = k1, b
        self.terms = {key: Counter(tokenize(doc.text)) for key, doc in unique.items()}
        self.lengths = {key: sum(counts.values()) for key, counts in self.terms.items()}
        self.average_length = sum(self.lengths.values()) / len(self.lengths)
        self.document_frequency: dict[str, int] = defaultdict(int)
        for counts in self.terms.values():
            for term in counts:
                self.document_frequency[term] += 1
        manifest = "\n".join(
            f"{doc.document_id}\t{doc.sha256}\t{doc.source}\t{doc.corpus_version}"
            for doc in sorted(unique.values(), key=lambda item: item.document_id)
        )
        self.corpus_sha256 = hashlib.sha256(manifest.encode()).hexdigest()

    def search(self, query: str, top_k: int = 3, budget: int | None = None) -> list[SearchResult]:
        if top_k < 1 or (budget is not None and budget < 0):
            raise ValueError("top_k must be positive and budget non-negative")
        limit = min(top_k, budget) if budget is not None else top_k
        n_docs = len(self.documents)
        scores: list[tuple[float, str]] = []
        for document_id, frequencies in self.terms.items():
            score = 0.0
            length = self.lengths[document_id]
            for term in tokenize(query):
                frequency = frequencies[term]
                if not frequency:
                    continue
                df = self.document_frequency[term]
                inverse_frequency = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / self.average_length)
                score += inverse_frequency * frequency * (self.k1 + 1) / denominator
            if score > 0:
                scores.append((score, document_id))
        scores.sort(key=lambda item: (-item[0], item[1]))
        results = []
        for rank, (score, document_id) in enumerate(scores[:limit], 1):
            document = self.documents[document_id]
            results.append(SearchResult(document_id, document.text, score, rank, document.source,
                                        document.corpus_version, document.sha256))
        return results
