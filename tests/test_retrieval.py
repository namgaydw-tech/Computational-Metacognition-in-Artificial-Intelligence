from retrieval import BM25Index, EvidenceDocument


def test_bm25_retrieval_budget_provenance_and_deduplication():
    documents = [
        EvidenceDocument("a", "The robin is blue.", "corpus.jsonl:1", "v1"),
        EvidenceDocument("duplicate", "The robin is blue.", "corpus.jsonl:2", "v1"),
        EvidenceDocument("b", "Blue things are quiet.", "corpus.jsonl:3", "v1"),
    ]
    index = BM25Index(documents)
    results = index.search("robin blue", top_k=4, budget=1)
    assert len(index.documents) == 2
    assert len(results) == 1
    assert results[0].document_id == "a"
    assert len(results[0].sha256) == 64
    assert len(index.corpus_sha256) == 64
