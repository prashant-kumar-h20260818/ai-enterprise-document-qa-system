from src.evaluation import retrieval_metrics


def test_retrieval_hit_and_mrr():
    sources = [
        {"source": "wrong.pdf", "page": 1},
        {"source": "resume.pdf", "page": 2},
    ]
    metrics = retrieval_metrics(sources, "resume.pdf", 2)
    assert metrics["hit_at_k"] == 1.0
    assert metrics["reciprocal_rank"] == 0.5


def test_retrieval_miss():
    metrics = retrieval_metrics([{"source": "wrong.pdf", "page": 1}], "resume.pdf", 2)
    assert metrics["hit_at_k"] == 0.0
    assert metrics["reciprocal_rank"] == 0.0

def test_ranked_metrics_and_source_no_false_suffix():
    from src.evaluation import ranked_source_metrics, source_matches
    result=ranked_source_metrics(["wrong","a","a","b"],["a","b"],k=3)
    assert result["recall"]==1
    assert result["mrr"]==.5
    assert result["precision"]==2/3
    assert not source_matches("notresume.pdf","resume.pdf")
