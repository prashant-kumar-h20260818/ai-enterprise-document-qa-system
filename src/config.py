from dataclasses import dataclass


@dataclass(frozen=True)
class RAGConfig:
    """Central configuration for the RAG pipeline."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Use a developer-access production model by default. The RAG layer also
    # falls back across other supported Groq chat models if this one is blocked
    # or unavailable for a particular project/key.
    llm_model: str = "openai/gpt-oss-20b"
    # Vision model is configurable because provider model availability can change.
    vision_model: str = "qwen/qwen3.6-27b"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    score_threshold: float = 0.30
    max_tokens: int = 1024
    temperature: float = 0.10
    max_vision_items_per_file: int = 20
    persist_directory: str = "./vector_store"
    # Advanced pipeline settings; existing Chroma/Groq defaults retained.
    lexical_backend: str = "bm25"
    parallel_retrieval: bool = False
    candidate_k: int = 20
    rrf_constant: float = 60.0
    dense_weight: float = 0.75
    lexical_weight: float = 0.25
    retrieval_timeout: float = 10.0
    rerank_model: str = ""
    rerank_candidates: int = 20
    context_char_budget: int = 10000
    adaptive_routing: bool = True
    agentic_rag: bool = False
    max_retrieval_rounds: int = 3
    max_query_chars: int = 4000
    max_upload_bytes: int = 30 * 1024 * 1024
    cache_size: int = 512
    cache_ttl_seconds: float = 600
    exact_response_cache: bool = False
    semantic_response_cache: bool = False
    semantic_cache_threshold: float = 0.97
    fast_model: str = ""
    advanced_model: str = ""
