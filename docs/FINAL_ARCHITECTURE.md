# Upgraded architecture

```mermaid
flowchart TD
 A[Authorized session upload] --> B[File fingerprint and manifest]
 B --> C[Existing multimodal loaders and stable chunking]
 C --> D[Session embedding cache and MiniLM]
 D --> E[Versioned Chroma or optional FAISS collection]
 E --> F[Session-scoped retrieval]
 Q[Question] --> R[Validation and deterministic router]
 R --> F
 F --> G[Dense and BM25 or TF-IDF]
 G --> H[Weighted RRF and optional cross encoder]
 H --> I[Deduplication and context budget]
 I --> J[Groq model routing and streaming]
 J --> K[Citation label validation]
 K --> L[Streamlit history and source panel]
 R -.-> T[Stage tracing]
 G -.-> T
 J -.-> T
 T --> P[Session analytics]
```

Complex routes can optionally decompose a comparison into bounded retrieval
subqueries without extra planning-LLM calls. Adaptive retrieval changes evidence
depth; fast/advanced model names are configurable, and omitted by default.
The original Groq and Chroma stack is retained, not silently migrated to Gemini.
Optional FAISS exact/HNSW snapshots use normalized dot product, reconstruct safely
from numeric arrays and JSON, and rebuild for modifications/deletions.
