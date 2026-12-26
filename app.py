from __future__ import annotations

import os
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from dataclasses import replace
from src.cache import TTLCache, CachedEmbeddings
from src.ingestion import index_uploads
from src.security import Scope
from src.observability import percentile
from src.config import RAGConfig
from src.embeddings import EmbeddingManager
from src.evaluation import evaluate_dataset
from src.loaders import SUPPORTED_EXTENSIONS, load_uploaded_files
from src.rag import RAGPipeline, create_llm
from src.rendering import split_display_math
from src.retriever import RAGRetriever
from src.vector_store import VectorStore

load_dotenv()
CONFIG = RAGConfig()

st.set_page_config(page_title="Enterprise Document Q&A", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_manager(model_name: str) -> EmbeddingManager:
    return EmbeddingManager(model_name)


def secret_value(name: str, default: str = "") -> str:
    value = os.getenv(name, "")
    if value:
        return value
    try:
        value = str(st.secrets.get(name, ""))
        return value or default
    except Exception:
        return default


def init_state() -> None:
    defaults = {
        "session_id": uuid.uuid4().hex[:16],
        "messages": [],
        "retriever": None,
        "index_info": {},
        "manifest": {},
        "embedding_cache": TTLCache(2048,3600),
        "response_cache": TTLCache(256,600),
        "traces": [],
        "feedback": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def collection_name() -> str:
    return f"rag_{st.session_state.session_id}"


def get_pipeline(api_key: str, llm_model: str) -> RAGPipeline | None:
    if st.session_state.retriever is None:
        return None
    if not api_key:
        return RAGPipeline(st.session_state.retriever, None)
    cfg=st.session_state.retriever.config
    llm = create_llm(api_key, llm_model, cfg.temperature, cfg.max_tokens)
    def remember(trace):
        st.session_state.traces.append(trace)
        st.session_state.traces=st.session_state.traces[-1000:]
    return RAGPipeline(st.session_state.retriever,llm,cfg,st.session_state.response_cache,remember)


def render_answer_content(content: str) -> None:
    """Render assistant prose as Markdown and display equations with st.latex()."""
    blocks = split_display_math(content)
    if not blocks:
        st.markdown(content)
        return
    for kind, block in blocks:
        if kind == "latex":
            st.latex(block)
        else:
            st.markdown(block)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for src in sources:
            semantic = float(src.get("score", 0.0))
            lexical = float(src.get("lexical_score", 0.0))
            mode = str(src.get("retrieval_mode", "semantic"))
            st.markdown(
                f"**[{src['label']}] {src['source']}** — {src['locator']} — "
                f"{src.get('content_type', 'text')}"
            )
            st.caption(
                f"Retrieval: {mode} · semantic similarity {semantic:.3f} · "
                f"lexical similarity {lexical:.3f}"
            )
            st.caption(src["preview"])


init_state()
# Delay heavy model initialization until indexing: app can open without a model download.
embedding_manager = None

st.title("📚 AI-Powered Enterprise Document Question Answering System")
st.caption(
    "Ask grounded questions across PDFs, Word files, presentations, spreadsheets, tables, "
    "images, charts, diagrams, scanned pages and other common enterprise documents."
)

with st.sidebar:
    st.header("RAG configuration")
    st.write(f"**Embedding:** `{CONFIG.embedding_model}`")
    st.caption("Embedding model initializes when documents are indexed.")
    st.caption("Dense HNSW + lexical search with reciprocal-rank fusion.")
    backend=st.selectbox("Vector backend",["chroma","exact","hnsw"],help="FAISS exact/HNSW require requirements-optional.txt.")
    lexical=st.selectbox("Lexical retrieval",["bm25","tfidf"])
    parallel=st.checkbox("Parallel retrieval",value=CONFIG.parallel_retrieval)
    reranker=st.text_input("Optional cross-encoder model",value="")
    agentic=st.checkbox("Controlled multi-step retrieval",value=False)
    fast_model=st.text_input("Optional fast answer model",value="")
    advanced_model=st.text_input("Optional complex-query answer model",value="")
    response_cache=st.checkbox("Reuse eligible exact answers (experimental)",value=False,
                               help="Only within this session and index. Citation-label validation is not full faithfulness validation.")
    stream=st.checkbox("Stream response",value=True)
    st.caption("Changes to retrieval settings take effect on the next indexing run.")

    llm_model = st.text_input("Groq answer model", CONFIG.llm_model)
    vision_model = st.text_input("Groq vision model", secret_value("GROQ_VISION_MODEL", CONFIG.vision_model))
    chunk_size = st.number_input("Chunk size (characters)", 300, 3000, CONFIG.chunk_size, 100)
    chunk_overlap = st.number_input("Chunk overlap", 0, int(chunk_size) - 1, min(CONFIG.chunk_overlap, int(chunk_size) - 1), 50)
    top_k = st.slider("Top-K retrieval", 1, 12, CONFIG.top_k)
    threshold = st.slider("Minimum cosine similarity", -1.0, 1.0, CONFIG.score_threshold, 0.05)

    api_key = secret_value("GROQ_API_KEY")
    if api_key:
        st.success("Groq API key loaded from environment/secrets.")
    else:
        api_key = st.text_input("Groq API key (session only)", type="password")
        st.warning("For deployment, store GROQ_API_KEY in Streamlit secrets, not in code.")

    enable_vision = st.checkbox(
        "Multimodal extraction",
        value=False,
        help="Opt in only for documents authorized for external Groq processing. Sends visual evidence to the configured provider.",
    )
    max_vision_items = st.number_input(
        "Vision analyses per file (0 = unlimited)", 0, 500, CONFIG.max_vision_items_per_file, 5
    )

    st.divider()
    if st.button("Clear session index", use_container_width=True):
        try:
            if st.session_state.retriever is not None:
                st.session_state.retriever.vector_store.reset()
        except Exception:
            st.error("Index deletion failed; local data may remain.")
            st.stop()
        st.session_state.messages = []
        st.session_state.retriever = None
        st.session_state.index_info = {}
        st.session_state.manifest={}
        st.session_state.embedding_cache.clear()
        st.session_state.response_cache.clear()
        st.session_state.traces=[]
        st.session_state.feedback={}
        st.success("Index cleared.")

chat_tab, eval_tab, architecture_tab, analytics_tab = st.tabs(["💬 Chat", "📏 Evaluation", "🧠 Architecture","Performance"])

with chat_tab:
    uploader_types = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)
    files = st.file_uploader(
        "Upload enterprise documents",
        type=uploader_types,
        accept_multiple_files=True,
        help="Supports PDF, DOCX, PPTX, XLSX/XLSM, CSV/TSV, TXT/Markdown, HTML, JSON/XML/YAML, EML and common image formats.",
    )

    if st.button("Process & index documents", type="primary", disabled=not files):
        try:
            with st.status("Building multimodal RAG index...", expanded=True) as status:
                cfg=replace(CONFIG,lexical_backend=lexical,parallel_retrieval=parallel,
                            rerank_model=reranker,agentic_rag=agentic,fast_model=fast_model,
                            advanced_model=advanced_model,exact_response_cache=response_cache)
                embedding_manager=CachedEmbeddings(get_embedding_manager(cfg.embedding_model),st.session_state.embedding_cache)
                st.write("Extracting changed files, reusing unchanged chunks and publishing a new index")
                old=st.session_state.retriever
                store,manifest,info=index_uploads(files,embedding_manager,tenant=st.session_state.session_id,
                    directory=cfg.persist_directory,old=st.session_state.manifest,
                    chunk_size=int(chunk_size),chunk_overlap=int(chunk_overlap),api_key=api_key,
                    vision_model=vision_model,enable_vision=enable_vision,max_vision_items=int(max_vision_items),
                    max_upload_bytes=cfg.max_upload_bytes,backend=backend)
                try:
                    retriever=RAGRetriever(store,embedding_manager,cfg,Scope(st.session_state.session_id),
                                          info["index_version"])
                except Exception:
                    store.reset()
                    raise
                st.session_state.retriever=retriever
                st.session_state.manifest=manifest
                st.session_state.index_info=info
                st.session_state.response_cache.clear()
                if old is not None:
                    try:old.vector_store.reset()
                    except Exception:st.warning("Previous index cleanup failed; the new index is active.")
                st.session_state.messages = []
                status.update(label="Index ready", state="complete")
        except Exception as exc:
            st.error(f"Indexing failed: {exc}")

    if st.session_state.index_info:
        info = st.session_state.index_info
        c1, c2, c3 = st.columns(3)
        c1.metric("Files", info["files"])
        c2.metric("Extracted units", info["units"])
        c3.metric("Chunks", info["chunks"])
        st.caption(f"Reused files: {info.get('reused_files',0)} · removed: {info.get('removed_files',0)}")
        with st.expander("Indexed sources"):
            st.write("**Content types:**", info["content_types"])
            for source in info["sources"]:
                st.write("•", source)

    # Always render completed history first. After each new answer we st.rerun(),
    # so the chat input below remains the final element in the conversation.
    for message_index,message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_answer_content(message["content"])
            else:
                st.markdown(message["content"])
            if message["role"] == "assistant":
                if message.get("max_retrieval_similarity") is not None and message.get("sources"):
                    caption = (
                        f"Max retrieval similarity: {float(message['max_retrieval_similarity']):.3f} "
                        "(retrieval signal, not answer confidence)"
                    )
                    if message.get("model_used"):
                        caption += f" · model: `{message['model_used']}`"
                    st.caption(caption)
                render_sources(message.get("sources", []))
                if message.get("request_id"):
                    request_id=message["request_id"]
                    a,b=st.columns(2)
                    if a.button("Helpful",key=f"help_{request_id}_{message_index}"):
                        st.session_state.feedback[request_id]="helpful"
                    if b.button("Not helpful",key=f"unhelp_{request_id}_{message_index}"):
                        st.session_state.feedback[request_id]="not_helpful"

    question = st.chat_input(
        "Ask a question about the indexed documents",
        disabled=not st.session_state.index_info,
    )

    if question:
        st.session_state.messages.append({"role": "user", "content": question})

        if not api_key:
            output = {
                "answer": "Add GROQ_API_KEY to generate an answer. Retrieval evaluation can still be run without generation.",
                "sources": [],
                "max_retrieval_similarity": 0.0,
                "model_used": None,
            }
        else:
            try:
                pipeline = get_pipeline(api_key, llm_model)
                if stream:
                    with st.chat_message("assistant"):
                        st.caption("Retrieving authorized evidence, then generating a provisional streamed response.")
                        placeholder=st.empty()
                        parts=[]
                        def token(text):
                            parts.append(text)
                            placeholder.markdown("".join(parts))
                        output = pipeline.answer(question,top_k=top_k,score_threshold=threshold,stream_callback=token)
                        placeholder.markdown(output["answer"])
                else:
                    with st.spinner("Retrieving evidence and generating a grounded answer..."):
                        output=pipeline.answer(question,top_k=top_k,score_threshold=threshold)
            except Exception as exc:
                output = {
                    "answer": f"Request failed or stream interrupted ({type(exc).__name__}). Please retry.",
                    "sources": [],
                    "max_retrieval_similarity": 0.0,
                    "model_used": None,
                }

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": output["answer"],
                "sources": output.get("sources", []),
                "max_retrieval_similarity": output.get("max_retrieval_similarity"),
                "model_used": output.get("model_used"),
                "request_id": output.get("trace",{}).get("request_id"),
            }
        )
        # Critical UX fix: rerender the full conversation before drawing the next
        # chat input, keeping the input below every completed Q&A turn.
        st.rerun()

with eval_tab:
    st.subheader("Measure RAG accuracy correctly")
    st.markdown(
        """
Do not use one vague accuracy number. Evaluate the pipeline in layers:

1. **Extraction quality** — was text/table/chart/diagram/scanned evidence captured correctly?
2. **Hit@K / Recall@K** — did the gold source/location occur among retrieved chunks?
3. **MRR** — how highly was the first correct source ranked?
4. **Answer correctness** — did the generated answer match the gold answer?
5. **Faithfulness** — are generated claims supported by retrieved evidence?
6. **No-answer accuracy** — does the system refuse when the documents do not contain the answer?
7. **Operational metrics** — latency, cost/query, failures and user task-success rate.

Use separate benchmark slices for text, tables, charts, diagrams, scans and unanswerable questions.
"""
    )

    template = Path("data/evaluation_template.csv")
    if template.exists():
        st.download_button("Download evaluation template", template.read_bytes(), "evaluation_template.csv", "text/csv")

    eval_file = st.file_uploader("Upload labeled evaluation CSV", type=["csv"], key="evaluation_file")
    run_generation = st.checkbox("Run end-to-end answer generation", value=True)
    use_judge = st.checkbox("Run optional LLM judge for correctness/faithfulness", value=False, disabled=not run_generation)

    if st.button("Run evaluation", disabled=eval_file is None or not st.session_state.index_info):
        if run_generation and not api_key:
            st.error("GROQ_API_KEY is required for answer-generation evaluation.")
        else:
            try:
                frame = pd.read_csv(eval_file)
                pipeline = get_pipeline(api_key if run_generation else "", llm_model)
                with st.spinner("Running benchmark..."):
                    results, summary = evaluate_dataset(
                        frame,
                        pipeline,
                        st.session_state.retriever.embedding_manager,
                        top_k=top_k,
                        score_threshold=threshold,
                        run_generation=run_generation,
                        use_llm_judge=use_judge,
                    )
                cols = st.columns(len(summary))
                for col, (name, value) in zip(cols, summary.items()):
                    col.metric(name.replace("_", " ").title(), f"{value:.3f}")
                st.dataframe(results, use_container_width=True)
                st.download_button(
                    "Download results",
                    results.to_csv(index=False).encode(),
                    "rag_evaluation_results.csv",
                    "text/csv",
                )
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")

with architecture_tab:
    st.subheader("End-to-end architecture")
    st.code(
        """Enterprise documents (PDF/DOCX/PPTX/XLSX/CSV/images/...)
        ↓
Format-aware parsing + optional Groq Vision
        ↓
Text + tables + chart/diagram/image/scanned-page evidence
        ↓
LangChain Documents + source/location metadata
        ↓
RecursiveCharacterTextSplitter (default 1000 / 200)
        ↓
all-MiniLM-L6-v2 → 384-d normalized embeddings
        ↓
Persistent ChromaDB → HNSW cosine dense index
        +
BM25 or TF-IDF lexical index for exact words/acronyms/identifiers
        ↓
Question → adaptive router → parallel retrieval → RRF → selective context
        ↓
Source-labeled retrieved context [S1], [S2], ...
        ↓
Groq answer model with automatic model-access fallback (temperature 0.1)
        ↓
Grounded Markdown/LaTeX answer + source citations
        ↓
Streamlit UI + layered RAG evaluation workflow""",
        language="text",
    )
    st.info(
        "For production: add SSO/tenant authorization, encrypted object storage, malware scanning, "
        "background ingestion, identity integration, malware scanning and organizational data-retention policies."
    )

with analytics_tab:
    st.subheader("Session performance")
    st.caption("Measured requests in this session, not synthetic portfolio claims.")
    traces=st.session_state.traces
    if not traces:st.info("Run a question with the configured provider to collect traces.")
    else:
        frame=pd.DataFrame([{k:v for k,v in t.items() if k!="stages"} for t in traces])
        categories=["All"]+sorted(frame["category"].dropna().unique().tolist()) if "category" in frame else ["All"]
        category=st.selectbox("Query category",categories)
        selected=[t for t in traces if category=="All" or t.get("category")==category]
        latency=[t["latency_ms"] for t in selected]
        a,b,c,d=st.columns(4)
        a.metric("Requests",len(selected))
        b.metric("P50 latency",f"{percentile(latency,.5):.1f} ms")
        c.metric("P95 latency",f"{percentile(latency,.95):.1f} ms" if len(latency)>=20 else "Insufficient N")
        ttft=[t.get("ttft_ms") for t in selected if t.get("ttft_ms") is not None]
        d.metric("P50 TTFT",f"{percentile(ttft,.5):.1f} ms" if ttft else "Not measured")
        clean=pd.DataFrame([{k:v for k,v in t.items() if k!="stages"} for t in selected])
        st.line_chart(clean["latency_ms"])
        st.dataframe(clean,use_container_width=True)
        choice=st.selectbox("Request trace",[t["request_id"] for t in selected])
        trace=next(t for t in selected if t["request_id"]==choice)
        st.dataframe(pd.DataFrame(trace["stages"]),use_container_width=True)
        st.download_button("Export trace CSV",clean.to_csv(index=False),"session_traces.csv","text/csv")
        st.write("Feedback:",st.session_state.feedback)
