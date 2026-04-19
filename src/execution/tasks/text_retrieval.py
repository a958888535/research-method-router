from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from execution.tasks.shared import load_text_data, write_json, write_markdown


def _sentence_transformers_available() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def _query_terms(prompt: str) -> list[str]:
    terms = re.findall(r"[a-zA-Z]{4,}", prompt.casefold())
    stop_terms = {"with", "from", "using", "about", "into", "that", "this", "your"}
    return [term for term in terms if term not in stop_terms][:8]


def _embedding_rerank(query: str, frame: pd.DataFrame, *, top_k: int = 10) -> tuple[pd.DataFrame, str]:
    if not _sentence_transformers_available():
        return frame.nlargest(top_k, "tfidf_score").copy(), "tfidf_sparse_retrieval"

    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return frame.nlargest(top_k, "tfidf_score").copy(), "tfidf_sparse_retrieval"

    base = frame.nlargest(min(len(frame), 20), "tfidf_score").copy()
    if base.empty:
        return base, "tfidf_sparse_retrieval"

    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = model.encode([query], normalize_embeddings=True)[0]
    chunk_embeddings = model.encode(base["chunk_text"].tolist(), normalize_embeddings=True)
    base["embedding_score"] = np.dot(chunk_embeddings, query_embedding)
    base["score"] = base["embedding_score"]
    return base.nlargest(top_k, "score").copy(), "embedding_rerank"


def run_text_retrieval_package(package_dir: Path, config: dict[str, object]) -> dict[str, object]:
    prompt = str(config["run"]["prompt"])
    text_frame = load_text_data(package_dir)
    chunks_path = config.get("data", {}).get("text_chunks_path") or str(package_dir / "prepared" / "text_chunks.csv")
    chunks = pd.read_csv(chunks_path)
    if chunks.empty:
        raise RuntimeError("text_retrieval pipeline requires non-empty text_chunks.csv.")

    vectorizer = TfidfVectorizer(max_features=1500, ngram_range=(1, 2))
    chunk_matrix = vectorizer.fit_transform(chunks["chunk_text"])
    query_vector = vectorizer.transform([prompt])
    tfidf_scores = (chunk_matrix @ query_vector.T).toarray().reshape(-1)
    ranked = chunks.copy()
    ranked["tfidf_score"] = tfidf_scores
    ranked["score"] = ranked["tfidf_score"]

    reranked, backend = _embedding_rerank(prompt, ranked)
    retrieval = reranked.loc[:, ["chunk_id", "document_id", "chunk_order", "word_count", "score", "chunk_text"]].copy()
    retrieval = retrieval.reset_index(drop=True)
    retrieval["rank"] = retrieval.index + 1

    top_documents = retrieval["document_id"].dropna().unique().tolist()

    query_terms = _query_terms(prompt)
    extraction_rows = []
    for row in retrieval.itertuples(index=False):
        chunk_text = str(row.chunk_text)
        extraction_rows.append(
            {
                "document_id": row.document_id,
                "chunk_id": row.chunk_id,
                "rank": row.rank,
                "evidence_hint": ", ".join(term for term in query_terms if term in chunk_text.casefold()) or "manual_review",
                "extracted_span": chunk_text[:180],
            }
        )
    extraction = pd.DataFrame(extraction_rows)

    metrics = {
        "task_type": "text_retrieval",
        "backend": backend,
        "query_text": prompt,
        "query_term_count": len(query_terms),
        "retrieved_chunk_count": int(len(retrieval)),
        "unique_document_count": int(len(top_documents)),
        "average_score": round(float(retrieval["score"].mean()), 6) if not retrieval.empty else 0.0,
        "sentence_transformers_available": _sentence_transformers_available(),
    }

    artifacts_dir = package_dir / "artifacts"
    reports_dir = package_dir / "reports"
    retrieval.to_csv(artifacts_dir / "retrieval_results.csv", index=False, encoding="utf-8-sig")
    extraction.to_csv(artifacts_dir / "extraction_scaffold.csv", index=False, encoding="utf-8-sig")
    write_json(artifacts_dir / "retrieval_metrics.json", metrics)
    query_term_lines = [f"- {term}" for term in query_terms] or ["- manual_review"]
    write_markdown(
        reports_dir / "text_retrieval_report.md",
        [
            "# Text Retrieval Report",
            "",
            f"- Backend: {backend}",
            f"- Retrieved chunks: {metrics['retrieved_chunk_count']}",
            f"- Unique documents: {metrics['unique_document_count']}",
            f"- Sentence-transformers available: {metrics['sentence_transformers_available']}",
            "",
            "## Query terms",
            *query_term_lines,
        ],
    )
    return {
        "status": "completed",
        "artifact_files": [
            "artifacts/retrieval_results.csv",
            "artifacts/extraction_scaffold.csv",
            "artifacts/retrieval_metrics.json",
        ],
        "report_files": ["reports/text_retrieval_report.md", "reports/route_summary.md"],
    }
