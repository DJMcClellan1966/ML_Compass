"""
Local embedding kernel for NL oracle and RAG when quantum_kernel is not available.
Uses sentence-transformers as default so "describe your problem" works well out of the box.
"""
from typing import Dict, Any, List, Optional, Tuple

_MODEL = None
_DEFAULT_MODEL = "all-MiniLM-L6-v2"


def _get_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    try:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(_DEFAULT_MODEL)
        return _MODEL
    except Exception:
        return None


def is_available() -> bool:
    """True if sentence_transformers can be used for embeddings."""
    return _get_model() is not None


def find_similar(
    query: str,
    candidates: List[str],
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    """
    Return top_k (text, score) pairs by similarity to query.
    score is cosine similarity in [0, 1] (higher = more similar).
    """
    model = _get_model()
    if model is None or not candidates:
        return []
    try:
        q_emb = model.encode([query], normalize_embeddings=True)
        c_emb = model.encode(candidates, normalize_embeddings=True)
        import numpy as np
        scores = np.dot(c_emb, q_emb.T).flatten()
        idx = np.argsort(-scores)[:top_k]
        return [(candidates[i], float(scores[i])) for i in idx]
    except Exception:
        return []


def oracle_suggest_nl_with_alternatives(
    description: str,
    rules_with_descriptions: List[Dict[str, Any]],
    top_main: int = 1,
    top_alternatives: int = 2,
) -> Optional[Dict[str, Any]]:
    """
    NL oracle using local embeddings. Returns best match plus 1-2 alternatives.
    rules_with_descriptions: list of {"description", "pattern", "suggestion", "why"}.
    """
    if not rules_with_descriptions:
        return None
    candidates = [r["description"] for r in rules_with_descriptions]
    similar = find_similar(description, candidates, top_k=top_main + top_alternatives)
    if not similar:
        return None
    main_text, main_score = similar[0]
    idx = next((i for i, c in enumerate(candidates) if c == main_text), 0)
    main_rule = rules_with_descriptions[idx]
    alternatives = []
    for text, score in similar[1 : 1 + top_alternatives]:
        i = next((j for j, c in enumerate(candidates) if c == text), 0)
        r = rules_with_descriptions[i]
        alternatives.append({"pattern": r["pattern"], "suggestion": r["suggestion"], "why": r["why"]})
    confidence = max(0.0, min(1.0, (main_score + 1) / 2))  # map cosine ~[-1,1] to [0,1] roughly
    return {
        "ok": True,
        "pattern": main_rule["pattern"],
        "suggestion": main_rule["suggestion"],
        "why": main_rule["why"],
        "source": "local_embeddings",
        "confidence": round(confidence, 2),
        "alternatives": alternatives,
    }


def explain_concept_rag(
    concept: str,
    corpus_chunks: List[Dict[str, str]],
    top_k: int = 3,
) -> Optional[Dict[str, Any]]:
    """
    RAG explain using local embeddings. corpus_chunks: [{"id", "content", "source?"}, ...].
    Returns retrieved texts and their ids/sources for citation.
    """
    model = _get_model()
    if model is None or not corpus_chunks:
        return None
    query = f"Explain {concept} in machine learning and related theory."
    candidates = [c["content"] for c in corpus_chunks]
    similar = find_similar(query, candidates, top_k=top_k)
    if not similar:
        return None
    content_to_chunk = {c["content"]: c for c in corpus_chunks}
    retrieved = []
    for text, score in similar:
        chunk = content_to_chunk.get(text, {})
        retrieved.append({
            "content": text,
            "id": chunk.get("id", ""),
            "source": chunk.get("source", "theory_corpus"),
        })
    return {
        "ok": True,
        "concept": concept,
        "retrieved": [r["content"] for r in retrieved],
        "retrieved_with_sources": retrieved,
        "source": "local_rag",
    }
