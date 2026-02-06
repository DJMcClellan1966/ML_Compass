"""
Default theory corpus for RAG explainers. Content inspired by ML-Mastery and standard ML theory.
Chunks include "source" for citation. Optional: load from path or merge multiple corpora.
Schema: {"id": str, "content": str, "source": str}. Source examples: "theory_corpus", "Bishop Ch. 3", "ML-Mastery".
"""
from pathlib import Path
from typing import Dict, Any, List, Optional

# Curated chunks with id, content, source (for RAG citations)
DEFAULT_THEORY_CHUNKS: List[Dict[str, str]] = [
    {"id": "entropy_shannon", "content": "Shannon entropy H = -sum p log p measures uncertainty in bits. Higher H means more randomness. In ML, information gain in decision trees uses entropy reduction.", "source": "Shannon 1948"},
    {"id": "entropy_boltzmann", "content": "Boltzmann linked entropy to disorder. In statistical mechanics, entropy counts microstates; same logarithmic form as Shannon. Connects thermodynamics to information.", "source": "Boltzmann"},
    {"id": "entropy_ml", "content": "In ML: decision tree splitting (information gain), softmax loss, regularization to encourage smooth distributions. Cross-entropy loss is standard for classification.", "source": "Bishop Ch. 1.6"},
    {"id": "bias_variance_theory", "content": "Bias is error from model being too simple; variance from being too sensitive to the training set. Tradeoff between underfitting and overfitting. Bishop Ch. 3.", "source": "Bishop Ch. 3"},
    {"id": "bias_variance_practice", "content": "Use validation set and cross-validation; regularize (L1/L2) or use ensemble to reduce variance. More data often reduces variance.", "source": "ESL Ch. 7"},
    {"id": "capacity_channel", "content": "Shannon channel capacity C = B log2(1 + S/N) bounds reliable transmission over a noisy channel. Redundancy (e.g. ensemble) helps approach capacity.", "source": "Shannon 1948"},
    {"id": "capacity_ml", "content": "Model capacity: how complex a function the model can represent. Too high -> overfitting; too low -> underfitting. For teacher-student: capacity bounds how much knowledge you can compress.", "source": "Goodfellow Ch. 5"},
    {"id": "overfitting", "content": "Overfitting: model fits training data too closely, poor generalization. Remedies: regularization, early stopping, more data, reduce capacity, dropout (deep learning).", "source": "Bishop Ch. 3"},
    {"id": "regularization", "content": "L1 (Lasso) and L2 (Ridge) regularization penalize large weights. L1 encourages sparsity; L2 stabilizes solutions. Both reduce overfitting by limiting model complexity.", "source": "Bishop Ch. 1.3"},
    {"id": "ensemble_majority", "content": "Ensemble of 3-5 models with majority vote reduces variance. Theory-as-channel: redundancy over a noisy channel improves reliable decisions. Don't use too many weak learners on small n.", "source": "theory_corpus"},
    {"id": "validation_split", "content": "Always use a held-out validation set or cross-validation for model selection. Never tune or select on the test set. Fit scalers and imputers on training fold only to avoid data leakage.", "source": "Bishop Ch. 1.3"},
    {"id": "problem_definition", "content": "Six top-level tasks for ML: problem definition, analyze data, prepare data, evaluate algorithms, improve results, present results. Start with problem definition and baseline.", "source": "ML-Mastery"},
    {"id": "spot_check", "content": "Spot-check classification algorithms: try a few diverse models (e.g. logistic regression, tree, SVM) with default hyperparameters to see what works before tuning.", "source": "ML-Mastery"},
    {"id": "imbalanced", "content": "For imbalanced classes use class_weight, oversampling (SMOTE), or adjust decision threshold. Report precision-recall and F1; accuracy is misleading when one class is rare.", "source": "theory_corpus"},
    {"id": "cross_validation", "content": "Cross-validation partitions data into folds and rotates train/validation to estimate generalization. Use 5- or 10-fold; stratified for classification. Never tune on the test set.", "source": "ESL Ch. 7"},
    {"id": "precision_recall", "content": "Precision: of predicted positives, how many are correct. Recall: of actual positives, how many were found. Use PR curve and F1 when classes are imbalanced.", "source": "Bishop Ch. 1.5"},
    {"id": "gradient_descent", "content": "Gradient descent minimizes loss by updating parameters in the direction of steepest decrease. Use SGD or Adam; tune learning rate; early stopping on validation.", "source": "Bishop Ch. 5"},
    {"id": "loss_regression", "content": "For regression use MSE or MAE. MSE is differentiable and penalizes large errors more; MAE is robust to outliers.", "source": "Bishop Ch. 1"},
    {"id": "loss_classification", "content": "Cross-entropy loss is standard for classification. For imbalanced data use weighted cross-entropy or focal loss.", "source": "Bishop Ch. 1"},
    {"id": "feature_importance", "content": "Feature importance: tree-based models give impurity decrease; linear models give coefficient magnitude. Use for interpretability and feature selection.", "source": "ESL Ch. 10"},
    {"id": "time_series_cv", "content": "Time series: use expanding or rolling window for validation; never shuffle. Train on past, test on future to avoid leakage.", "source": "theory_corpus"},
    {"id": "recommender_collab", "content": "Collaborative filtering uses user-item interactions; matrix factorization (SVD) or neural. Cold start needs content features or fallback to popularity.", "source": "theory_corpus"},
    {"id": "anomaly_unsupervised", "content": "Unsupervised anomaly detection: model normality (e.g. Isolation Forest, One-Class SVM) or density; flag points that are easy to separate or lie in low-density regions.", "source": "theory_corpus"},
]

# Optional path to load extra chunks (e.g. ML-Mastery lesson files)
DEFAULT_EXTRA_PATH: Optional[Path] = None  # e.g. Path(r"C:\...\Machine-Learning\ML-Mastery-Python")

# Corpus schema for custom/community corpora: JSONL with id, content, source (optional: domain)
# Example: {"id": "custom_1", "content": "...", "source": "my_notes", "domain": "ml"}


def get_default_corpus() -> List[Dict[str, str]]:
    """Return the default theory corpus (list of {id, content, source})."""
    return list(DEFAULT_THEORY_CHUNKS)


def load_corpus_from_path(path: str | Path, max_chunk_chars: int = 800, source_label: Optional[str] = None) -> List[Dict[str, str]]:
    """
    Load text from .py, .txt, .md under path; split into chunks.
    Each chunk: {"id": "file:line", "content": "...", "source": source_label or path.name}.
    """
    path = Path(path)
    if not path.exists() or not path.is_dir():
        return []
    source = source_label or path.name
    chunks = []
    for ext in ("*.py", "*.txt", "*.md"):
        for f in path.rglob(ext):
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            lines = text.splitlines()
            block, length = [], 0
            for i, line in enumerate(lines):
                block.append(line)
                length += len(line) + 1
                if length >= max_chunk_chars or (block and line.strip() == "" and length > 100):
                    content = "\n".join(block).strip()
                    if len(content) > 50:
                        chunks.append({"id": f"{f.name}:{i}", "content": content[:max_chunk_chars], "source": source})
                    block, length = [], 0
            if block:
                content = "\n".join(block).strip()
                if len(content) > 50:
                    chunks.append({"id": f"{f.name}:end", "content": content[:max_chunk_chars], "source": source})
    return chunks


def load_corpus_from_jsonl(filepath: str | Path) -> List[Dict[str, str]]:
    """
    Load corpus from a JSONL file. Each line: {"id", "content", "source"} (source optional).
    Enables sharing and merging community or org-specific corpora.
    """
    path = Path(filepath)
    if not path.exists() or not path.is_file():
        return []
    import json
    chunks = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if "content" in obj:
                chunks.append({
                    "id": obj.get("id", f"jsonl:{len(chunks)}"),
                    "content": obj["content"],
                    "source": obj.get("source", "custom"),
                })
        except Exception:
            continue
    return chunks


def get_corpus(
    include_path: str | Path | None = None,
    include_jsonl: str | Path | None = None,
) -> List[Dict[str, str]]:
    """
    Return default corpus; optionally append chunks from a directory (include_path)
    and/or a JSONL file (include_jsonl). Merges in order: default + path + jsonl.
    """
    corpus = get_default_corpus()
    if include_path:
        extra = load_corpus_from_path(include_path)
        corpus = corpus + extra
    if include_jsonl:
        extra = load_corpus_from_jsonl(include_jsonl)
        corpus = corpus + extra
    return corpus
