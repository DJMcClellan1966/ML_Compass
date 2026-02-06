"""
Cross-domain explainers: one concept, multiple views (e.g. entropy: Shannon, Boltzmann, ML).
Each view includes optional source citation for trust and verifiability.
"""
from typing import Dict, Any, Optional

# concept -> view_name -> text
EXPLAINERS: Dict[str, Dict[str, str]] = {
    "entropy": {
        "information_theory": "Shannon entropy H = -sum p log p measures uncertainty in bits. Higher H means more randomness.",
        "thermodynamics": "Boltzmann linked entropy to disorder. In statistical mechanics, entropy counts microstates; same logarithmic form.",
        "ml": "In ML: decision tree splitting (information gain), softmax loss, regularization to encourage smooth distributions.",
    },
    "bias_variance": {
        "theory": "Bias is error from model being too simple; variance from being too sensitive to the training set. Tradeoff between underfitting and overfitting.",
        "practice": "Use validation set and cross-validation; regularize (L1/L2) or use ensemble to reduce variance.",
        "ml": "Bishop Ch. 3: balance capacity and regularization; more data often reduces variance.",
    },
    "capacity": {
        "information_theory": "Shannon channel capacity C = B log2(1 + S/N) bounds reliable transmission over a noisy channel.",
        "ml": "Model capacity: how complex a function the model can represent. Too high -> overfitting; too low -> underfitting.",
        "practice": "For teacher-student: capacity bounds how much knowledge you can compress into a smaller model.",
    },
    "regularization": {
        "theory": "Regularization adds a penalty to the loss to constrain model complexity. L1 (Lasso) promotes sparsity; L2 (Ridge) shrinks weights.",
        "practice": "Start with L2; use L1 when you need feature selection. Tune strength via validation or cross-validation.",
        "ml": "Bishop Ch. 1.3, 3: prevents overfitting by limiting effective capacity; equivalent to MAP with a prior on weights.",
    },
    "overfitting": {
        "theory": "Overfitting: model fits training noise, so generalization error increases. Bias–variance: high variance component.",
        "practice": "Use more data, regularization, early stopping, dropout (DL), or reduce model complexity. Always measure validation performance.",
        "ml": "Bishop Ch. 3; ESL Ch. 2. Capacity too high for the amount of data; validation curve diverges from train.",
    },
    "cross_validation": {
        "theory": "Cross-validation: partition data into folds, train on K-1 and validate on 1, rotate. Estimates generalization without a single holdout.",
        "practice": "Use 5- or 10-fold CV for model selection; stratified for classification. Avoid tuning on test; use nested CV if you need unbiased performance.",
        "ml": "Standard in sklearn (cross_val_score, cross_validate). Reduces variance of the performance estimate compared to a single split.",
    },
    "precision_recall": {
        "theory": "Precision: of predicted positives, how many are correct. Recall: of true positives, how many were found. Tradeoff controlled by decision threshold.",
        "practice": "Use precision–recall curve and F1 (or Fβ) when classes are imbalanced. Choose threshold by business cost of false positives vs false negatives.",
        "ml": "Sklearn: precision_score, recall_score, f1_score, precision_recall_curve. Prefer over accuracy when one class is rare.",
    },
    "embedding": {
        "theory": "Embedding: map discrete items (words, IDs) to dense vectors. Similarity in vector space reflects semantic or co-occurrence similarity.",
        "practice": "Use pretrained embeddings (e.g. word2vec, sentence-transformers) or train jointly with your task. Normalize or use cosine similarity.",
        "ml": "Word2Vec (Mikolov); neural nets with embedding layers. Foundation for RAG, retrieval, and semantic search.",
    },
    "gradient_descent": {
        "theory": "Gradient descent: minimize loss by repeatedly moving parameters in the direction of steepest decrease (−∇L). Learning rate controls step size.",
        "practice": "Use SGD or Adam; tune learning rate (and schedule). Monitor loss and validation metric; use early stopping.",
        "ml": "Bishop Ch. 5; Goodfellow Ch. 8. Stochastic minibatches reduce variance; momentum and adaptive LR speed convergence.",
    },
    "loss_functions": {
        "theory": "Loss measures discrepancy between prediction and target. MSE for regression; cross-entropy for classification; custom for ranking or structure.",
        "practice": "Match loss to task: cross-entropy for classification, MSE/MAE for regression. For imbalanced data, weighted cross-entropy or focal loss.",
        "ml": "Convex losses (MSE, log loss) have unique minima; non-convex (e.g. deep nets) need good initialization and optimization.",
    },
    "train_test_split": {
        "theory": "Split data so the model never sees test during training. Single split is simple; multiple splits or CV give more stable estimates.",
        "practice": "Typical 80/20 or 70/30; stratify for classification. Time series: train on past, test on future; no shuffle.",
        "ml": "sklearn.model_selection.train_test_split. Fit scalers and imputers on train only to avoid data leakage.",
    },
    "feature_engineering": {
        "theory": "Feature engineering: create inputs that make the learning problem easier. Domain knowledge often beats raw data.",
        "practice": "Start with baselines and simple features; add interactions and transforms (log, bins) based on validation. Automate with pipelines where possible.",
        "ml": "Skiena: reduce then solve. Good features reduce need for model capacity; often more impact than algorithm choice.",
    },
    "hyperparameter_tuning": {
        "theory": "Hyperparameters (learning rate, depth, regularization) are chosen outside training. Search space can be grid, random, or Bayesian.",
        "practice": "Use validation set or nested CV. GridSearchCV or RandomizedSearchCV in sklearn; Optuna or Ray Tune for scale.",
        "ml": "Never tune on test. More data often beats fancier tuning; start with sensible defaults.",
    },
}

# Optional source citation per (concept, view). Enables "why you can verify this."
EXPLAINER_SOURCES: Dict[str, Dict[str, str]] = {
    "entropy": {"information_theory": "Shannon 1948", "thermodynamics": "Boltzmann", "ml": "Bishop Ch. 1.6"},
    "bias_variance": {"theory": "Bishop Ch. 3", "practice": "ESL Ch. 7", "ml": "Bishop Ch. 3"},
    "capacity": {"information_theory": "Shannon 1948", "ml": "Bishop Ch. 3", "practice": "Goodfellow Ch. 5"},
    "regularization": {"theory": "Bishop Ch. 1.3", "practice": "ESL Ch. 3", "ml": "Bishop Ch. 3"},
    "overfitting": {"theory": "Bishop Ch. 3", "practice": "ML-Mastery", "ml": "ESL Ch. 2"},
    "cross_validation": {"theory": "ESL Ch. 7", "practice": "sklearn docs", "ml": "Bishop Ch. 1.3"},
    "precision_recall": {"theory": "Information retrieval / ESL", "practice": "sklearn metrics", "ml": "Bishop Ch. 1.5"},
    "embedding": {"theory": "Mikolov et al. word2vec", "practice": "sentence-transformers", "ml": "Goodfellow Ch. 6"},
    "gradient_descent": {"theory": "Bishop Ch. 5", "practice": "Goodfellow Ch. 8", "ml": "Bishop Ch. 5"},
    "loss_functions": {"theory": "Bishop Ch. 1", "practice": "sklearn/keras", "ml": "Bishop Ch. 1"},
    "train_test_split": {"theory": "ESL Ch. 7", "practice": "sklearn.model_selection", "ml": "Bishop Ch. 1.3"},
    "feature_engineering": {"theory": "Skiena Algorithm Design", "practice": "ML-Mastery", "ml": "ESL Ch. 2"},
    "hyperparameter_tuning": {"theory": "ESL Ch. 7", "practice": "sklearn GridSearchCV", "ml": "Bishop Ch. 1.3"},
}


def explain_concept(concept: str, include_sources: bool = True) -> Dict[str, Any]:
    """
    Return multiple views (e.g. information theory, physics, ML) for a concept.
    Optionally include source citations per view for verifiability.

    Args:
        concept: e.g. "entropy", "bias_variance", "regularization", "cross_validation"
        include_sources: if True, add "sources" dict (view_name -> source string)

    Returns:
        {"ok": bool, "concept": str, "views": dict or None, "sources": dict or None, "available": list}
    """
    key = concept.lower().replace(" ", "_").replace("-", "_")
    if key not in EXPLAINERS:
        return {
            "ok": False,
            "concept": concept,
            "views": None,
            "sources": None,
            "available": list(EXPLAINERS.keys()),
        }
    views = EXPLAINERS[key]
    sources = None
    if include_sources and key in EXPLAINER_SOURCES:
        sources = {k: EXPLAINER_SOURCES[key].get(k, "") for k in views}
    return {
        "ok": True,
        "concept": concept,
        "views": views,
        "sources": sources,
        "available": list(EXPLAINERS.keys()),
    }
