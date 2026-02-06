"""
Algorithm Oracle: problem profile -> pattern, suggestion, why.
Supports profile-based rules and NL description via pattern_guidance + embeddings.
Returns confidence, matched_profile/matched_pattern, and 1-2 alternatives for transparency.
"""
from typing import Dict, Any, List, Optional

def _rule(profile: Dict[str, Any], pattern: str, suggestion: str, why: str) -> Dict[str, Any]:
    return {"profile": profile, "pattern": pattern, "suggestion": suggestion, "why": why}

# Rule table: problem profile -> (pattern, suggestion, why)
# Classification
ORACLE_RULES: List[Dict[str, Any]] = [
    _rule({"tabular": True, "classification": True, "n_samples": "small"}, "Classification (small n)", "LogisticRegression or RandomForest with default regularization.", "Small n favors regularized models; avoid overfitting."),
    _rule({"tabular": True, "classification": True, "n_samples": "medium"}, "Classification (medium n)", "RandomForest or SVC; consider ensemble of 3-5 models with majority vote.", "Ensemble reduces variance; theory-as-channel suggests 3-5 models with majority vote."),
    _rule({"tabular": True, "classification": True, "n_samples": "large"}, "Classification (large n)", "Gradient boosting or deep model; ensemble still helps for robustness.", "Enough data for more capacity; ensemble corrects errors (Shannon)."),
    _rule({"high_dim": True, "classification": True}, "High-dim classification", "PCA or mutual-information feature selection + LogisticRegression or RandomForest.", "Bishop: bias-variance; reduce dimensions or regularize."),
    _rule({"high_dim": True, "classification": True, "n_samples": "small"}, "High-dim, small n", "Strong regularization (Ridge/Lasso) or feature selection first; avoid complex models.", "Limited data + many features -> overfitting; reduce dimension or regularize heavily."),
    _rule({"text": True, "need_safety": True, "high_volume": True}, "Preprocess-then-classify (Skiena: reduce then solve)", "Use toolbox.data.preprocess(..., advanced=True) with safety filter; then classifier.", "Text + safety implies preprocessing compartment; high volume benefits from dedup."),
    _rule({"unsupervised": True, "cluster_shape": "unknown"}, "Density-based or hierarchical", "Try DBSCAN or hierarchical clustering; use silhouette to compare.", "Unknown k and shape suggest DBSCAN or dendrogram inspection."),
    # Regression
    _rule({"tabular": True, "regression": True, "n_samples": "small"}, "Regression (small n)", "Ridge or Lasso regression; avoid complex models. Consider Bayesian regression for uncertainty.", "Small n: regularization and parsimony; avoid overfitting."),
    _rule({"tabular": True, "regression": True, "n_samples": "medium"}, "Regression (medium n)", "Ridge, RandomForest, or Gradient Boosting; validate with CV. Try ensemble of 3-5 for robustness.", "Medium n allows more flexibility; ensemble reduces variance."),
    _rule({"tabular": True, "regression": True, "n_samples": "large"}, "Regression (large n)", "Gradient boosting (XGBoost, LightGBM) or neural net; still use validation and early stopping.", "Enough data for non-linear models; monitor validation loss."),
    _rule({"high_dim": True, "regression": True}, "High-dim regression", "Ridge/Lasso or ElasticNet; or feature selection (e.g. mutual info) then Ridge/RandomForest.", "High dim -> regularize or select; Lasso for sparsity."),
    # Time series
    _rule({"time_series": True, "forecasting": True}, "Time series forecasting", "Use ARIMA/Prophet for univariate; consider SARIMAX for seasonality. For many series, global models or neural (e.g. N-BEATS) if enough data.", "Classical methods are strong baselines; neural for complex patterns and scale."),
    _rule({"time_series": True, "n_samples": "small"}, "Time series (limited data)", "Stick to ARIMA or simple exponential smoothing; avoid deep models. Use walk-forward validation.", "Limited history -> simple models; validate with expanding or rolling window."),
    _rule({"time_series": True, "anomaly_detection": True}, "Time series anomaly detection", "Statistical bounds (rolling mean ± k*std), Prophet residuals, or Isolation Forest on lag features.", "Detect deviations from expected pattern; avoid training on contaminated period."),
    # Recommender
    _rule({"recommender": True, "n_samples": "medium"}, "Recommender (medium data)", "Matrix factorization (SVD) or collaborative filtering; cold start with content features or fallback to popular.", "Balance collaborative signal with item/user features for cold start."),
    _rule({"recommender": True, "n_samples": "large"}, "Recommender (large scale)", "Two-tower or retrieval + ranking; use approximate nearest neighbors for candidates. Train on implicit or explicit feedback.", "Scale requires efficient retrieval; two-tower for semantic similarity."),
    _rule({"recommender": True, "cold_start": True}, "Recommender (cold start)", "Use content-based (item/user features) or hybrid; warm up with rules or popularity until enough interactions.", "Cold start needs features or fallbacks; hybrid improves over time."),
    # Anomaly detection
    _rule({"unsupervised": True, "anomaly_detection": True}, "Anomaly detection (unsupervised)", "Isolation Forest, One-Class SVM, or local outlier factor. Optionally autoencoders if you have enough normal data.", "No labels: model normality or density; isolate points that are easy to separate."),
    _rule({"anomaly_detection": True, "n_samples": "small"}, "Anomaly detection (small n)", "Simple thresholds or Isolation Forest; avoid deep models. Use domain rules if available.", "Small n: simple, interpretable methods; combine with domain knowledge."),
    # Multi-label
    _rule({"multi_label": True, "classification": True}, "Multi-label classification", "Use OneVsRest or classifier chain; binary relevance for independence. Consider label powerset if few label combinations.", "Multi-label: model each label or dependencies; choose by label correlation."),
    _rule({"multi_label": True, "n_samples": "large"}, "Multi-label (large n)", "Classifier chain or sequence-to-sequence; neural multi-label heads. Metric: F1 macro/micro, Hamming loss.", "Enough data for chain or neural; report multi-label metrics."),
]

DEFAULT_SUGGESTION = "No match; use default: RandomForest or LogisticRegression."
DEFAULT_WHY = "Fallback when profile does not match rules."


def get_all_oracle_rules() -> List[Dict[str, Any]]:
    """Built-in rules plus user-defined rules from ML_COMPASS_RULES env (file or directory)."""
    try:
        from .user_rules import load_user_oracle_rules
        extra = load_user_oracle_rules()
        return ORACLE_RULES + extra
    except Exception:
        return ORACLE_RULES


def _profile_overlap(profile: Dict[str, Any], rule_profile: Dict[str, Any]) -> int:
    """Number of key-value pairs in profile that match rule_profile."""
    return sum(1 for k, v in profile.items() if rule_profile.get(k) == v)


def _alternatives_for_profile(profile: Dict[str, Any], exclude_idx: Optional[int] = None, top_n: int = 2) -> List[Dict[str, Any]]:
    """Return up to top_n alternative rules, scored by profile overlap (excluding exact match)."""
    rules = get_all_oracle_rules()
    scored = []
    for i, r in enumerate(rules):
        if i == exclude_idx:
            continue
        overlap = _profile_overlap(profile, r["profile"])
        if overlap > 0:
            scored.append((overlap, {"pattern": r["pattern"], "suggestion": r["suggestion"], "why": r["why"]}))
    scored.sort(key=lambda x: -x[0])
    return [alt for _, alt in scored[:top_n]]


def suggest(profile: Dict[str, Any], include_alternatives: bool = True) -> Dict[str, Any]:
    """
    Given a problem profile, return pattern, suggestion, why, and optional alternatives.

    Args:
        profile: e.g. {"tabular": True, "classification": True, "n_samples": "medium"}
        include_alternatives: if True, add "alternatives" (1-2 other rules to consider)

    Returns:
        {"ok": bool, "pattern": str, "suggestion": str, "why": str, "profile_used": dict,
         "matched_profile": dict or None, "confidence": float, "alternatives": list}
    """
    rules = get_all_oracle_rules()
    for i, r in enumerate(rules):
        if r["profile"] == profile:
            alternatives = _alternatives_for_profile(profile, exclude_idx=i, top_n=2) if include_alternatives else []
            return {
                "ok": True,
                "pattern": r["pattern"],
                "suggestion": r["suggestion"],
                "why": r["why"],
                "profile_used": profile,
                "matched_profile": profile,
                "matched_pattern": r["pattern"],
                "confidence": 1.0,
                "why_this_rule": r["why"],
                "alternatives": alternatives,
            }
    # No exact match: still offer best partial matches as alternatives
    alternatives = _alternatives_for_profile(profile, exclude_idx=None, top_n=2) if include_alternatives else []
    return {
        "ok": False,
        "pattern": None,
        "suggestion": DEFAULT_SUGGESTION,
        "why": DEFAULT_WHY,
        "profile_used": profile,
        "matched_profile": None,
        "matched_pattern": None,
        "confidence": 0.0,
        "why_this_rule": None,
        "alternatives": alternatives,
    }


def suggest_from_description(
    description: str,
    include_alternatives: bool = True,
) -> Dict[str, Any]:
    """
    Oracle path from natural language: match description to ML pattern guidance.
    Uses embedding kernel (local or quantum) when available; else keyword fallback.
    Returns confidence and 1-2 alternatives when possible.

    Args:
        description: e.g. "My model memorizes the training set" or "I have 10k rows, regression"
        include_alternatives: if True, add "alternatives" (1-2 other suggestions)

    Returns:
        {"ok": bool, "pattern": str, "suggestion": str, "why": str, "source": str,
         "confidence": float, "alternatives": list}
    """
    from .pattern_guidance import get_rules_for_nl_oracle
    rules = get_rules_for_nl_oracle()
    # Try embedding-based oracle (local kernel first, then quantum)
    try:
        from . import nl_kernel
        out = nl_kernel.oracle_suggest_nl_with_alternatives(description, rules, top_main=1, top_alternatives=2)
        if out is not None:
            result = out if isinstance(out, dict) else {}
            if not result.get("alternatives") and include_alternatives and result.get("ok"):
                result["alternatives"] = []
            return {**result, "source": result.get("source", "nl_match")}
    except Exception:
        pass
    try:
        from .quantum_enhancements import oracle_suggest_nl
        out = oracle_suggest_nl(description, rules)
        if out is not None:
            alts = []
            if include_alternatives:
                # Get 2 more by re-calling with top_k and taking indices 1,2 (we'd need to change oracle_suggest_nl to return top_k)
                pass  # quantum_enhancements returns single match; alternatives left empty for now
            return {
                **out,
                "confidence": 0.85 if out.get("ok") else 0.0,
                "alternatives": alts,
                "source": out.get("source", "quantum_kernel"),
            }
    except Exception:
        pass
    # Keyword fallback: find first rule whose description words appear in description
    desc_lower = description.lower()
    candidates = []
    for r in rules:
        words = set(r["description"].lower().split())
        matches = sum(1 for w in words if len(w) > 4 and w in desc_lower)
        if matches > 0:
            candidates.append((matches, r))
    candidates.sort(key=lambda x: -x[0])
    if candidates:
        best = candidates[0][1]
        alts = [{"pattern": c[1]["pattern"], "suggestion": c[1]["suggestion"], "why": c[1]["why"]} for _, c in candidates[1:3]] if include_alternatives else []
        return {
            "ok": True,
            "pattern": best["pattern"],
            "suggestion": best["suggestion"],
            "why": best["why"],
            "source": "keyword_fallback",
            "confidence": 0.6,
            "alternatives": alts,
        }
    return {
        "ok": False,
        "pattern": None,
        "suggestion": DEFAULT_SUGGESTION,
        "why": DEFAULT_WHY,
        "source": "no_match",
        "confidence": 0.0,
        "alternatives": [],
    }
