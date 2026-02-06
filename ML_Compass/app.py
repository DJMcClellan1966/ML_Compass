"""
ML Compass - App entry point.
CLI and optional FastAPI server. Run from project root.
"""
import sys
import argparse
from pathlib import Path

# Ensure project root is on path
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ML_Compass.oracle import suggest as oracle_suggest, suggest_from_description
from ML_Compass.explainers import explain_concept
from ML_Compass.theory_channel import channel_capacity_bits, recommend_redundancy
from ML_Compass.socratic import debate_and_question
from ML_Compass.pattern_guidance import get_avoid_encourage
from ML_Compass.theory_corpus import get_corpus
from ML_Compass import quantum_enhancements

__version__ = "0.2.0"
API_VERSION = "0.2"

# ---------------------------------------------------------------------------
# Onboarding: no args -> 3-line intro + 3 example commands
# ---------------------------------------------------------------------------

ONBOARDING = """
ML Compass — Decide. Understand. Build. Think.

Get algorithm suggestions (oracle), concept explanations (theory/practice/ML), and Socratic questions.

Try:
  python -m ML_Compass oracle --tabular --classification --n_samples medium
  python -m ML_Compass explain regularization
  python -m ML_Compass guidance
"""


# ---------------------------------------------------------------------------
# Intent: route "describe your situation" to oracle / explain / debate
# ---------------------------------------------------------------------------

def route_intent(text: str) -> str:
    """
    Detect intent: "oracle" (what should I do?), "explain" (explain X), "debate" (is this a good idea?).
    Returns one of "oracle", "explain", "debate".
    """
    t = text.lower().strip()
    if not t:
        return "oracle"
    explain_triggers = ("explain", "what is", "what's", "meaning of", "define", "how does", "why ")
    debate_triggers = ("is it ok", "is this good", "should i", "is that bad", "good idea", "bad idea", "critique", "debate")
    if any(t.startswith(x) or x in t for x in explain_triggers):
        return "explain"
    if any(x in t for x in debate_triggers):
        return "debate"
    return "oracle"


def cmd_ask(description: str) -> None:
    """Single entry point: describe your situation; we route to oracle, explain, or debate."""
    intent = route_intent(description)
    if intent == "oracle":
        out = suggest_from_description(description)
        print("Pattern:", out.get("pattern"))
        print("Suggestion:", out.get("suggestion"))
        print("Why:", out.get("why"))
        if out.get("confidence") is not None:
            print("Confidence:", out.get("confidence"))
        for i, alt in enumerate(out.get("alternatives", [])[:2], 1):
            print(f"Also consider [{i}]:", alt.get("pattern"), "—", (alt.get("suggestion") or "")[:80])
    elif intent == "explain":
        # Extract concept: "explain X" / "what is X" -> X
        words = description.lower().replace("?", "").strip().split()
        concept = "entropy"
        for w in ("explain", "what", "meaning", "define"):
            if w in words:
                idx = words.index(w) + 1
                while idx < len(words) and words[idx] in ("is", "the", "a", "of"):
                    idx += 1
                if idx < len(words):
                    concept = "_".join(words[idx:idx+2]) if idx+1 < len(words) and len(words[idx]) < 15 else words[idx]
                    concept = concept.replace("-", "_")
                break
        out = explain_concept(concept)
        if not out["ok"]:
            print("Unknown concept. Available:", out.get("available", [])[:15])
            return
        for view_name, text in out["views"].items():
            src = (out.get("sources") or {}).get(view_name, "")
            print(f"[{view_name}]" + (f" (source: {src})" if src else ""), text)
    else:
        out = debate_and_question(description)
        print(out.get("debate", out.get("question", "")))


def cmd_oracle(profile_dict: dict) -> None:
    """Print oracle suggestion with confidence and alternatives."""
    out = oracle_suggest(profile_dict)
    print("Pattern:", out.get("pattern"))
    print("Suggestion:", out.get("suggestion"))
    print("Why:", out.get("why"))
    if out.get("matched_pattern") is not None:
        print("Matched rule:", out.get("matched_pattern"))
    if out.get("confidence") is not None:
        print("Confidence:", out.get("confidence"))
    for i, alt in enumerate(out.get("alternatives", [])[:2], 1):
        print(f"Also consider [{i}]:", alt.get("pattern"), "—", (alt.get("suggestion") or "")[:80])


def cmd_explain(concept: str) -> None:
    """Print cross-domain explanation with optional source citations."""
    out = explain_concept(concept, include_sources=True)
    if not out["ok"]:
        print("Unknown concept. Available:", out.get("available", []))
        return
    sources = out.get("sources") or {}
    for view_name, text in out["views"].items():
        src = sources.get(view_name, "")
        if src:
            print(f"[{view_name}] (source: {src})", text)
        else:
            print(f"[{view_name}]", text)


def cmd_explain_rag(concept: str, top_k: int = 3) -> None:
    """Explain concept via RAG (local embeddings or quantum_kernel). Cites chunk id/source."""
    corpus = get_corpus()
    out = None
    if quantum_enhancements.is_available():
        out = quantum_enhancements.explain_concept_rag(concept, corpus, top_k=top_k)
    if out is None:
        try:
            from ML_Compass import nl_kernel
            if nl_kernel.is_available():
                out = nl_kernel.explain_concept_rag(concept, corpus, top_k=top_k)
        except Exception:
            pass
    if out is None:
        print("RAG not available. Install: pip install sentence-transformers")
        print("Or use built-in: python -m ML_Compass explain", concept)
        return
    print("Concept:", out.get("concept"), "| source:", out.get("source", ""))
    with_sources = out.get("retrieved_with_sources")
    if with_sources:
        for i, r in enumerate(with_sources, 1):
            print(f"[{i}] (id: {r.get('id', '')}, source: {r.get('source', '')})", (r.get("content") or "")[:200] + ("..." if len(r.get("content") or "") > 200 else ""))
    else:
        for i, text in enumerate(out.get("retrieved", []), 1):
            print(f"[{i}]", text[:200] + "..." if len(text) > 200 else text)


def cmd_debate(statement: str) -> None:
    """Print debate + Socratic question."""
    out = debate_and_question(statement)
    print(out.get("debate", out.get("question", "")))


def cmd_guidance() -> None:
    """Print avoid/encourage guidance."""
    g = get_avoid_encourage(minimal=False)
    print("Avoid:", [p["pattern"] for p in g["avoid"]])
    print("Encourage:", [p["pattern"] for p in g["encourage"]])


def cmd_oracle_nl(description: str) -> None:
    """Oracle from natural language; shows confidence and alternatives."""
    out = suggest_from_description(description)
    print("Pattern:", out.get("pattern"))
    print("Suggestion:", out.get("suggestion"))
    print("Why:", out.get("why"))
    if out.get("confidence") is not None:
        print("Confidence:", out.get("confidence"))
    for i, alt in enumerate(out.get("alternatives", [])[:2], 1):
        print(f"Also consider [{i}]:", alt.get("pattern"), "—", (alt.get("suggestion") or "")[:80])


def cmd_capacity(signal: float, noise: float) -> None:
    """Channel capacity and redundancy recommendation."""
    C = channel_capacity_bits(signal_power=signal, noise_power=noise)
    rec = recommend_redundancy(signal_power=signal, noise_power=noise)
    print("Channel capacity (bits):", C)
    print("Recommended ensemble size:", rec["recommended_models"])


def cmd_run_all(profile: dict, concept: str, statement: str) -> None:
    """Run oracle + explain + debate with defaults."""
    print("=== Oracle ===")
    cmd_oracle(profile)
    print()
    print("=== Explain:", concept, "===")
    cmd_explain(concept)
    print()
    print("=== Debate ===")
    cmd_debate(statement)


def main_cli() -> None:
    parser = argparse.ArgumentParser(
        description="ML Compass - Decide. Understand. Build. Think.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m ML_Compass oracle --tabular --classification --n_samples medium
  python -m ML_Compass explain regularization
  python -m ML_Compass ask "I have imbalanced classes and 10k rows"
  python -m ML_Compass guidance
        """,
    )
    parser.add_argument("--version", action="store_true", help="Show version")
    sub = parser.add_subparsers(dest="command", help="Command")

    # ask (intent routing)
    p_ask = sub.add_parser("ask", help="Describe your situation; we route to oracle, explain, or debate")
    p_ask.add_argument("description", nargs="?", default="I have tabular data and need to classify.")
    p_ask.set_defaults(func=lambda a: cmd_ask(a.description))

    # oracle
    p_oracle = sub.add_parser("oracle", help="Get algorithm suggestion for problem profile")
    p_oracle.add_argument("--tabular", action="store_true", help="Tabular data")
    p_oracle.add_argument("--text", action="store_true", help="Text data")
    p_oracle.add_argument("--classification", action="store_true", help="Classification task")
    p_oracle.add_argument("--regression", action="store_true", help="Regression task")
    p_oracle.add_argument("--n_samples", choices=["small", "medium", "large"], default="medium")
    p_oracle.add_argument("--high_dim", action="store_true")
    p_oracle.add_argument("--need_safety", action="store_true")
    p_oracle.add_argument("--high_volume", action="store_true")
    p_oracle.add_argument("--unsupervised", action="store_true")
    p_oracle.add_argument("--cluster_shape", default=None)
    p_oracle.add_argument("--time_series", action="store_true")
    p_oracle.add_argument("--forecasting", action="store_true")
    p_oracle.add_argument("--recommender", action="store_true")
    p_oracle.add_argument("--cold_start", action="store_true")
    p_oracle.add_argument("--anomaly_detection", action="store_true")
    p_oracle.add_argument("--multi_label", action="store_true")
    p_oracle.set_defaults(func=lambda a: cmd_oracle(_profile_from_args(a)))

    # explain
    p_explain = sub.add_parser("explain", help="Explain a concept (entropy, regularization, overfitting, ...)")
    p_explain.add_argument("concept", nargs="?", default="entropy")
    p_explain.set_defaults(func=lambda a: cmd_explain(a.concept))

    # explain_rag
    p_explain_rag = sub.add_parser("explain_rag", help="Explain concept via RAG (local embeddings or quantum_kernel)")
    p_explain_rag.add_argument("concept", nargs="?", default="entropy")
    p_explain_rag.add_argument("--top_k", type=int, default=3)
    p_explain_rag.set_defaults(func=lambda a: cmd_explain_rag(a.concept, a.top_k))

    # debate
    p_debate = sub.add_parser("debate", help="Debate + Socratic question")
    p_debate.add_argument("statement", nargs="?", default="I used an ensemble of three models.")
    p_debate.set_defaults(func=lambda a: cmd_debate(a.statement))

    # capacity
    p_cap = sub.add_parser("capacity", help="Channel capacity and redundancy recommendation")
    p_cap.add_argument("--signal", type=float, default=10.0)
    p_cap.add_argument("--noise", type=float, default=1.0)
    p_cap.set_defaults(func=lambda a: cmd_capacity(a.signal, a.noise))

    # guidance
    p_guidance = sub.add_parser("guidance", help="Avoid/encourage ML patterns")
    p_guidance.set_defaults(func=lambda a: cmd_guidance())

    # oracle nl
    p_oracle_nl = sub.add_parser("oracle_nl", help="Oracle suggestion from natural language")
    p_oracle_nl.add_argument("description", nargs="?", default="My model overfits the training data.")
    p_oracle_nl.set_defaults(func=lambda a: cmd_oracle_nl(a.description))

    # run_all
    p_all = sub.add_parser("run_all", help="Run oracle + explain + debate with defaults")
    p_all.set_defaults(
        func=lambda a: cmd_run_all(
            {"tabular": True, "classification": True, "n_samples": "medium"},
            "entropy",
            "I used an ensemble.",
        )
    )

    # serve
    p_serve = sub.add_parser("serve", help="Start FastAPI server (pip install fastapi uvicorn)")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.set_defaults(func=lambda a: _run_serve(a.host, a.port))

    args = parser.parse_args()
    if getattr(args, "version", False):
        print(f"ML Compass {__version__} (API {API_VERSION})")
        return
    if not args.command:
        print(ONBOARDING.strip())
        print("\nFull help:")
        parser.print_help()
        return
    args.func(args)


def _run_serve(host: str, port: int) -> None:
    app = create_app()
    if app is None:
        print("Install fastapi and uvicorn: pip install fastapi uvicorn")
        sys.exit(1)
    import uvicorn
    uvicorn.run(app, host=host, port=port)


def _profile_from_args(a) -> dict:
    profile = {}
    if getattr(a, "tabular", False):
        profile["tabular"] = True
    if getattr(a, "text", False):
        profile["text"] = True
    if getattr(a, "classification", False):
        profile["classification"] = True
    if getattr(a, "regression", False):
        profile["regression"] = True
    if getattr(a, "n_samples", None):
        profile["n_samples"] = a.n_samples
    if getattr(a, "high_dim", False):
        profile["high_dim"] = True
    if getattr(a, "need_safety", False):
        profile["need_safety"] = True
    if getattr(a, "high_volume", False):
        profile["high_volume"] = True
    if getattr(a, "unsupervised", False):
        profile["unsupervised"] = True
    if getattr(a, "cluster_shape", None):
        profile["cluster_shape"] = a.cluster_shape
    if getattr(a, "time_series", False):
        profile["time_series"] = True
    if getattr(a, "forecasting", False):
        profile["forecasting"] = True
    if getattr(a, "recommender", False):
        profile["recommender"] = True
    if getattr(a, "cold_start", False):
        profile["cold_start"] = True
    if getattr(a, "anomaly_detection", False):
        profile["anomaly_detection"] = True
    if getattr(a, "multi_label", False):
        profile["multi_label"] = True
    if not profile:
        profile = {"tabular": True, "classification": True, "n_samples": "medium"}
    return profile


def create_app():
    """Create FastAPI app for ML Compass (optional)."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import JSONResponse
    except ImportError:
        return None
    app = FastAPI(title="ML Compass", description="Decide. Understand. Build. Think.", version=__version__)

    @app.get("/")
    def root():
        return {"name": "ML Compass", "tagline": "Decide. Understand. Build. Think."}

    @app.get("/version")
    def version():
        return {"version": __version__, "api_version": API_VERSION}

    @app.middleware("http")
    async def add_api_version_header(request, call_next):
        response = await call_next(request)
        response.headers["X-API-Version"] = API_VERSION
        return response

    @app.post("/oracle")
    def api_oracle(profile: dict):
        return oracle_suggest(profile)

    @app.get("/explain/{concept}")
    def api_explain(concept: str):
        return explain_concept(concept, include_sources=True)

    @app.get("/explain/rag/{concept}")
    def api_explain_rag(concept: str, top_k: int = 3):
        corpus = get_corpus()
        out = None
        if quantum_enhancements.is_available():
            out = quantum_enhancements.explain_concept_rag(concept, corpus, top_k=top_k)
        if out is None:
            try:
                from ML_Compass import nl_kernel
                if nl_kernel.is_available():
                    out = nl_kernel.explain_concept_rag(concept, corpus, top_k=top_k)
            except Exception:
                pass
        if out is not None:
            return out
        return {"ok": False, "concept": concept, "message": "RAG needs sentence-transformers or quantum_kernel. Use GET /explain/{concept} for built-in explainers."}

    @app.post("/debate")
    def api_debate(statement: str):
        return debate_and_question(statement)

    @app.get("/capacity")
    def api_capacity(signal_power: float = 10.0, noise_power: float = 1.0):
        try:
            C = channel_capacity_bits(signal_power, noise_power)
            rec = recommend_redundancy(signal_power, noise_power)
            return {"channel_capacity_bits": C, "recommend_redundancy": rec}
        except ImportError as e:
            raise HTTPException(500, str(e))

    @app.get("/guidance")
    def api_guidance(minimal: bool = False):
        return get_avoid_encourage(minimal=minimal)

    @app.post("/oracle/nl")
    def api_oracle_nl(body: dict):
        description = body.get("description", "") if isinstance(body, dict) else ""
        return suggest_from_description(description)

    return app


if __name__ == "__main__":
    main_cli()
