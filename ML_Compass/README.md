# ML Compass

**Decide. Understand. Build. Think.**

Oracle + **Explainers** (theory/practice/ML) + **Theory-as-Channel** + **Socratic** + RAG + pattern guidance.

---

## Version and API

- **Version:** `0.2.0` — `python -m ML_Compass --version`
- **API version:** `0.2` — returned in `GET /version` and `X-API-Version` header. Compatibility: we add fields before changing or removing existing ones.

---

## Run from project root

```powershell
cd c:\Users\DJMcC\OneDrive\Desktop\ML_Compass
```

**Onboarding (no args):** run `python -m ML_Compass` to see a 3-line intro and 3 example commands.

- `python -m ML_Compass <command> ...` (recommended)
- `python ML_Compass/run.py <command> ...`

---

## Quick start: NL and RAG without quantum_kernel

For “describe your problem” and RAG to work well out of the box, use local embeddings:

```powershell
pip install sentence-transformers
```

Then `oracle_nl`, `ask`, and `explain_rag` use the local model; **quantum_kernel** remains an optional upgrade.

---

## CLI

### Ask – one entry point (intent routing)

Describe your situation; we route to oracle, explain, or debate:

```powershell
python -m ML_Compass ask "I have imbalanced classes and 10k rows"
python -m ML_Compass ask "Explain regularization"
python -m ML_Compass ask "Is it ok to use 10 models in an ensemble?"
```

### Oracle – algorithm suggestion (with confidence and alternatives)

```powershell
python -m ML_Compass oracle --tabular --classification --n_samples medium
python -m ML_Compass oracle --tabular --regression --n_samples small
python -m ML_Compass oracle --time_series --forecasting
python -m ML_Compass oracle --recommender --cold_start
python -m ML_Compass oracle --unsupervised --anomaly_detection
python -m ML_Compass oracle --multi_label --classification
python -m ML_Compass oracle --high_dim --n_samples small
```

Profiles: `--tabular`, `--text`, `--classification`, `--regression`, `--n_samples small|medium|large`, `--high_dim`, `--time_series`, `--forecasting`, `--recommender`, `--cold_start`, `--anomaly_detection`, `--multi_label`, `--unsupervised`, `--need_safety`, `--high_volume`, `--cluster_shape`.

### Explain – cross-domain concepts (with source citations)

Built-in concepts include: `entropy`, `bias_variance`, `capacity`, `regularization`, `overfitting`, `cross_validation`, `precision_recall`, `embedding`, `gradient_descent`, `loss_functions`, `train_test_split`, `feature_engineering`, `hyperparameter_tuning`.

```powershell
python -m ML_Compass explain entropy
python -m ML_Compass explain regularization
python -m ML_Compass explain cross_validation
```

Responses include a **source** per view (e.g. Bishop Ch. 3, Shannon 1948) when available.

### Explain (RAG) – theory corpus with citations

Uses local embeddings (or quantum_kernel if available). Returns chunk **id** and **source** for verification.

```powershell
python -m ML_Compass explain_rag overfitting --top_k 3
```

### Oracle (NL) – natural language (confidence + alternatives)

```powershell
python -m ML_Compass oracle_nl "My model overfits the training data."
```

### Debate, Capacity, Guidance, Run all

```powershell
python -m ML_Compass debate "I used an ensemble of three models."
python -m ML_Compass capacity --signal 10 --noise 1
python -m ML_Compass guidance
python -m ML_Compass run_all
```

---

## Web API

```powershell
pip install fastapi uvicorn
python -m ML_Compass serve --port 8000
```

- **Root:** http://127.0.0.1:8000/
- **Version:** `GET /version` → `{"version": "0.2.0", "api_version": "0.2"}`
- **Docs:** http://127.0.0.1:8000/docs  
- **X-API-Version** header on all responses.

**Endpoints:**  
`POST /oracle`, `POST /oracle/nl`, `GET /explain/{concept}`, `GET /explain/rag/{concept}?top_k=3`, `GET /guidance`, `POST /debate`, `GET /capacity?signal_power=10&noise_power=1`

Oracle responses include **matched_profile**, **matched_pattern**, **confidence**, and **alternatives** when applicable.

---

## Trust and citations

- **Explainers:** each view can include a **source** (e.g. Bishop Ch. 3, Shannon 1948).
- **RAG:** responses include **retrieved_with_sources** (chunk id and source, e.g. `theory_corpus`, `Bishop Ch. 3`).
- **Oracle:** API returns **matched_profile** and **matched_pattern** plus **why_this_rule** so you can see which rule fired.

---

## User-defined rules

Load extra oracle rules from a file or directory via **ML_COMPASS_RULES**:

```powershell
set ML_COMPASS_RULES=C:\path\to\my_rules.yaml
python -m ML_Compass oracle --tabular --classification
```

**Single file (YAML or JSON):**

```yaml
rules:
  - profile: { tabular: true, classification: true, custom_flag: true }
    pattern: "Company policy"
    suggestion: "Use only Model X in production."
    why: "Internal compliance."
```

**Directory:** place multiple `.yaml` or `.json` files in the path; each can contain a `rules` list with the same structure.

---

## Theory corpus and custom corpora

- **Default corpus:** built-in chunks with `id`, `content`, `source` (e.g. Bishop, ML-Mastery).
- **Add from disk:** `get_corpus(include_path=Path("C:/.../ML-Mastery-Python"))` or load via `theory_corpus.load_corpus_from_path(path)`.
- **JSONL format:** one JSON object per line: `{"id": "...", "content": "...", "source": "optional"}`. Use `theory_corpus.load_corpus_from_jsonl(filepath)` and merge with `get_corpus(include_jsonl=path)`.

---

## As a library

```python
from ML_Compass import oracle_suggest, suggest_from_description, explain_concept
from ML_Compass import channel_capacity_bits, recommend_redundancy, correct_predictions

# Oracle (with confidence and alternatives)
out = oracle_suggest({"tabular": True, "classification": True, "n_samples": "medium"})
print(out["suggestion"], out["why"], out.get("confidence"), out.get("alternatives"))

# Explainer (with sources)
out = explain_concept("regularization", include_sources=True)
print(out["views"], out.get("sources"))

# NL oracle
out = suggest_from_description("My model overfits.")
```

---

## Dependencies

- **Python 3.8+**
- **numpy**
- **ml_toolbox** (optional) — for theory_channel (capacity) and Socratic (debate).
- **sentence-transformers** (optional) — for local NL and RAG; recommended for best “describe your problem” experience.
- **quantum_kernel** (optional) — upgrade for embeddings when available.
- **fastapi**, **uvicorn** (optional) — for `serve`.

---

## Optional: Quantum Kernel + RAG

See **QUANTUM_KERNEL_AND_ML_COMPASS.md**. Compass works without it; local embeddings (sentence-transformers) are the default for NL and RAG.
