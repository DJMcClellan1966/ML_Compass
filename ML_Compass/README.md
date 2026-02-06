# ML Compass

**Decide. Understand. Build. Think.**

Oracle (what to do) + Explainers (why, cross-domain) + Theory-as-Channel (ensembles) + Socratic (debate + question). Optional RAG and pattern guidance.

## Run from repo root

```powershell
cd c:\Users\DJMcC\OneDrive\Desktop\ML_Compass
python -m ML_Compass oracle --tabular --classification --n_samples medium
python -m ML_Compass explain entropy
python -m ML_Compass debate "I used an ensemble."
python -m ML_Compass capacity --signal 10 --noise 1
```

## Package contents

- **oracle** — suggest algorithm from profile or NL description
- **explainers** — entropy, bias_variance, capacity (information theory, ML, practice)
- **pattern_guidance** — avoid/encourage patterns; get_avoid_encourage, get_rules_for_nl_oracle
- **theory_channel** — channel_capacity_bits, recommend_redundancy (needs ml_toolbox.communication_theory)
- **theory_corpus** — default theory chunks for RAG
- **socratic** — debate_and_question (needs ml_toolbox.agent_enhancements.socratic_method)
- **rag_enhancements** — query expansion, rerank (optional sentence_transformers)
- **quantum_enhancements** — oracle_suggest_nl, explain_concept_rag (optional quantum_kernel)
- **app** — CLI and optional FastAPI serve

The **learning_app** (at repo root) uses this package for its Compass tab.
