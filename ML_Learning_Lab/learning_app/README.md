# Learning App

Backend and UI for **ML Learning Lab**: curriculum, demos, and Knuth Machine.

## Sections

- **Curriculum** (`curriculum.py`) — Books, levels, and items (Learn text + Try it snippet + optional demo key).
- **Demos** (`demos.py`) — Knuth, Skiena/Bentley, and theory demos; plus `knuth_machine_run` (LCG → Shuffle → Sample).
- **API** (`app.py`) — REST endpoints for curriculum, try/demo, and Knuth Machine. See main [README](../README.md) for routes.

## Books

| Book | Scope |
|------|--------|
| Knuth (TAOCP) | Algorithms, LCG, shuffle, sample, heapsort, quicksort, binary search, combinations. |
| Skiena & Bentley | Algorithm design; e.g. Kadane, backtrack/greedy. |
| Sedgewick | Algorithms and data structures. |
| Bishop, Goodfellow, Russell & Norvig | ML/AI textbook concepts. |
| Information & communication theory | Entropy, channel capacity, error correction. |
| Algorithm design patterns | Reusable patterns across books. |

## Levels

- **basics** — Introductory material.
- **intermediate** — Core topics.
- **advanced** — Deeper or combined ideas.
- **expert** — Specialized or research-oriented.

Each curriculum item has a `level`; the UI filters by **By Book** or **By Level** so you can progress from basics to expert.

## Run

From repo root: `python learning_app/app.py`, then open http://127.0.0.1:5001.
