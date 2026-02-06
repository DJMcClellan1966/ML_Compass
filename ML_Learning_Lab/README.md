# ML Learning Lab

**All-encompassing learning app:** books, levels, Learn, Try it, Build Knuth Machine.

The app code lives in **`../learning_app/`** (sibling to this folder): `curriculum.py`, `demos.py`, `app.py`, and `README.md`.

---

## 1. Curriculum (`learning_app/curriculum.py`)

**Books**

- Knuth (TAOCP)
- Skiena & Bentley
- Sedgewick
- Textbook concepts (Bishop, Goodfellow, Russell & Norvig)
- Information & communication theory
- Algorithm design patterns

**Levels**

- basics → intermediate → advanced → expert

**Items**

Each item has:

- `title`
- `book_id`
- `level`
- **Learn** text
- **Try it** code snippet
- optional `try_demo` (backend demo key)

---

## 2. Demos (`learning_app/demos.py`)

**Knuth**

- `knuth_lcg`, `knuth_shuffle`, `knuth_sample`, `knuth_heapsort`, `knuth_quicksort`, `knuth_binary_search`, `knuth_combinations`

**Skiena / Bentley**

- `bentley_kadane`, `skiena_backtrack` (greedy demo)

**Theory**

- `entropy_demo`, `channel_capacity`, `explain_bias_variance`, `error_correcting`

**Knuth Machine**

- `knuth_machine_run(steps, params)` — pipeline **LCG → Shuffle → Sample** with configurable `seed`, `lcg_n`, `sample_k`.

---

## 3. API (`learning_app/app.py`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/curriculum` | Full curriculum (items, books, levels). |
| GET | `/api/curriculum/book/<book_id>` | Items for one book. |
| GET | `/api/curriculum/level/<level>` | Items for one level. |
| GET / POST | `/api/try/<demo_id>` | Run a demo. |
| POST | `/api/knuth_machine` | Body: `{ "steps": ["lcg","shuffle","sample"], "params": { "seed", "lcg_n", "sample_k" } }`. |

---

## 4. UI (single-page app)

**Compass**

- **Learn** (entropy, bias_variance, capacity)
- **Decide** (oracle + guidance)
- **Practice** (toolbox demo)
- **Think** (debate)  
All in one tab.

**By Book**

- Choose a book → list of topics (with level) → click topic → **Learn** text + **Try it** (code snippet + “Run demo”).

**By Level**

- Choose basics / intermediate / advanced / expert → list of topics → same **Learn** + **Try it**.

**Build Knuth Machine**

- Checkboxes for LCG, Shuffle, Sample.
- Inputs for seed, LCG n, sample k.
- “Run pipeline” shows the chained output.

---

## 5. Run

From repo root:

```bash
python learning_app/app.py
```

Then open **http://127.0.0.1:5001**.

- Use **By Book** or **By Level** to move from basics to expert; each topic has a Learn section and a Try it demo.
- Use **Build Knuth Machine** to run the Knuth-style LCG → Shuffle → Sample pipeline.

`learning_app/README.md` describes these sections and the books/levels in more detail.
