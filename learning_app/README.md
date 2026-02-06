# ML Learning Lab (learning_app)

**Learn · Decide · Practice · Think · By Book · By Level · Build Knuth Machine**

Single-page learning app that integrates **ML_Compass**, optional **ml_toolbox**, and curriculum from **Knuth (TAOCP), Skiena, Bentley, Sedgewick, textbook concepts, and information/communication theory**. Basics to expert, with **Learn** and **Try it** per topic, plus **Build Knuth Machine** pipeline.

---

## Run (from ML_Compass repo root)

```powershell
cd c:\Users\DJMcC\OneDrive\Desktop\ML_Compass
python learning_app/app.py
```

Then open: **http://127.0.0.1:5001**

(Port 5001 by default. Set `PORT=8080` to use 8080.)

---

## What you get

| Section | What it does |
|--------|----------------|
| **Compass** | Learn (entropy, bias_variance, capacity), Decide (oracle + guidance), Practice (toolbox/sklearn demo), Think (Socratic debate). |
| **By Book** | Pick a book (Knuth, Skiena & Bentley, Sedgewick, Textbook concepts, Information & communication, Algorithm design). Each topic has **Learn** text and **Try it** (run demo). |
| **By Level** | Basics → Intermediate → Advanced → Expert. Same topics, filtered by difficulty. |
| **Build Knuth Machine** | Chain TAOCP-style steps: **LCG** → **Shuffle** → **Sample**. Set seed and params, run pipeline. |

---

## Requirements

- **Python 3.8+**
- **Flask** (`pip install flask`)
- **ML_Compass** (this repo) — Compass tab works when the package is present
- **ml_toolbox** (optional) — Practice uses sklearn fallback if missing
- **knuth_algorithms**, **foundational_algorithms**, **algorithm_design_patterns** (optional) — for By Book / By Level demos and Knuth Machine; demos show errors if not installed
