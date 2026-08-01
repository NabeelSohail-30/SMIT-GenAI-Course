# RAG & Knowledge Systems

**SMIT GenAI Course — Module 3 (Weeks 7–9)**
Saylani Mass IT Training | Continuation Track

The module where the LLM stops being a clever stranger and starts answering
questions about *your* data.

---

## Where this sits in the course

| | Module | Status |
|---|---|---|
| Module 1 | Python & API Development Foundations | done |
| Module 2 | LLM & GenAI Foundations | **prerequisite** |
| **Module 3** | **RAG & Knowledge Systems** | **you are here** |
| Module 4 | Agentic AI Development (LangChain + LangGraph) | comes next |
| Module 5 | Production, Deployment & Monitoring | later |
| Module 6 | Capstone Project | later |

**Assumed knowledge:** Python, and Module 2 — in particular Lecture 02
(tokenization), Lecture 03 (the context window) and Lecture 17 (hallucination,
which is the problem this module solves). No maths background is assumed; the
vector maths is built from scratch in Lecture 01.

**Module sequence:** Vectors → Embeddings → VectorDB → RAG (no framework) →
LangChain. Lecture 01 covers the first three at intro depth in one session and
sets the conceptual tone for everything after it.

---

## Contents

```
RAG_Knowledge_Systems/
├── README.md                 ← you are here
├── lectures/                 ← plain-text lecture scripts (no code)
│   └── 01_vectors_embeddings_and_vector_databases.txt
└── code_examples/            ← standalone runnable scripts (no prose)
    ├── requirements.txt
    ├── 01_vectors_and_cosine_similarity.py
    ├── 02_sentence_embeddings_and_similarity.py
    ├── 03_visualize_embeddings_pca.py
    └── 04_faiss_similarity_search.py
```

Same convention as Module 2: lecture files are self-contained and can be handed
to a student for self-study, and every code example runs on its own with no
imports between them.

---

## Setup

```bash
# from the repository root
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r RAG_Knowledge_Systems/code_examples/requirements.txt

cd RAG_Knowledge_Systems/code_examples
python 01_vectors_and_cosine_similarity.py
```

**No API keys anywhere in this lecture.** Everything runs locally and costs
nothing — a deliberate change of pace after Module 2, and it means students
without a payment card are not blocked.

### The one setup warning

`sentence-transformers` pulls in `torch`, which is a large download (~2 GB on
Linux with the default CUDA wheels). Have students install it **before** the
session. If bandwidth or disk is tight, install the CPU-only build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Scripts 02–04 also download the `all-MiniLM-L6-v2` model (~90 MB) to
`~/.cache/huggingface` on first run. **Run script 02 once yourself before
class** so the model is already cached and nobody watches a progress bar on the
projector.

Script 01 needs only NumPy, so it is the fallback for any student whose
environment is still broken.

---

## Lecture 01 — teaching order

| Section | Then run |
|---|---|
| Part 0 — Intro to NLP | *(discussion only)* |
| Part 1 — Vectors, cosine similarity | Paper exercise first, **then** `01_vectors_and_cosine_similarity.py` |
| Part 2 — Embeddings | `02_sentence_embeddings_and_similarity.py`, then `03_visualize_embeddings_pca.py` |
| Part 3 — Vector databases *(kept short)* | `04_faiss_similarity_search.py` |

**Do the Part 1 paper exercise before showing the code.** The whole point is
that students compute the cosine similarity of `[3,4]` and `[6,8]` by hand and
*then* watch the machine agree. Running the script first skips the moment that
makes it stick.

Part 3 is deliberately light — it is an appetizer for the RAG lecture, not a
vector-database deep dive. Resist the urge to explain HNSW.

---

## Live demos to have open during class

| Tool | Used for |
|---|---|
| [TensorFlow Embedding Projector](https://projector.tensorflow.org) | Part 1/2 — an interactive 3-D word embedding space. The best two minutes in the lecture. |
| [OpenAI Tokenizer](https://platform.openai.com/tokenizer) | Part 2 — 30-second callback to Module 2, Lecture 02 |
| [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) | Part 2 — current embedding model rankings, so nobody trusts a list from a slide |

---

## ⚠️ Before you teach: verify these

1. **Model names** — `MODEL_NAME` at the top of scripts 02, 03 and 04. Hugging
   Face model IDs are stable but not immortal.
2. **A clean install** in a fresh venv, on the OS your students actually use.
   The `faiss-cpu` / `torch` combination is where installs break.
3. **The embedding dimension table** in the lecture (384 / 768 / 1536 / 3072)
   and the model landscape section — providers ship new embedding models
   regularly.
4. **Run all four scripts end to end.** Script 03 writes `embeddings_2d.png`;
   confirm it opens on the projector machine.

---

## Where this lecture hands off

Lecture 01 ends on a bridge, not a conclusion. Students finish with:

- retrieval working (embed → index → top-k)
- an explicit unsolved problem: a vector search **always** returns k results,
  even when nothing relevant exists

The next lecture answers that by building a full RAG pipeline by hand — load,
chunk, embed, store, retrieve, assemble the prompt, generate with citations —
with no framework. LangChain comes only after students have done it the hard
way once.
