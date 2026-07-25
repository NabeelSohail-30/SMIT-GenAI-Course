# LLM & GenAI Foundations

**SMIT GenAI Course — Module 2 (Weeks 4–6)**
Saylani Mass IT Training | Continuation Track

The bridge module between *"I can write Python and build a Flask app"* and
*"I can build applications on top of LLM APIs."*

---

## Where this sits in the course

| | Module | Status |
|---|---|---|
| Phase 0 | Bridge: No-Code → Code-First AI | done |
| Module 1 | Python & API Development Foundations (Python, Flask, FastAPI) | **prerequisite** |
| **Module 2** | **LLM & GenAI Foundations** | **you are here** |
| Module 3 | RAG & Knowledge Systems (embeddings, vector DBs) | comes next |
| Module 4 | Agentic AI Development (LangChain + LangGraph) | later |
| Module 5 | Production, Deployment & Monitoring | later |
| Module 6 | Capstone Project | later |

**Assumed knowledge:** Python fundamentals, virtual environments, pip, `.env`
files, and the HTTP request/response cycle from the Flask module. No prior AI,
ML or maths background is assumed anywhere in this module.

**Explicit scope boundary:** this module — and this course — covers *inference
only*. You call pretrained models through an API, or run an already-trained
open-source model locally. There is **no training and no fine-tuning code
anywhere in this material**. Lecture 05 states this boundary and explains why.

**How it ends:** Lecture 17 walks through hallucination, hits the wall where
"just paste the source document into the prompt" stops scaling, and hands off
directly to Module 3. Week 7 opens by answering the question Week 6 ends on —
teach them as one continuous arc, not two separate topics.

---

## Contents

```
LLM_GENAI_Foundations/
├── README.md                 ← you are here
├── resources.txt             ← every external link used across the module
├── lectures/                 ← 18 plain-text lecture scripts (no code)
└── code_examples/            ← 18 standalone runnable scripts (no prose)
```

Lecture files are self-contained scripts an instructor can read from or hand to
a student for self-study. Each covers exactly one concept and ends with 3–5 key
takeaways. Code examples are individually runnable — no shared modules, no
imports between them. Run any single file on its own.

---

## Setup

From the repository root:

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r LLM_GENAI_Foundations/code_examples/requirements.txt

# 3. Configure your API keys
cd LLM_GENAI_Foundations/code_examples
cp .env.example .env              # Windows: copy .env.example .env
# now open .env and paste in your keys

# 4. Verify .env is NOT tracked by git — this must print nothing
git status --porcelain | grep "\.env$"

# 5. Run your first script
python 01_openai_basic_completion.py
```

### On API keys and money

`.env` is already covered by this repository's `.gitignore`. **Verify it anyway
before your first push.** An API key is a credit card number — see Lecture 07,
which covers signup, spending limits, and what to do if a key leaks.

- **No payment card?** Start with **Google AI Studio (Gemini)** — it has a
  genuinely usable free tier and needs no card. Scripts 03 and 06 use it, and
  every other exercise can be adapted to it.
- **OpenAI and Anthropic** both need a small prepaid balance. A few dollars
  covers every script here many times over.
- **Set a spending limit** in each provider console on day one.
- Scripts 04, 05, 10 and 11 (part 1) need **no key at all** and cost nothing —
  useful for students who are still getting set up.

### On the download-heavy scripts

Scripts 04 and 05 download open-source model weights to `~/.cache/huggingface`
on first run (~1 GB and ~270 MB respectively). Warn the class before running
these live, and run script 05 first if bandwidth is tight.

---

## Suggested teaching order

Read lecture N, then run the code example it points to. Lectures are grouped
into the three weeks of the module.

### Week 4 — Understanding & integrating LLMs

| # | Lecture | Then run |
|---|---|---|
| 01 | What is an LLM? | `01`, `02`, `03` — same prompt, three providers |
| 02 | Tokens and tokenization | `10_token_counting_demo.py` *(no key needed)* |
| 03 | The context window | `11_context_window_overflow_demo.py` |
| 04 | Temperature and top_p | `09_temperature_top_p_demo.py` |
| 05 | Inference vs training | `05`, then `04` *(no key needed; big downloads)* |
| 06 | Intro to transformers | `05_transformers_pipeline_intro.py` |
| 07 | Getting API keys | `.env.example`, then `01` |
| 08 | Comparing providers | `06_compare_request_response_shapes.py` |
| 09 | Streaming responses | `07_streaming_openai.py`, `08_streaming_anthropic.py` |
| 10 | Cost and pricing models | `10`, and `17` for the quadratic-growth effect |

> **Ordering note:** lecture 07 (API keys) is listed seventh but must be done
> **first in practice** — nobody can run anything without keys. The usual
> approach is to do the Lecture 07 setup walkthrough at the start of the very
> first session, then teach 01–06 with working keys already in place.
>
> Similarly, script `05` is a gentler introduction than script `04`, so run it
> first even though it is numbered second.

### Week 5 — Prompt engineering

| # | Lecture | Then run |
|---|---|---|
| 11 | System vs user prompts | `16`, `17` |
| 12 | Zero-shot vs few-shot | `12_zero_shot_vs_few_shot.py` |
| 13 | Chain-of-thought prompting | `13_chain_of_thought_demo.py` |
| 14 | Structured output & function calling | `14_json_structured_output.py`, `15_function_calling_tool_use.py` |
| 15 | Common prompt failure patterns | `16` |
| 16 | Iterative prompt debugging | `16_bad_prompt_vs_good_prompt_debugging.py` |

### Week 6 — Limitations, state, and the hand-off

| # | Lecture | Then run |
|---|---|---|
| 17 | LLM limitations and hallucinations | `18_hallucination_demo.py` |
| 18 | Multi-turn conversations and state | `17_multi_turn_conversation_demo.py` |

Close the module on Lecture 17's hand-off section, which states the problem
Module 3 exists to solve.

---

## Live demos to have open during class

Every lecture that benefits from a live demonstration says so explicitly in a
**LIVE DEMO — RUN THIS IN CLASS** section. Have these tabs open before you
start. Full list with URLs in `resources.txt`.

| Tool | Used for |
|---|---|
| [OpenAI Tokenizer](https://platform.openai.com/tokenizer) | Lecture 02 — paste sentences, watch the token count. The single best demo in the module. |
| [Google AI Studio](https://aistudio.google.com) | Lecture 04 — drag the temperature slider live |
| [OpenAI Playground](https://platform.openai.com/playground) | Lecture 11 — separate system-prompt box |
| [OpenAI models & pricing](https://openai.com/api/pricing/) | Lectures 08, 10 — read current numbers on screen |
| [Anthropic models & pricing](https://docs.anthropic.com/en/docs/about-claude/models) | Lectures 08, 10 |
| [Gemini models & pricing](https://ai.google.dev/gemini-api/docs/models) | Lectures 08, 10 |
| Provider consoles | Lecture 07 — walk through key creation on the projector |
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Lecture 06 — show the attention diagrams only |

---

## ⚠️ Before you teach: verify these

This material contains numbers and names that go stale. Check them in a fresh
browser tab before each delivery:

1. **Model names** in the `MODEL = ` constant at the top of every script. Each
   one is marked `VERIFY BEFORE CLASS`. A deprecated model produces a 404 in
   front of the class.
2. **Prices** in Lecture 10 and script `10_token_counting_demo.py` — these are
   deliberately round illustrative figures, clearly flagged as not real. Redo
   the arithmetic live with current rates; that exercise *is* the lesson.
3. **Context window sizes** in Lecture 03 and `11_context_window_overflow_demo.py`
   (the `CONTEXT_WINDOW` constant).
4. **`requirements.txt`** — do a clean install in a fresh venv and confirm it
   still resolves.
5. **Provider console UI** — signup flows in Lecture 07 change wording and menu
   placement regularly. Click through them yourself once before demonstrating.

Lecture 08 is built around this problem rather than pretending it away: it opens
with an instructor warning and turns "look up today's real numbers as a class"
into a graded exercise. The durable skill is knowing where to check, not
memorising a table.

---

## Project this module feeds

**Project 2 — Multi-Model Integration Service.** Extend the Week 3 FastAPI
service to support multiple LLM providers with runtime model switching and
basic usage/token tracking.

Everything that project needs is taught here:

- Provider SDK differences and why to abstract them → Lecture 08, script 06
- Streaming responses through an endpoint → Lecture 09, scripts 07–08
- Token counting and usage tracking → Lectures 02, 10, scripts 10, 17
- Conversation state and history trimming → Lectures 03, 18, script 17
- System prompt design → Lecture 11
