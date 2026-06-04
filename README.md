# Multi-Agent Systems with LangGraph

A hands-on tutorial series for building multi-agent AI systems using [LangGraph](https://github.com/langchain-ai/langgraph) and [LangChain](https://github.com/langchain-ai/langchain). Each lesson builds on the last, introducing one core concept at a time.

## Lessons

| File | Lesson | API Keys Required |
|------|--------|-------------------|
| `01_concepts.py` | LangGraph core concepts — state, nodes, edges, graph | None |
| `02_single_agent.py` | Single ReAct agent with web search | LLM + Serper |
| `03_multi_agent_router.py` | LLM-based router dispatching to specialised agents | LLM + Serper |
| `04_multi_agent_example.py` | 3-agent pipeline with structured message history | LLM |
| `05_multi_agent_example_learn.py` | Extended learning example — single agent with OpenAI | OpenAI |

## Prerequisites

- Python 3.10+
- A free [Groq](https://console.groq.com) account **or** an [OpenAI](https://platform.openai.com) account **or** a Google Cloud project with the Gemini API enabled
- (Optional) A free [SerpAPI](https://serpapi.com) account for web search lessons

## Setup

### 1. Clone and create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy the example file and fill in your API keys:

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder values:

```env
# Option A: Groq (free, no billing required) — https://console.groq.com
GROQ_API_KEY=your_groq_api_key_here

# Option B: Google Gemini (requires GCP billing) — https://aistudio.google.com/apikey
GOOGLE_API_KEY=your_google_api_key_here

# Option C: OpenAI — https://platform.openai.com/api-keys
OPENAI_API_KEY=your_openai_api_key_here

# Web search (optional) — free tier at https://serpapi.com
SERPER_API_KEY=your_serper_api_key_here
```

You only need **one** LLM key. The scripts check `OPENAI_API_KEY` → `GROQ_API_KEY` → `GOOGLE_API_KEY` in that order and use whichever is set.

## Running the Lessons

```bash
# Lesson 1 — no API keys needed
python 01_concepts.py

# Lesson 2 — requires one LLM key + optional SERPER_API_KEY
python 02_single_agent.py

# Lesson 3 — requires one LLM key + optional SERPER_API_KEY
python 03_multi_agent_router.py

# Lesson 4 — requires one LLM key
python 04_multi_agent_example.py

# Lesson 5 — requires OPENAI_API_KEY
python 05_multi_agent_example_learn.py
```

Lessons 2 and 3 save workflow diagrams as PNG files (`graph_single_agent.png`, `graph_router.png`) in the project directory.

## Project Structure

```
.
├── 01_concepts.py                   # Core LangGraph primitives
├── 02_single_agent.py               # ReAct agent + web search
├── 03_multi_agent_router.py         # LLM router → math or search agent
├── 04_multi_agent_example.py        # Planner → executor → reviewer pipeline
├── 05_multi_agent_example_learn.py  # Extended learning example
├── requirements.txt
├── .env.example                     # Environment variable template
└── .env                             # Your local keys (git-ignored)
```

## Key Concepts Covered

- **AgentState** — shared `TypedDict` that every node reads and writes
- **Nodes** — plain Python functions that transform state
- **Edges** — wiring that defines execution order
- **Conditional edges** — LLM-driven routing between agents
- **ReAct loop** — Reason → Act → Observe cycle via `create_agent`
- **Message history** — `HumanMessage` / `AIMessage` / `SystemMessage` with the `add_messages` reducer
- **Pipeline agents** — planner, executor, and reviewer collaborating over shared state
