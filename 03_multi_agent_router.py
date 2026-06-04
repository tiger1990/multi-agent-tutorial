"""
LESSON 3 — Multi-Agent System with LLM Router (needs API keys)
Run: python 03_multi_agent_router.py

Covers:
  - Conditional edges (routing between agents)
  - Router agent that classifies user intent
  - Math agent (uses LLM reasoning, no tools)
  - Search agent (uses web_search tool + ReAct)
  - add_conditional_edges()

Flow:
  START → router_agent → (math_agent OR search_agent) → END

Requires .env with ONE of:
  GROQ_API_KEY=...      ← free at console.groq.com (default)
  GOOGLE_API_KEY=...    ← requires billing enabled on GCP project

Also needs:
  SERPER_API_KEY=...    ← SerpAPI key from serpapi.com
"""

import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langchain.agents import create_agent

load_dotenv()


# ── STATE ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    user_query: str
    answer: str


# ── LLM ───────────────────────────────────────────────────────────────────────

def get_llm():
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    if os.getenv("GROQ_API_KEY"):
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)
    if os.getenv("GOOGLE_API_KEY"):
        return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
    raise EnvironmentError("Set OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in .env")


# ── TOOL ──────────────────────────────────────────────────────────────────────

@tool
def web_search(user_query: str) -> str:
    """
    Search the internet for real-time information.

    Args:
        user_query: Plain-text search query.

    Returns:
        Top search results as a formatted string.
    """
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return f"[mock search result for: {user_query}]"

    import requests

    resp = requests.get(
        "https://serpapi.com/search",
        params={"q": user_query, "api_key": api_key, "engine": "google"},
    )
    data = resp.json()

    snippets = [
        f"• {item.get('title', '')}: {item.get('snippet', '')}"
        for item in data.get("organic_results", [])[:3]
    ]
    return "\n".join(snippets) if snippets else "No results found."


# ── NODES ─────────────────────────────────────────────────────────────────────

def router_agent(state: AgentState) -> dict:
    """Accepts the user query — routing decision is in routing_logic() below."""
    print("\n[router] query received:", state["user_query"])
    return {}  # state already has user_query; nothing to add here


def math_agent(state: AgentState) -> dict:
    """Solves math or logic problems using the LLM's built-in reasoning."""
    print("[math_agent] solving:", state["user_query"])
    llm = get_llm()
    prompt = (
        f"You are a precise math solver. Show your working step by step.\n\n"
        f"Problem: {state['user_query']}"
    )
    response = llm.invoke(prompt)
    answer = response.content.strip()
    print("[math_agent] solved.")
    return {"answer": answer}


def search_agent(state: AgentState) -> dict:
    """Answers factual/current-events questions using a ReAct + web_search loop."""
    print("[search_agent] searching:", state["user_query"])
    llm = get_llm()
    agent = create_agent(llm, [web_search])
    result = agent.invoke({"messages": [("human", state["user_query"])]})
    answer = result["messages"][-1].content
    print("[search_agent] done.")
    return {"answer": answer}


# ── ROUTING LOGIC ─────────────────────────────────────────────────────────────
# This function is called by add_conditional_edges.
# It must return the NAME of the next node to execute.

def routing_logic(state: AgentState) -> Literal["math_agent", "search_agent"]:
    """Ask the LLM which agent is best for this query."""
    llm = get_llm()
    prompt = f"""You are a query router. Choose the best agent for this query.

Query: {state['user_query']}

Agents:
- math_agent: solves math equations, calculations, algebra, geometry, statistics
- search_agent: answers questions about real-world facts, news, people, events

Respond with ONLY the agent name (math_agent or search_agent). Nothing else."""

    response = llm.invoke(prompt)
    decision = response.content.strip().lower()
    print(f"[router] decision: '{decision}'")

    if "math" in decision:
        return "math_agent"
    return "search_agent"


# ── GRAPH ─────────────────────────────────────────────────────────────────────
#
#  START
#    │
#    ▼
#  router_agent
#    │
#    ├─(math)──► math_agent ──► END
#    │
#    └─(search)─► search_agent ──► END

workflow = StateGraph(AgentState)

workflow.add_node("router_agent", router_agent)
workflow.add_node("math_agent",   math_agent)
workflow.add_node("search_agent", search_agent)

workflow.add_edge(START, "router_agent")

# Conditional edge: after router_agent, call routing_logic() to pick next node
workflow.add_conditional_edges("router_agent", routing_logic)

workflow.add_edge("math_agent",   END)
workflow.add_edge("search_agent", END)

app = workflow.compile()


# ── GRAPH VISUALIZATION ───────────────────────────────────────────────────────
# Article uses: Image(app.get_graph().draw_mermaid_png())  ← Jupyter only
# Always save to PNG; also display inline when running inside Jupyter.

graph_png = app.get_graph().draw_mermaid_png()
with open("graph_router.png", "wb") as f:
    f.write(graph_png)
print("Graph saved → graph_router.png  (open to see the workflow diagram)")

try:
    from IPython import get_ipython
    if get_ipython() is not None:
        from IPython.display import Image, display
        display(Image(graph_png))
except ImportError:
    pass


# ── RUN ───────────────────────────────────────────────────────────────────────

EXAMPLE_QUERIES = [
    "What is 15% of 840?",
    "Solve: 3x² + 5x - 2 = 0",
    "Who is the current Prime Minister of India?",
    "What happened at the 2024 Paris Olympics?",
]

if __name__ == "__main__":
    print("=" * 55)
    print("  LESSON 3: Multi-Agent Router")
    print("=" * 55)
    print("\nExample queries you can try:")
    for i, q in enumerate(EXAMPLE_QUERIES, 1):
        print(f"  {i}. {q}")

    query = input("\nYour question: ").strip()
    if not query:
        query = EXAMPLE_QUERIES[0]
        print(f"Using default: {query}")

    result = app.invoke({"user_query": query, "answer": ""})

    print("\n── Answer ───────────────────────────────────────────")
    print(result["answer"])

    print("\nKey takeaways:")
    print("  • routing_logic() returns a node name string")
    print("  • add_conditional_edges() calls it after router_agent")
    print("  • The LLM itself decides which agent to use")
    print("  • Each agent specialises — math vs. search")
