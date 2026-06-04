"""
LESSON 2 — Single ReAct Agent with Web Search (needs API keys)
Run: python 02_single_agent.py

Covers:
  - @tool decorator to expose a function as an LLM tool
  - create_agent (Think → Act → Observe loop)
  - Groq (default) or Gemini LLM
  - Single-node linear graph

Requires .env with ONE of:
  GROQ_API_KEY=...      ← free at console.groq.com (default)
  GOOGLE_API_KEY=...    ← requires billing enabled on GCP project

Also needs:
  SERPER_API_KEY=...    ← free tier at serper.dev
"""

import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

load_dotenv()


# ── STATE ─────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    user_query: str
    answer: str


# ── TOOL ──────────────────────────────────────────────────────────────────────
# The @tool decorator turns any Python function into something the LLM can call.
# The docstring becomes the tool description the model reads to decide when to use it.

@tool
def web_search(user_query: str) -> str:
    """
    Search the internet for real-time information.
    Use when the question requires current events, live data, or facts
    not in the model's training data.

    Args:
        user_query: Plain-text search query.

    Returns:
        Top search results as a formatted string.
    """
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return "SERPER_API_KEY not set — returning mock result for: " + user_query

    import requests

    print(f"  [web_search] called with: {user_query!r}")
    resp = requests.get(
        "https://serpapi.com/search",
        params={"q": user_query, "api_key": api_key, "engine": "google"},
    )
    data = resp.json()

    snippets = []
    for item in data.get("organic_results", [])[:3]:
        snippets.append(f"• {item.get('title', '')}: {item.get('snippet', '')}")
    return "\n".join(snippets) if snippets else "No results found."

    # ── ARTICLE APPROACH: SerperDevTool (requires crewai-tools with SerperDevTool) ──
    # from crewai_tools import SerperDevTool
    # return SerperDevTool().run(query=user_query)


# ── LLM ───────────────────────────────────────────────────────────────────────
# Uses Groq by default (free, no billing required).
# Falls back to Gemini if GROQ_API_KEY is missing (requires GCP billing enabled).

def get_llm():
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    if os.getenv("GROQ_API_KEY"):
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)
    if os.getenv("GOOGLE_API_KEY"):
        return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.7)
    raise EnvironmentError("Set OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in .env")


# ── NODE ──────────────────────────────────────────────────────────────────────
# A ReAct agent loops internally: Reason → pick tool → call tool → observe result
# → reason again → final answer. create_agent handles all of this.

SYSTEM_PROMPT = (
    "You are a helpful research assistant with access to a web_search tool. "
    "For ANY question about current events, real-time data, weather, prices, "
    "or recent news — you MUST call web_search before answering. "
    "Never say you cannot access the internet; use your tool instead."
)

def search_agent_node(state: AgentState) -> dict:
    print("\n[search_agent] thinking about:", state["user_query"])
    llm = get_llm()
    agent = create_agent(llm, [web_search])
    result = agent.invoke({
        "messages": [
            ("system", SYSTEM_PROMPT),
            ("human", state["user_query"]),
        ]
    })
    final_message = result["messages"][-1].content
    print("[search_agent] answer:", final_message[:120], "...")
    return {"answer": final_message}


# ── GRAPH ─────────────────────────────────────────────────────────────────────

workflow = StateGraph(AgentState)
workflow.add_node("search_agent", search_agent_node)
workflow.add_edge(START, "search_agent")
workflow.add_edge("search_agent", END)
app = workflow.compile()


# ── GRAPH VISUALIZATION ───────────────────────────────────────────────────────
# Article uses: Image(app.get_graph().draw_mermaid_png())  ← Jupyter only
# Always save to PNG; also display inline when running inside Jupyter.

graph_png = app.get_graph().draw_mermaid_png()
with open("graph_single_agent.png", "wb") as f:
    f.write(graph_png)
print("Graph saved → graph_single_agent.png  (open to see the workflow diagram)")

try:
    from IPython import get_ipython
    if get_ipython() is not None:
        from IPython.display import Image, display
        display(Image(graph_png))
except ImportError:
    pass


# ── RUN ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  LESSON 2: Single ReAct Agent + Web Search")
    print("=" * 55)

    query = input("\nEnter your question (e.g. 'What is LangGraph?'): ").strip()
    if not query:
        query = "What is LangGraph and why should I use it?"

    result = app.invoke({"user_query": query, "answer": ""})

    print("\n── Answer ───────────────────────────────────────────")
    print(result["answer"])

    print("\nKey takeaways:")
    print("  • @tool turns a function into an LLM-callable tool")
    print("  • create_agent loops: Think → Act → Observe")
    print("  • The graph is just one node — routing comes in Lesson 3")
