"""
LESSON 1 — LangGraph Core Concepts (no API keys needed)
Run: python 01_concepts.py

Covers:
  - AgentState (shared notepad between agents)
  - Nodes (functions that read/write state)
  - Edges (connections between nodes)
  - StateGraph (the workflow builder)
  - How to compile and invoke a graph
"""

from langgraph.graph import START, StateGraph, END
from typing import TypedDict


# ── 1. STATE ──────────────────────────────────────────────────────────────────
# Think of state as the shared notepad that every node can read and write.

class AgentState(TypedDict):
    user_query: str
    processed: str
    answer: str


# ── 2. NODES ──────────────────────────────────────────────────────────────────
# Each node is a plain Python function. It receives state, does work, returns
# a dict with only the keys it wants to update.

def input_node(state: AgentState) -> dict:
    print("\n[input_node] received query:", state["user_query"])
    return {"processed": state["user_query"].strip().lower()}


def process_node(state: AgentState) -> dict:
    print("[process_node] processing:", state["processed"])
    result = f"Processed result for: '{state['processed']}'"
    return {"answer": result}


def output_node(state: AgentState) -> dict:
    print("[output_node] final answer:", state["answer"])
    return {}  # nothing to update — just prints


# ── 3. GRAPH ──────────────────────────────────────────────────────────────────
# StateGraph wires nodes together with edges.

workflow = StateGraph(AgentState)

workflow.add_node("input_node",   input_node)
workflow.add_node("process_node", process_node)
workflow.add_node("output_node",  output_node)

# Linear edges: START → input → process → output → END
workflow.add_edge(START,          "input_node")
workflow.add_edge("input_node",   "process_node")
workflow.add_edge("process_node", "output_node")
workflow.add_edge("output_node",  END)

app = workflow.compile()


# ── 4. RUN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  LESSON 1: LangGraph Core Concepts")
    print("=" * 55)

    initial_state = {"user_query": "Hello LangGraph!", "processed": "", "answer": ""}
    final_state = app.invoke(initial_state)

    print("\n── Final state ──────────────────────────────────────")
    for key, value in final_state.items():
        print(f"  {key}: {value}")

    print("\nKey takeaways:")
    print("  • AgentState is the shared notepad (TypedDict)")
    print("  • Nodes are plain Python functions")
    print("  • Edges define execution order")
    print("  • compile() → invoke() runs the graph")
