"""
LESSON 4 — Multi-Agent Messaging with HumanMessage / AIMessage
Run: python 04_multi_agent_example.py

Covers:
  - HumanMessage, AIMessage, SystemMessage from langchain_core.messages
  - Passing structured messages between agents via state
  - A 3-agent pipeline: planner → executor → reviewer
  - How agents read and append to a shared message history
"""

import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()


# ── STATE ─────────────────────────────────────────────────────────────────────
# add_messages is a reducer: it appends new messages instead of overwriting.

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str


# ── LLM ───────────────────────────────────────────────────────────────────────

def get_llm():
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
    if os.getenv("GROQ_API_KEY"):
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)
    if os.getenv("GOOGLE_API_KEY"):
        return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.5)
    raise EnvironmentError("Set OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in .env")


# ── AGENT 1: PLANNER ──────────────────────────────────────────────────────────
# Reads the task, creates a step-by-step plan, appends it as an AIMessage.

def planner_agent(state: AgentState) -> dict:
    print("\n[planner] creating plan...")
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content="You are a project planner. Given a task, output a short 3-step plan."),
        HumanMessage(content=f"Task: {state['task']}"),
    ])
    print(f"[planner] plan ready: {response.content[:80]}...")
    return {"messages": [AIMessage(content=response.content, name="planner")]}


# ── AGENT 2: EXECUTOR ─────────────────────────────────────────────────────────
# Reads the plan from message history, executes/expands each step.

def executor_agent(state: AgentState) -> dict:
    print("\n[executor] executing plan...")
    llm = get_llm()

    plan = next((m.content for m in state["messages"] if getattr(m, "name", "") == "planner"), "")

    response = llm.invoke([
        SystemMessage(content="You are a task executor. Take the plan and write the actual implementation or output for each step in detail."),
        HumanMessage(content=f"Plan:\n{plan}\n\nTask: {state['task']}"),
    ])
    print(f"[executor] execution ready: {response.content[:80]}...")
    return {"messages": [AIMessage(content=response.content, name="executor")]}


# ── AGENT 3: REVIEWER ─────────────────────────────────────────────────────────
# Reads both plan and execution, writes a short quality review.

def reviewer_agent(state: AgentState) -> dict:
    print("\n[reviewer] reviewing output...")
    llm = get_llm()

    plan     = next((m.content for m in state["messages"] if getattr(m, "name", "") == "planner"), "")
    executed = next((m.content for m in state["messages"] if getattr(m, "name", "") == "executor"), "")

    response = llm.invoke([
        SystemMessage(content="You are a quality reviewer. Review the plan and execution. Give a score out of 10 and 2 suggestions for improvement."),
        HumanMessage(content=f"Plan:\n{plan}\n\nExecution:\n{executed}"),
    ])
    print(f"[reviewer] review ready: {response.content[:80]}...")
    return {"messages": [AIMessage(content=response.content, name="reviewer")]}


# ── GRAPH ─────────────────────────────────────────────────────────────────────
# START → planner → executor → reviewer → END

workflow = StateGraph(AgentState)
workflow.add_node("planner",  planner_agent)
workflow.add_node("executor", executor_agent)
workflow.add_node("reviewer", reviewer_agent)

workflow.add_edge(START,      "planner")
workflow.add_edge("planner",  "executor")
workflow.add_edge("executor", "reviewer")
workflow.add_edge("reviewer", END)

app = workflow.compile()


# ── RUN ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  LESSON 4: Multi-Agent Messaging")
    print("=" * 55)
    print("\nMessage types used:")
    print("  HumanMessage  — input from the user")
    print("  AIMessage     — output from an LLM/agent")
    print("  SystemMessage — instructions for the LLM")

    task = input("\nEnter a task (e.g. 'Build a weather app in Python'): ").strip()
    if not task:
        task = "Build a simple to-do list app in Python"
        print(f"Using default: {task}")

    result = app.invoke({"task": task, "messages": []})

    print("\n" + "=" * 55)
    print("  FULL MESSAGE HISTORY")
    print("=" * 55)
    for msg in result["messages"]:
        role = getattr(msg, "name", msg.__class__.__name__)
        print(f"\n── {role.upper()} {'─'*(45-len(role))}")
        print(msg.content)

    print("\nKey takeaways:")
    print("  • HumanMessage / AIMessage / SystemMessage structure LLM input")
    print("  • add_messages reducer appends — never overwrites — history")
    print("  • Agents read prior messages to build on each other's work")
