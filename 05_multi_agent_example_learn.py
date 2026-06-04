# Load environment variables from .env file
import os
# Import necessary libraries
from typing import Dict, List, TypedDict, Annotated, Sequence, Any, Optional, Literal, Union
import json
# Modern imports for langchain and langgraph
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from dotenv import load_dotenv
load_dotenv()  # Load API keys from .env file
# Verify that the API key is loaded
if os.getenv("OPENAI_API_KEY") is None:
    print("Warning: OPENAI_API_KEY not found in environment variables.")
else:
    print("OPENAI_API_KEY found in environment variables.")

#1 Creating a Simple LLM Helper Function
# ask llm and fun params as prmompt model and temperature
def ask_llm(prompt, model: str = "gpt-3.5-turbo", temperature: float = 0.7) -> str:
    """Helper function to ask the LLM a question."""
    llm = ChatOpenAI(model=model, temperature=temperature)
    messages = [HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    return response.content

# Let's test our function
response = ask_llm("What is LangGraph and how does it relate to LangChain?")
print(response)



#2 simple graph with just one agent to understand these concepts:
class AgentState(TypedDict):
    user_query: List[BaseMessage] # The conversation history
    next: str # The next node to transition to

# Define a simple agent node
def simple_agent_node(state: AgentState) -> str:
    # Extract the latest user query from the conversation history
    """A simple agent that responds to the last message."""
    latest_query = state['user_query'][-1].content if state['user_query'] else "No query"

    # Ask the LLM for a response to the latest user query
    response = ask_llm(latest_query)
    print(f"LLM Response: {response}")
    # Transition to the next node (for simplicity, we end here)
    return {"user_query": state["user_query"] + [AIMessage(content=response)], "next": "output"}

# Define an output node
def output_node(state: AgentState):
    """Return the final state. This marks the end of the workflow."""
    return {"user_query": state["user_query"], "next": END}

#3 Build graph
# Build the graph
def build_simple_graph():
    """Build a simple LangGraph workflow."""
    # Create a new graph
    workflow = StateGraph(AgentState)
    # Add nodes
    workflow.add_node("agent", simple_agent_node)
    workflow.add_node("output", output_node)
    # Add edges
    workflow.add_edge("agent", "output")
    # Set the entry point
    workflow.set_entry_point("agent")
    # Compile the graph
    return workflow.compile()

# Create the graph
app = build_simple_graph()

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
    # Initialize the state with a test message
    query = input("\nEnter your question (e.g. 'What is capital of France ?'): ").strip()
    if not query:
        query = "Explain what a multi-agent system is in simple terms.?"
        
    initial_state = {
        "user_query": [HumanMessage(content=query)],
        "next": "agent"
    }

    result = app.invoke(initial_state)
    for message in result["user_query"]:
        if isinstance(message, HumanMessage):
            print(f"Human: {message.content}")
        elif isinstance(message, AIMessage):
            print(f"AI: {message.content}")

    print("\n── Final State ───────────────────────────────────────────")
    print(result)