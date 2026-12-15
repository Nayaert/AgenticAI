from typing import TypedDict
#from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

#from dotenv import load_dotenv
#import os 

#load_dotenv()

#llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))
llm = ChatOllama(model="qwen3:0.6b")

# Define shared state
class State(TypedDict):
    task: str
    next: str
    research: str
    code: str
    writing: str


# Agent 1: Researcher
def researcher(state: State):
    response = llm.invoke(
        f"You are a researcher. Research this task and provide useful facts:\n"
        f"{state['task']}"
    )
    return {"research": response.content}


# Agent 2: Coder
def coder(state: State):
    response = llm.invoke(
        f"You are a Python coder. Create a simple Python example "
        f"related to this task:\n{state['task']}"
    )
    return {"code": response.content}


# Agent 3: Writer
def writer(state: State):
    response = llm.invoke(
        f"You are a technical writer. Write a clear final explanation "
        f"using the research and code below.\n"
        f"Task: {state['task']}\n"
        f"Research: {state['research']}\n"
        f"Code: {state['code']}"
    )
    return {"writing": response.content}


# Supervisor Agent
def supervisor(state: State):
    response = llm.invoke(
        f"""
You are a supervisor coordinating three agents.

Available agents:
- researcher: Gather background facts.
- coder: Create a Python example.
- writer: Prepare the final explanation.
- finish: Finish the workflow.

Task: {state['task']}

Research completed: {bool(state['research'])}
Code completed: {bool(state['code'])}
Writing completed: {bool(state['writing'])}

Choose the next agent.
Follow this order:
1. researcher
2. coder
3. writer
4. finish

Reply with ONLY one word:
researcher, coder, writer, or finish.
"""
    )

    return {"next": response.content.strip().lower()}


# Routing function
def route(state: State):
    return state["next"]


# Build the graph
graph = StateGraph(State)

graph.add_node("supervisor", supervisor)
graph.add_node("researcher", researcher)
graph.add_node("coder", coder)
graph.add_node("writer", writer)

graph.add_edge(START, "supervisor")

graph.add_conditional_edges(
    "supervisor",
    route,
    {
        "researcher": "researcher",
        "coder": "coder",
        "writer": "writer",
        "finish": END,
    }
)

# Workers report back to supervisor
graph.add_edge("researcher", "supervisor")
graph.add_edge("coder", "supervisor")
graph.add_edge("writer", "supervisor")

app = graph.compile()


# Execute the workflow
result = app.invoke({
    "task": "Explain tidal energy and write a simple Python example",
    "next": "",
    "research": "",
    "code": "",
    "writing": "",
})

print(result["writing"])
