
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
#from langchain_openai import ChatOpenAI

#from dotenv import load_dotenv
#import os 

#llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"), temperature=0)
llm = ChatOllama(model="qwen3:0.6b")

# Shared state
class State(TypedDict):
    task: str
    result: str


# =================================
# RESEARCH TEAM
# =================================

def web(state: State):
    response = llm.invoke(
        f"Research this topic using web-related knowledge: "
        f"{state['task']}"
    )
    return {"result": response.content}


def docs(state: State):
    response = llm.invoke(
        f"Find useful documentation information about: "
        f"{state['task']}"
    )
    return {"result": response.content}


def research_lead(state: State):
    response = llm.invoke(
        f"""
        You are the research lead.

        Coordinate the research team and summarize the research
        needed for this task.

        Task: {state['task']}
        Previous findings: {state['result']}
        """
    )
    return {"result": response.content}


# Build research subgraph
research_graph = StateGraph(State)

research_graph.add_node("web", web)
research_graph.add_node("docs", docs)
research_graph.add_node("research_lead", research_lead)

research_graph.add_edge(START, "web")
research_graph.add_edge("web", "docs")
research_graph.add_edge("docs", "research_lead")
research_graph.add_edge("research_lead", END)

research_team = research_graph.compile()


# =================================
# BUILD TEAM
# =================================

def architect(state: State):
    response = llm.invoke(
        f"Design a software solution for this task: {state['task']}"
    )
    return {"result": response.content}


def coder(state: State):
    response = llm.invoke(
        f"""
        You are a Python developer.
        Create a Python implementation based on this design:

        {state['result']}
        """
    )
    return {"result": response.content}


def build_lead(state: State):
    response = llm.invoke(
        f"""
        You are the build team lead.
        Review and summarize the software solution.

        Task: {state['task']}
        Work completed: {state['result']}
        """
    )
    return {"result": response.content}


# Build software subgraph
build_graph = StateGraph(State)

build_graph.add_node("architect", architect)
build_graph.add_node("coder", coder)
build_graph.add_node("build_lead", build_lead)

build_graph.add_edge(START, "architect")
build_graph.add_edge("architect", "coder")
build_graph.add_edge("coder", "build_lead")
build_graph.add_edge("build_lead", END)

build_team = build_graph.compile()


# =================================
# TOP-LEVEL SUPERVISOR
# =================================

def top_supervisor(state: State):
    response = llm.invoke(
        f"""
        You are the top-level supervisor.

        Choose which team should handle the task.

        Available teams:
        - research: For research, information gathering,
          and documentation tasks.
        - build: For software development and coding tasks.

        Task: {state['task']}

        Reply with exactly one word: research or build.
        """
    )

    decision = response.content.strip().lower()

    if decision not in ("research", "build"):
        decision = "research"

    return {"next": decision}


def route(state):
    return state["next"]


# =================================
# BUILD HIERARCHICAL GRAPH
# =================================

class MainState(TypedDict):
    task: str
    result: str
    next: str


graph = StateGraph(MainState)

graph.add_node("top_supervisor", top_supervisor)
graph.add_node("build_team", build_team)
graph.add_node("research_team", research_team)

graph.add_edge(START, "top_supervisor")

graph.add_conditional_edges(
    "top_supervisor",
    route,
    {
        "build": "build_team",
        "research": "research_team"
    }
)

graph.add_edge("build_team", END)
graph.add_edge("research_team", END)

app = graph.compile()


# =================================
# RUN
# =================================

result = app.invoke({
    "task": "Explain how to build a simple Python web application",
    "result": "",
    "next": ""
})

print(result["result"])
