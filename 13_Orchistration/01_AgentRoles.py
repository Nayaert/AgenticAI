from typing import TypedDict
from langchain_ollama import ChatOllama
#from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

#from dotenv import load_dotenv
#import os

#load_dotenv()

llm = ChatOllama(model="qwen3:0.6b")
#llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"))

# Shared data
class State(TypedDict):
    topic: str
    answer: str


# Agent 1: Researcher
def researcher(state: State):
    response = llm.invoke(
        f"You are a researcher. Give a fact-based report on {state['topic']}"
    )
    return {"answer": response.content}


# Agent 2: Writer
def writer(state: State):
    response = llm.invoke(
        f"You are a writer. Turn this fact into an engaging story:\n{state['answer']}"
    )
    return {"answer": response.content}


# Agent 3: Reviewer
def reviewer(state: State):
    response = llm.invoke(
        f"You are a reviewer. Check this answer and improve it:\n{state['answer']}"
    )
    return {"answer": response.content}


# Build the graph
graph = StateGraph(State)

graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("reviewer", reviewer)

graph.add_edge(START, "researcher")
graph.add_edge("researcher", "writer")
graph.add_edge("writer", "reviewer")
graph.add_edge("reviewer", END)

app = graph.compile()

# Run
result = app.invoke({
    "topic": "tidal energy",
    "answer": ""
})

print(result["answer"])