
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
#from langchain_openai import ChatOpenAI

#from dotenv import load_dotenv
#import os 

#llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"), temperature=0)
llm = ChatOllama(model="qwen3:0.6b")

# Define shared state
class State(TypedDict):
    topic: str
    analysis: str
    research: str
    draft: str
    final_answer: str


# Agent 1: Analyst
def analyst(state: State):
    response = llm.invoke(
        f"Analyze the following topic and identify key market trends: "
        f"{state['topic']}"
    )
    return {"analysis": response.content}


# Agent 2: Researcher
def researcher(state: State):
    response = llm.invoke(
        f"Research the following topic and provide important insights: "
        f"{state['topic']}"
    )
    return {"research": response.content}


# Agent 3: Writer
def writer(state: State):
    response = llm.invoke(
        f"Write a clear overview of the following topic: "
        f"{state['topic']}"
    )
    return {"draft": response.content}


# Combine all agent outputs
def synthesize(state: State):
    response = llm.invoke(
        f"""
        Combine the following three outputs into one comprehensive report.

        Topic: {state['topic']}

        Analyst findings:
        {state['analysis']}

        Research findings:
        {state['research']}

        Writer's draft:
        {state['draft']}

        Produce a clear, well-organized final report.
        """
    )
    return {"final_answer": response.content}


# Build the parallel graph
graph = StateGraph(State)

graph.add_node("analyst", analyst)
graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("synthesize", synthesize)

# Start all three agents in parallel
graph.add_edge(START, "analyst")
graph.add_edge(START, "researcher")
graph.add_edge(START, "writer")

# Wait for all three agents to finish
graph.add_edge(
    ["analyst", "researcher", "writer"],
    "synthesize"
)

graph.add_edge("synthesize", END)

# Compile the graph
app = graph.compile()

# Execute
result = app.invoke({
    "topic": "Electric Vehicles (EV)",
    "analysis": "",
    "research": "",
    "draft": "",
    "final_answer": ""
})

print(result["final_answer"])
