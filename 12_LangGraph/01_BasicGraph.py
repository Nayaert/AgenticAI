from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from dotenv import load_dotenv


load_dotenv()


# Basic state
class SimpleState(TypedDict):
    input: str
    output: str
    step: int


def demo_simple_graph():
    # Define node functions
    def process(state: SimpleState) -> dict:
        # Simple processing logic, for demo purposes
        return {"output": state["input"].upper(), "step": state["step"] + 1}

    # Create graph
    graph = StateGraph(SimpleState)

    # Add nodes
    graph.add_node("process", process)

    # Add edges
    graph.add_edge(START, "process")
    graph.add_edge("process", END)

    # Execute graph/compile
    app = graph.compile()

    # Run app
    result = app.invoke({"input": "hello", "output": "", "step": 0})

    print("simple graph result:", result)
    print(
        f"Input: {result['input']}, Output: {result['output']}, Step: {result['step']}"
    )


if __name__ == "__main__":
    demo_simple_graph()