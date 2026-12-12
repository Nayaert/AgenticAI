from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, Annotated
from operator import add
from dotenv import load_dotenv


load_dotenv()


class AccumulatingState(TypedDict):
    messages: Annotated[list[str], add]
    count: Annotated[int, add]


def demo_accumulating_state():
    def step_one(state: AccumulatingState) -> dict:
        return {"messages": ["Step 1 executed"], "count": 1}

    def step_two(state: AccumulatingState) -> dict:
        return {"messages": ["Step 2 executed"], "count": 1}

    graph = StateGraph(AccumulatingState)
    
    graph.add_node("step_one", step_one)
    graph.add_node("step_two", step_two)
    
    graph.add_edge(START, "step_one")
    graph.add_edge("step_one", "step_two")
    graph.add_edge("step_two", END)

    app = graph.compile()

    result = app.invoke({})

    print("\nAccumulating State Result:")
    print(f"  Messages: {result['messages']}")
    print(f"  Count: {result['count']}")


if __name__ == "__main__":
    demo_accumulating_state()