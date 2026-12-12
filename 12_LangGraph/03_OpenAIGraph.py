from typing import TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph


load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")


class JokeState(TypedDict):
    question: str
    answer: str


def ask_llm(state: JokeState) -> dict:
    response = llm.invoke(state["question"])
    return {
        "answer": response.content
    }


graph = StateGraph(JokeState)

graph.add_node("ask_llm", ask_llm)

graph.add_edge(START, "ask_llm")
graph.add_edge("ask_llm", END)

app = graph.compile()


if __name__ == "__main__":
    result = app.invoke({"question": "Tell me a joke."})
    print(result["answer"])