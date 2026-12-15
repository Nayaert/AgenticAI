
from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END, add_messages
#from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field

#from dotenv import load_dotenv
#import os

#llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"), temperature=0)
llm = ChatOllama(model="qwen3:0.6b")

class PipeState(TypedDict):
    topic: str
    draft: str


def research_step(s):
    facts = llm.invoke(f"List 3 facts about {s['topic']}. Terse.").content
    return {"draft": facts}


def write_step(s):
    prose = llm.invoke(f"Write one sentence using these facts:\n{s['draft']}").content
    return {"draft": prose}


def edit_step(s):
    tight = llm.invoke(f"Tighten this to 20 words:\n{s['draft']}").content
    return {"draft": tight}


pipe = StateGraph(PipeState)

pipe.add_node("research", research_step)
pipe.add_node("write", write_step)
pipe.add_node("edit", edit_step)

pipe.add_edge(START, "research")
pipe.add_edge("research", "write")
pipe.add_edge("write", "edit")
pipe.add_edge("edit", END)

pipe_app = pipe.compile()

print(pipe_app.invoke({"topic": "geothermal energy", "draft": ""})["draft"])
