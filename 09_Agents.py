from dotenv import load_dotenv
from datetime import date
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()


@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b


@tool
def get_today() -> str:
    """Return today's date in YYYY-MM-DD format."""
    return date.today().isoformat()


@tool
def get_capital(country: str) -> str:
    """Return the capital city of a given country."""
    capitals = {
        "france": "Paris",
        "japan": "Tokyo",
        "india": "New Delhi",
    }
    return capitals.get(country.lower(), "Unknown")


model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Build the agent with the model and its tools
agent = create_agent(
    model=model,
    tools=[add, get_today, get_capital]
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "what is 25 plus 17, and what is the capital of Japan and what is today's date"}
    ]
})

print(result["messages"][-1].content)