from agents import Agent, Runner, WebSearchTool
from dotenv import load_dotenv

import os
import asyncio

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

MODEL = "gpt-4o-mini"

weather_agent = Agent(
    name="Weather Agent",
    instructions="Answer weather questions using the WebSearchTool tool.",
    tools=[WebSearchTool()],
    model=MODEL,
)

async def main():
    result = await Runner.run(weather_agent, "what is the weather in Delhi?")
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())