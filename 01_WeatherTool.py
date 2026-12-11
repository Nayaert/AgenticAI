from dotenv import load_dotenv
from agents import Agent, Runner, function_tool
import asyncio
import os
import requests

load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

MODEL = "gpt-4o-mini"

weather_key = os.getenv("OPENWEATHERMAP_API_KEY")

@function_tool
def get_weather(city: str) -> str:
    complete_url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={weather_key}&units=metric"
    response = requests.get(complete_url)
    weather_data = response.json()
    return weather_data

weather_agent = Agent(
    name="Weather Agent",
    instructions="Answer weather questions using the get_weather tool.",
    tools=[get_weather],
    model=MODEL
)

async def main():
    result = await Runner.run(weather_agent, "What is the weather in Delhi?")
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())