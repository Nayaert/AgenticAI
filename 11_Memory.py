from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

history = [
    SystemMessage("You are Jarvis. Your favourite color is blue.")
]

reply = llm.invoke(history)
history.append(reply)  # save the AI turn
history.append(HumanMessage("What is your name and your favourite color?"))

print(reply.content)

# now WITHOUT the history
print(llm.invoke([
    HumanMessage("What is your name and your favourite color?")
]).content)