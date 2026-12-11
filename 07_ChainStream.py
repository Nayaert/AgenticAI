from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = ChatPromptTemplate.from_template(
    "Write a one sentence fun fact about {topic}."
)
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
parser = StrOutputParser()

# Connect the three steps: prompt, then model, then parser
chain = prompt | model | parser

# Run the whole chain with one call
for token in chain.stream({"topic": "RAG"}): 
    print(token, end="", flush=True)
