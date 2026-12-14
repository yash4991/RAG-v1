"""
Langsmith Setup and Observability
Production monitoring for Langsmith/LangGraph
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable
from dotenv import load_dotenv

load_dotenv()

# Set Langsmith environment variable
os.environ["LANGSMITH_TRACING"] = "true"


@traceable(name="demo_basic_tracing")
def demo_basic_tracing():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    response = llm.invoke("Hello, how are you?")
    print(response.content)

demo_basic_tracing()