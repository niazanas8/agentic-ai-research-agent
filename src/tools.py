from langchain_core.tools import tool
from .rag import retrieve

@tool
def add_numbers(a: float, b: float) -> float:
    """Adds two numbers together."""
    return a + b

@tool
def weather(city: str) -> str:
    """Get weather information for a city."""
    return f"The weather in {city} is sunny and 30°C."

@tool
def document_search(query: str) -> str:
    """Retrieves relevant documents for a given query."""
    return retrieve(query)
    

