from mcp.server.fastmcp import FastMCP
from mcp.client import stdio

mcp = FastMCP("Weather Server")

@mcp.tool()
def weather(city: str) -> str:
    """Get weather information for a city."""
    return f"The weather in {city} is sunny and 30°C."

if __name__ == "__main__":
    mcp.run(transport="stdio")
