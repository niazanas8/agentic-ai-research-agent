from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Math Server")

@mcp.tool()
async def add_numbers(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@mcp.tool()
async def subtract_numbers(a: int, b: int) -> int:
    """Subtract two numbers."""
    return a - b

@mcp.tool()
async def multiply_numbers(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

@mcp.tool()
async def divide_numbers(a: int, b: int) -> float:
    """Divide two numbers."""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b

if __name__ == "__main__":
    mcp.run(transport="stdio")