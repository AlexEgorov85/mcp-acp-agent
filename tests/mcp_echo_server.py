from mcp.server.fastmcp import FastMCP

server = FastMCP("echo")


@server.tool()
def echo(text: str) -> str:
    """Return the provided text."""
    return f"echo:{text}"


server.run(transport="stdio")
