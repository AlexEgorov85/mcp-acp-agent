from mcp.server.fastmcp import Context, FastMCP

server = FastMCP("echo")


@server.tool()
def echo(text: str) -> str:
    """Return the provided text."""
    return f"echo:{text}"


@server.tool()
def add(a: int, b: int) -> dict[str, int]:
    """Return a structured sum."""
    return {"sum": a + b}


@server.tool()
async def progress(ctx: Context) -> str:
    """Report progress and return a result."""
    await ctx.report_progress(1, 2, "half")
    await ctx.report_progress(2, 2, "done")
    return "done"


@server.tool()
def add_dynamic() -> str:
    """Add a new tool to the server."""
    def dynamic_tool() -> str:
        return "dynamic"

    server.add_tool(dynamic_tool, name="dynamic_tool")
    return "added"


server.run(transport="stdio")
