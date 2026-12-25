"""An MCP client: starts the paper server as a background program, lists its tools and calls three of them.

This is what an AI app (a desktop chat app, an IDE assistant) does behind the scenes when you connect it
to an MCP server. Run it with:  uv run python -m src.mcp_client_demo
"""

import asyncio
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from src.papers import LAB


def first_lines(text, n=4):
    """The first n lines of a tool result, so the demo output stays short."""
    lines = text.splitlines()
    return "\n    ".join(lines[:n]) + ("\n    ..." if len(lines) > n else "")


async def main():
    # start "python -m src.mcp_server" in the project folder and talk to it over stdin/stdout
    server = StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"], cwd=str(LAB))
    async with Client(server, read_timeout_seconds=180) as client:  # the first search loads the models
        listing = await client.list_tools()
        print("Tools offered by the server:")
        for tool in listing.tools:
            print(f"  {tool.name}{list(tool.input_schema['properties'])}: {tool.description}")

        calls = [
            ("find_papers", {"query": "evaluation of retrieval augmented generation"}),
            ("paper_info", {"paper": "2309.15217"}),
            ("search_papers", {"query": "How is faithfulness measured?", "paper": "2309.15217"}),
        ]
        for name, arguments in calls:
            result = await client.call_tool(name, arguments)
            print(f"\n{name}({arguments}) ->\n    {first_lines(result.content[0].text)}")


if __name__ == "__main__":
    asyncio.run(main())
