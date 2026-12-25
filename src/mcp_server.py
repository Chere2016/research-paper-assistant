"""The paper tools as an MCP server, so other AI apps (desktop chat apps, IDE assistants, other agents) can use them.

MCP (Model Context Protocol) is a standard way for an AI app to find and call tools in another program.
The client starts this file and talks to it over stdin/stdout.

  uv run python -m src.mcp_server      (normally started by an MCP client, not by hand)
"""

import atexit
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # no download bars in the client's log
os.environ.setdefault("TQDM_DISABLE", "1")

from mcp.server.mcpserver import MCPServer

from src import tools

server = MCPServer(
    name="paper-assistant",
    instructions="Search and read about 100 open-licence arXiv papers on RAG, LLM agents and LLM evaluation.",
    log_level="WARNING",
)


@server.tool(description=tools.TOOLS["search_papers"].description)
def search_papers(query: str, paper: str | None = None) -> str:
    return tools.run_tool("search_papers", {"query": query, "paper": paper})


@server.tool(description=tools.TOOLS["find_papers"].description)
def find_papers(query: str) -> str:
    return tools.run_tool("find_papers", {"query": query})


@server.tool(description=tools.TOOLS["paper_info"].description)
def paper_info(paper: str) -> str:
    return tools.run_tool("paper_info", {"paper": paper})


@server.tool(description=tools.TOOLS["read_section"].description)
def read_section(paper: str, section: str) -> str:
    return tools.run_tool("read_section", {"paper": paper, "section": section})


@server.tool(description=tools.TOOLS["search_arxiv"].description)
def search_arxiv(query: str) -> str:
    return tools.run_tool("search_arxiv", {"query": query})


if __name__ == "__main__":
    atexit.register(tools.close)  # close the search index cleanly when the client stops the server
    server.run()  # stdio transport by default
