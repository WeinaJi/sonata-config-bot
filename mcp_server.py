"""
MCP server — exposes the agent's tools to any MCP client (Claude Desktop, Claude Code, Cursor).

The client brings its own LLM; this server only supplies the SONATA knowledge and the
validator. The tools are the same functions the LangGraph agent uses (agent.TOOLS), so
both stay in sync.

Runs over stdio: the client starts it as a subprocess and talks JSON-RPC over
stdin/stdout. Nothing may print to stdout; logs go to stderr.

    python mcp_server.py
    claude mcp add sonata -- /path/to/python /path/to/mcp_server.py
"""

from __future__ import annotations

import logging

from mcp.server.mcpserver import MCPServer

from agent import TOOLS

mcp = MCPServer(
    "sonata-config",
    instructions=(
        "Tools for writing SONATA simulation_config.json files: search the SONATA spec, "
        "list valid input modules, report types and connection-override fields, and "
        "validate a config before returning it."
    ),
)

# Register each LangChain tool's plain function under the same name and description
for lc_tool in TOOLS:
    mcp.add_tool(lc_tool.func, name=lc_tool.name, description=lc_tool.description)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)  # basicConfig logs to stderr, not stdout
    mcp.run()  # stdio transport
