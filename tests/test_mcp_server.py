"""The MCP server, end to end through an in-memory MCP client (initialize, tools/list,
tools/call) — the same JSON-RPC a real client sends over stdio."""

from __future__ import annotations

import asyncio
import json

from mcp import Client

import agent
from mcp_server import mcp


def call(coro_fn):
    """Connect a client to the server, run `coro_fn(client)`, return its result."""

    async def main():
        async with Client(mcp) as client:
            return await coro_fn(client)

    return asyncio.run(main())


def text(result) -> str:
    return "".join(block.text for block in result.content)


def test_lists_the_agent_tools_with_their_schemas():
    tools = call(lambda client: client.list_tools()).tools

    assert {t.name for t in tools} == {t.name for t in agent.TOOLS}
    by_name = {t.name: t for t in tools}
    assert by_name["retrieve_spec"].input_schema["required"] == ["query"]
    assert "Validate a SONATA" in by_name["validate_config"].description


def test_validate_config_rejects_bad_json():
    result = call(lambda client: client.call_tool("validate_config", {"config_json": "{"}))

    assert text(result).startswith("JSON parse error")


def test_get_report_types_returns_libsonata_types():
    result = call(lambda client: client.call_tool("get_report_types", {}))

    assert "compartment" in json.loads(text(result))


def test_retrieve_spec_goes_through_rag(monkeypatch):
    import rag

    monkeypatch.setattr(rag, "retrieve", lambda query: f"spec about {query}")

    result = call(lambda client: client.call_tool("retrieve_spec", {"query": "tstop"}))

    assert text(result) == "spec about tstop"
