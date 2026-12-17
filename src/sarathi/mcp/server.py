"""MCP server - exposes the Sarathi AI tool registry to MCP-capable AI clients (internal PCMC
copilots, operator assistants, ICCC analytics agents) over stdio.

Security posture: only *read-only, non-personal* tools are exposed (status lookups by ID,
knowledge search, facility/office info). Citizen-scoped tools (register grievance, "my"
complaints, payment links, handoff) act for a specific citizen, require an authenticated
citizen conversation, and are deliberately NOT published over MCP.

Run:  python -m sarathi.mcp.server
"""

from __future__ import annotations

import sys

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from sarathi import __version__
from sarathi.agents.tools import ToolContext, tool_result_text
from sarathi.container import Container
from sarathi.core.logging import configure_logging


def build_server(container: Container) -> Server:
    specs = {s.name: s for s in container.tools.specs(include_citizen_scoped=False)}

    async def on_list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=s.name, description=s.description, input_schema=s.parameters) for s in specs.values()])

    async def on_call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        if params.name not in specs:
            return types.CallToolResult(content=[types.TextContent(type="text", text="unknown or restricted tool")],
                                        is_error=True)
        result = await container.tools.call(params.name, ToolContext(citizen_ref="mcp-client"),
                                            dict(params.arguments or {}))
        return types.CallToolResult(content=[types.TextContent(type="text", text=tool_result_text(result))],
                                    structured_content=result, is_error="error" in result)

    return Server("pcmc-sarathi-ai", version=__version__,
                  instructions="Read-only PCMC civic service tools: knowledge search, application / complaint "
                               "status, dues lookup, facilities and office information.",
                  on_list_tools=on_list_tools, on_call_tool=on_call_tool)


async def _serve() -> None:
    configure_logging("WARNING", stream=sys.stderr)  # stdout carries MCP protocol frames
    container = Container()
    await container.startup()
    server = build_server(container)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    anyio.run(_serve)


if __name__ == "__main__":
    main()
