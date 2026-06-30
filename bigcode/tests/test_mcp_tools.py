from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from threading import Event

from bigcode.config.models import McpServerConfig
from bigcode.mcp.client import McpCapability, McpClientManager
from bigcode.tools.mcp import register_mcp_tools_from_capabilities
from bigcode.tools.read_file_state import ReadFileState
from bigcode.tools.registry import build_default_registry
from bigcode.tools.runner import ToolRunner, ToolUse
from bigcode.tools.base import ToolExecutionContext
from bigcode.tools.permissions import ToolPermissionContext
from bigcode.tools.tool_search.Tool_Search import ToolSearchInput, ToolSearchTool


class McpToolTests(unittest.TestCase):
    def test_default_registry_exposes_only_mcp_overview_tool(self) -> None:
        registry = build_default_registry()

        self.assertIsNotNone(registry.get("McpTool"))
        for name in ["ExternalResourceList", "ExternalResourceRead", "ExternalPromptList", "ExternalPromptGet"]:
            self.assertIsNone(registry.get(name))

    def test_undiscovered_mcp_tool_cannot_be_called_by_guessed_name(self) -> None:
        registry = build_default_registry()
        register_mcp_tools_from_capabilities(registry, [_capability()])
        with tempfile.TemporaryDirectory() as td:
            ctx = _tool_context(registry, Path(td))
            tool_name = "mcp__bing-search__search"

            result = asyncio.run(ToolRunner(registry).run_one(ToolUse("toolu_1", tool_name, {"query": "test"}), ctx))

            self.assertTrue(result.is_error)
            self.assertIn("Load deferred tools with Tool_Search", result.error_message)
            self.assertEqual(ctx.mcp_manager.calls, [])

    def test_tool_search_discovers_mcp_tool_before_calling(self) -> None:
        registry = build_default_registry()
        register_mcp_tools_from_capabilities(registry, [_capability()])
        with tempfile.TemporaryDirectory() as td:
            ctx = _tool_context(registry, Path(td))
            search = ToolSearchTool()

            search_result = asyncio.run(search.call(ToolSearchInput(query="bing search"), ctx))
            self.assertEqual(search_result.data["discovered"], ["mcp__bing-search__search"])

            result = asyncio.run(
                ToolRunner(registry).run_one(
                    ToolUse("toolu_1", "mcp__bing-search__search", {"query": "广东高考"}),
                    ctx,
                )
            )

            self.assertFalse(result.is_error)
            self.assertEqual(result.output.data["ok"], True)
            self.assertEqual(ctx.mcp_manager.calls, [("bing-search", "search", {"query": "广东高考"})])


def _capability() -> McpCapability:
    return McpCapability(
        kind="tool",
        server="bing-search",
        name="search",
        description="Search the web with Bing.",
        schema={"type": "object", "properties": {"query": {"type": "string"}}},
        search_hint="bing web search",
    )


class FakeMcpManager(McpClientManager):
    def __init__(self) -> None:
        super().__init__({"bing-search": McpServerConfig("bing-search", {"transport": "stdio", "description": "Bing web search"})})
        self.calls: list[tuple[str, str, dict]] = []

    async def call_tool(self, server_name: str, tool_name: str, arguments: dict) -> dict:
        self.calls.append((server_name, tool_name, arguments))
        return {"ok": True}


def _tool_context(registry, root: Path) -> ToolExecutionContext:
    ctx = ToolExecutionContext(
        cwd=root,
        workspace_roots=[root],
        permission_context=ToolPermissionContext(mode="default"),
        read_file_state=ReadFileState(),
        abort_event=Event(),
        session_id="sess",
        is_non_interactive_session=False,
        mcp_manager=FakeMcpManager(),
        tool_registry=registry,
        approval_callback=_approve_all,
    )
    return ctx


async def _approve_all(_: str) -> bool:
    return True


if __name__ == "__main__":
    unittest.main()
