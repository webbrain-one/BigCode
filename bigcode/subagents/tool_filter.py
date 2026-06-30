"""Tool filtering rules for SubAgents."""
from __future__ import annotations

from bigcode.subagents.definitions import AgentDefinition
from bigcode.tools import ToolRegistry
from bigcode.tools.base import BaseTool


ALL_AGENT_DISALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "Agent",
        "AskUserQuestion",
        "EnterPlanMode",
        "ExitPlanMode",
        "TaskStop",
    }
)

CUSTOM_AGENT_DISALLOWED_TOOLS: frozenset[str] = ALL_AGENT_DISALLOWED_TOOLS

ASYNC_AGENT_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "Read",
        "Edit",
        "Write",
        "Glob",
        "Grep",
        "Bash",
        "WebFetch",
        "WebSearch",
        "SkillLoad",
        "SkillResourceRead",
        "McpTool",
        "Tool_Search",
    }
)


def resolve_agent_tools(parent: ToolRegistry, definition: AgentDefinition, *, is_background: bool = False) -> ToolRegistry:
    """Apply global, async, and definition-level SubAgent tool filters."""
    tools = {tool.name: tool for tool in parent.list_tools()}

    for name in ALL_AGENT_DISALLOWED_TOOLS:
        tools.pop(name, None)

    if definition.source in {"project", "user", "plugin"}:
        for name in CUSTOM_AGENT_DISALLOWED_TOOLS:
            tools.pop(name, None)

    if is_background:
        tools = {name: tool for name, tool in tools.items() if name in ASYNC_AGENT_ALLOWED_TOOLS or getattr(tool, "is_mcp", False)}

    for name in definition.disallowed_tools or []:
        tool = _get_by_name_or_alias(tools, name)
        if tool is not None:
            tools.pop(tool.name, None)

    if definition.tools is not None:
        allowed = set(definition.tools)
        tools = {
            name: tool
            for name, tool in tools.items()
            if name in allowed or allowed.intersection(set(tool.aliases)) or getattr(tool, "is_mcp", False)
        }

    child = ToolRegistry()
    for tool in tools.values():
        child.register(tool)
    child.inherit_discoveries_from(parent)
    return child


def _get_by_name_or_alias(tools: dict[str, BaseTool], name: str) -> BaseTool | None:
    for tool in tools.values():
        aliases = set(getattr(tool, "aliases", ()))
        if getattr(tool, "name", None) == name or name in aliases:
            return tool
    return None
