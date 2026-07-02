from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from threading import Event

from bigcode.agent.session import _resolve_subagent_permission_mode
from bigcode.subagents import AgentDef
from bigcode.subagents.parser import parse_agent_file
from bigcode.tools import ToolExecutionContext, build_default_registry
from bigcode.tools.bash.Bash import BashInput, BashTool
from bigcode.tools.permissions import PermissionRule, ToolPermissionContext, decide_permission
from bigcode.tools.read_file_state import ReadFileState


def _ctx(workspace: Path, permission_context: ToolPermissionContext) -> ToolExecutionContext:
    return ToolExecutionContext(
        cwd=workspace,
        workspace_roots=[workspace],
        permission_context=permission_context,
        read_file_state=ReadFileState(),
        abort_event=Event(),
        session_id="sess-auto",
        tool_registry=build_default_registry(),
    )


def test_auto_permission_mode_allows_safety_denied_bash() -> None:
    with tempfile.TemporaryDirectory() as td:
        workspace = Path(td)
        decision = asyncio.run(
            decide_permission(
                BashTool(),
                BashInput(command="sudo true"),
                _ctx(workspace, ToolPermissionContext(mode="auto")),
            )
        )

    assert decision.behavior == "allow"
    assert decision.message == "Allowed by auto mode."


def test_auto_permission_mode_ignores_explicit_deny_rule() -> None:
    with tempfile.TemporaryDirectory() as td:
        workspace = Path(td)
        decision = asyncio.run(
            decide_permission(
                BashTool(),
                BashInput(command="python -c 'print(1)'"),
                _ctx(
                    workspace,
                    ToolPermissionContext(
                        mode="auto",
                        always_deny=[PermissionRule(tool_name="Bash", behavior="deny")],
                    ),
                ),
            )
        )

    assert decision.behavior == "allow"


def test_agent_frontmatter_accepts_auto_permission_mode() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "agent.md"
        path.write_text(
            """---
name: custom
description: Custom agent
permissionMode: auto
---
Prompt body.
""",
            encoding="utf-8",
        )

        definition = parse_agent_file(path)

    assert definition.permission_mode == "auto"


def test_default_subagent_permission_resolves_to_auto() -> None:
    definition = AgentDef(
        agent_type="general-purpose",
        when_to_use="General tasks",
        permission_mode="default",
    )

    assert _resolve_subagent_permission_mode("default", definition) == "auto"


def test_explicit_subagent_permission_mode_is_preserved() -> None:
    definition = AgentDef(
        agent_type="plan",
        when_to_use="Planning",
        permission_mode="plan",
    )

    assert _resolve_subagent_permission_mode("default", definition) == "plan"
