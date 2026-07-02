from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace

from bigcode.context.messages import AssistantMessage, SystemPromptSnapshotMessage, ToolUseBlock, UserMessage
from bigcode.agent.session import AgentSession
from bigcode.subagents.definitions import AgentDefinition, AgentDefinitionError, AgentDefinitionLoader, parse_agent_definition
from bigcode.subagents.fork import FORK_BOILERPLATE_TAG, ForkError, build_forked_messages
from bigcode.subagents.tool_filter import resolve_agent_tools
from bigcode.subagents.tasks import AgentTaskState
from bigcode.tools import ToolExecutionContext, ToolRunner, ToolUse, build_default_registry
from bigcode.tools.bash.Bash import BashInput, BashTool
from bigcode.tools.permissions import ToolPermissionContext
from bigcode.tools.read_file_state import ReadFileState
from bigcode.tools.subagents.Agent import AgentTool, AgentToolInput, _build_teammate_fork_messages
from bigcode.tools.write.Write import WriteTool, WriteInput


class SubAgentSystemTests(unittest.TestCase):
    def test_parse_agent_definition_validates_frontmatter(self) -> None:
        definition = parse_agent_definition(
            """---
name: custom
description: Custom agent
tools: [Read, Grep]
disallowedTools: [Write]
model: haiku
permissionMode: dontAsk
maxTurns: 7
background: true
---
Prompt body.
"""
        )

        self.assertEqual(definition.name, "custom")
        self.assertEqual(definition.tools, ["Read", "Grep"])
        self.assertEqual(definition.disallowed_tools, ["Write"])
        self.assertEqual(definition.permission_mode, "dontAsk")
        self.assertEqual(definition.max_turns, 7)
        self.assertTrue(definition.background)

        with self.assertRaises(AgentDefinitionError):
            parse_agent_definition("---\nname: bad\nmaxTurns: 0\n---\nBody")

    def test_loader_project_definition_overrides_user_definition(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home_agents = Path(td) / "home" / "agents"
            project_agents = Path(td) / "repo" / ".bigcode" / "agents"
            home_agents.mkdir(parents=True)
            project_agents.mkdir(parents=True)
            (home_agents / "Explore.md").write_text(
                """---
name: Explore
description: User definition
---
User prompt.
""",
                encoding="utf-8",
            )
            (project_agents / "Explore.md").write_text(
                """---
name: Explore
description: Project override
---
Project prompt.
""",
                encoding="utf-8",
            )

            loader = AgentDefinitionLoader([project_agents, home_agents])
            agents = loader.load_all()

        self.assertEqual(agents["Explore"].description, "Project override")
        self.assertIs(agents["explorer"], agents["Explore"])

    def test_runtime_config_seeds_default_agent_definitions_to_home(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            home = Path(td) / "home"
            root.mkdir()
            cfg = root / ".bigcode"
            cfg.mkdir()
            (cfg / "models.json").write_text(
                """
                {
                  "default_model": "local:test",
                  "providers": {
                    "local": {
                      "protocol": "anthropic",
                      "base_url": "https://api.example.test/v1",
                      "models": {"test": {"id": "test-model", "context_window": 128000}}
                    }
                  }
                }
                """,
                encoding="utf-8",
            )
            from bigcode.config import load_runtime_config

            config = load_runtime_config(root, env={"BIGCODE_HOME": str(home)})
            loader = AgentDefinitionLoader(config.agent_roots)
            agents = loader.load_all()

            self.assertTrue((home / "agents" / "Explore.md").is_file())
            self.assertIn("Explore", agents)
            self.assertIn("general-purpose", agents)

    def test_fork_messages_close_pending_tool_uses_and_prevent_nesting(self) -> None:
        messages = [
            SystemPromptSnapshotMessage("system"),
            UserMessage("hello"),
            AssistantMessage([ToolUseBlock(id="toolu_1", name="Read", input={"file_path": "x.py"})]),
        ]

        forked = build_forked_messages(messages, "finish task")

        self.assertEqual(len(forked), 5)
        self.assertEqual(forked[-2].content[0].tool_use_id, "toolu_1")  # type: ignore[attr-defined]
        self.assertIn(FORK_BOILERPLATE_TAG, forked[-1].content[0].text)  # type: ignore[attr-defined]

        with self.assertRaises(ForkError):
            build_forked_messages(forked, "nested")

    def test_tool_filter_removes_recursive_and_background_tools(self) -> None:
        registry = build_default_registry()
        definition = AgentDefinition(
            name="worker",
            description="Worker",
            system_prompt="",
            disallowed_tools=["Write"],
        )

        filtered = resolve_agent_tools(registry, definition, is_background=True)
        names = {tool.name for tool in filtered.list_tools()}

        self.assertNotIn("Agent", names)
        self.assertNotIn("AskUserQuestion", names)
        self.assertNotIn("TaskStop", names)
        self.assertNotIn("Write", names)
        self.assertIn("Read", names)

    def test_teammate_fork_messages_drop_pending_tool_uses_without_interrupted_stub(self) -> None:
        messages = [
            SystemPromptSnapshotMessage("system"),
            UserMessage("hello"),
            AssistantMessage([ToolUseBlock(id="toolu_1", name="Agent", input={"prompt": "x"})]),
        ]

        forked = _build_teammate_fork_messages(messages, "finish task")

        serialized = [str(getattr(block, "content", "")) for message in forked if isinstance(message, UserMessage) for block in message.content]
        self.assertFalse(any("interrupted" in item for item in serialized))
        self.assertFalse(any(getattr(message, "origin", "") == "fork" for message in forked if isinstance(message, UserMessage) and message.is_meta))

    def test_agent_tool_launches_fork_in_background(self) -> None:
        session = FakeAgentSession()
        ctx = _tool_context(session)

        result = asyncio.run(
            AgentTool().call(
                AgentToolInput(prompt="do it", description="Do it"),
                ctx,
            )
        )

        self.assertEqual(result.data["status"], "async_launched")
        self.assertEqual(result.data["agent_type"], "fork")
        self.assertIsNotNone(session.started_initial_messages)
        assert session.started_initial_messages is not None
        self.assertIn(FORK_BOILERPLATE_TAG, session.started_initial_messages[-1].content[0].text)  # type: ignore[attr-defined]

    def test_dontask_allows_ordinary_workspace_write_without_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td) / "workspace"
            workspace.mkdir()
            target = workspace / "note.txt"
            registry = build_default_registry()

            dontask_ctx = ToolExecutionContext(
                cwd=workspace,
                workspace_roots=[workspace],
                permission_context=ToolPermissionContext(mode="dontAsk"),
                read_file_state=ReadFileState(),
                abort_event=Event(),
                session_id="sess-dontask",
                tool_registry=registry,
            )
            dontask_result = asyncio.run(
                ToolRunner(registry).run_one(
                    ToolUse("toolu_1", "Write", {"file_path": str(target), "content": "x"}),
                    dontask_ctx,
                )
            )
            self.assertFalse(dontask_result.is_error)
            self.assertEqual(target.read_text(encoding="utf-8"), "x")

            bypass_target = workspace / "note-bypass.txt"
            bypass_ctx = ToolExecutionContext(
                cwd=workspace,
                workspace_roots=[workspace],
                permission_context=ToolPermissionContext(mode="bypassPermissions"),
                read_file_state=ReadFileState(),
                abort_event=Event(),
                session_id="sess-bypass",
                tool_registry=registry,
            )
            bypass_result = asyncio.run(
                ToolRunner(registry).run_one(
                    ToolUse("toolu_2", "Write", {"file_path": str(bypass_target), "content": "ok"}),
                    bypass_ctx,
                )
            )
            self.assertFalse(bypass_result.is_error)
            self.assertEqual(bypass_target.read_text(encoding="utf-8"), "ok")

    def test_dontask_still_denies_unrelaxable_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td) / "workspace"
            workspace.mkdir()
            outside = Path(td) / "outside.txt"
            registry = build_default_registry()

            dontask_ctx = ToolExecutionContext(
                cwd=workspace,
                workspace_roots=[workspace],
                permission_context=ToolPermissionContext(mode="dontAsk"),
                read_file_state=ReadFileState(),
                abort_event=Event(),
                session_id="sess-dontask",
                tool_registry=registry,
            )

            write_result = asyncio.run(
                ToolRunner(registry).run_one(
                    ToolUse("toolu_3", "Write", {"file_path": str(outside), "content": "x"}),
                    dontask_ctx,
                )
            )
            self.assertTrue(write_result.is_error)
            self.assertIn("outside workspace", write_result.error_message)
            self.assertFalse(outside.exists())

            bash_result = asyncio.run(
                ToolRunner(registry).run_one(
                    ToolUse("toolu_4", "Bash", {"command": "python3 -c \"print('hi')\"", "timeout": 5}),
                    dontask_ctx,
                )
            )
            self.assertTrue(bash_result.is_error)
            self.assertIn("permission denied", bash_result.error_message)

    def test_agent_tool_uses_loaded_definition_for_sync_run(self) -> None:
        session = FakeAgentSession()
        ctx = _tool_context(session)

        result = asyncio.run(
            AgentTool().call(
                AgentToolInput(prompt="inspect", description="Inspect", subagent_type="Explore"),
                ctx,
            )
        )

        self.assertEqual(result.data["status"], "completed")
        self.assertEqual(session.ran_definition, "Explore")

    def test_completed_background_task_notification_is_injected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            home = Path(td) / "home"
            root.mkdir()
            cfg = root / ".bigcode"
            cfg.mkdir()
            (cfg / "models.json").write_text(
                """
                {
                  "default_model": "local:test",
                  "providers": {
                    "local": {
                      "protocol": "anthropic",
                      "base_url": "https://api.example.test/v1",
                      "models": {"test": {"id": "test-model", "context_window": 128000}}
                    }
                  }
                }
                """,
                encoding="utf-8",
            )
            from bigcode.config import load_runtime_config

            config = load_runtime_config(root, env={"BIGCODE_HOME": str(home)})
            session = AgentSession(config, session_id="sess_notify", non_interactive=True)
            state = session.agent_task_store.create(
                agent_id="agent_1",
                agent_type="Explore",
                description="Explore task",
                prompt="prompt",
                parent_session_id=session.session_id,
            )
            state.status = "completed"
            state.started_at = 1.0
            state.completed_at = 2.5
            state.total_tool_use_count = 3
            state.total_tokens = 42
            session.agent_task_store.write_output(state.agent_id, "done")
            session.agent_task_store.write_state(state)
            session._completed_subagent_notifications.put_nowait(state.agent_id)

            session._inject_completed_subagent_notifications()

            self.assertIsInstance(session.messages[-1], UserMessage)
            self.assertEqual(session.messages[-1].origin, "task-notification")
            self.assertIn("<task-notification>", session.messages[-1].content[0].text)  # type: ignore[attr-defined]
            self.assertIn("done", session.messages[-1].content[0].text)  # type: ignore[attr-defined]


class FakeLoader:
    def __init__(self) -> None:
        self.definitions = {
            "Explore": AgentDefinition(
                name="Explore",
                description="Explorer",
                system_prompt="Explore prompt",
                permission_mode="plan",
            )
        }

    def get(self, name: str) -> AgentDefinition | None:
        return self.definitions.get(name)

    def list_agents(self) -> list[AgentDefinition]:
        return list(self.definitions.values())


class FakeAgentSession:
    def __init__(self) -> None:
        self.messages = [SystemPromptSnapshotMessage("system"), UserMessage("context")]
        self.agent_definition_loader = FakeLoader()
        self.started_initial_messages = None
        self.ran_definition = None

    def start_background_subagent(self, definition, prompt, *, description, model_ref=None, initial_messages=None):
        self.started_initial_messages = initial_messages
        return AgentTaskState(
            agent_id="agent_1",
            agent_type=definition.name,
            description=description,
            prompt=prompt,
            output_file="/tmp/out.txt",
        )

    async def run_subagent(self, definition, prompt, *, model_ref=None):
        self.ran_definition = definition.name
        return SimpleNamespace(
            agent_id="agent_2",
            agent_type=definition.name,
            content="done",
            total_tool_use_count=0,
            total_duration_ms=1,
            total_tokens=0,
            stop_reason="end_turn",
        )


def _tool_context(session: FakeAgentSession) -> ToolExecutionContext:
    return ToolExecutionContext(
        cwd=Path.cwd(),
        workspace_roots=[Path.cwd()],
        permission_context=ToolPermissionContext(mode="default"),
        read_file_state=ReadFileState(),
        abort_event=Event(),
        session_id="sess",
        agent_session=session,
    )


if __name__ == "__main__":
    unittest.main()
