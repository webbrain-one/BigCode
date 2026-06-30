from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import patch

from bigcode.agent.session import AgentSession
from bigcode.config import load_runtime_config
from bigcode.context.messages import ApiMessage
from bigcode.hooks import HookContext, HookEngine, ToolRejectedError, load_hooks
from bigcode.hooks.conditions import ConditionParseError, parse_condition
from bigcode.hooks.loader import HookConfigError
from bigcode.models.events import StreamEnd, TextDelta, ToolCallComplete, ToolCallStart
from bigcode.tools import ToolExecutionContext, ToolRunner, ToolUse, build_default_registry
from bigcode.tools.permissions import ToolPermissionContext
from bigcode.tools.read_file_state import ReadFileState


class HookSystemTests(unittest.TestCase):
    def test_condition_parser_and_matching(self) -> None:
        ctx = HookContext(event_name="pre_tool_use", tool_name="Bash", tool_args={"command": "rm -rf /tmp/x", "path": "src/a.py"})

        self.assertTrue(parse_condition('tool == "Bash" && args.command =~ /rm\\s+-rf/').evaluate(ctx))  # type: ignore[union-attr]
        self.assertTrue(parse_condition('args.path ~= "src/*.py"').evaluate(ctx))  # type: ignore[union-attr]
        self.assertTrue(parse_condition('tool == "Write" || tool == "Bash"').evaluate(ctx))  # type: ignore[union-attr]
        self.assertFalse(parse_condition('tool != "Bash"').evaluate(ctx))  # type: ignore[union-attr]
        with self.assertRaises(ConditionParseError):
            parse_condition('tool == "Bash" && args.path ~= "*.py" || event == "pre_tool_use"')

    def test_loader_validates_reject_and_async_constraints(self) -> None:
        with self.assertRaisesRegex(HookConfigError, "reject"):
            load_hooks(
                [
                    {
                        "event": "post_tool_use",
                        "action": {"type": "command", "command": "echo no"},
                        "reject": True,
                    }
                ]
            )
        with self.assertRaisesRegex(HookConfigError, "async"):
            load_hooks(
                [
                    {
                        "event": "pre_tool_use",
                        "action": {"type": "command", "command": "echo no"},
                        "async": True,
                    }
                ]
            )

    def test_engine_once_prompt_and_reject_order(self) -> None:
        hooks = load_hooks(
            [
                {
                    "id": "prompt-once",
                    "event": "turn_start",
                    "action": {"type": "prompt", "message": "hello $MESSAGE"},
                    "once": True,
                },
                {
                    "id": "reject-bash",
                    "event": "pre_tool_use",
                    "if": 'tool == "Bash"',
                    "action": {"type": "prompt", "message": "blocked $TOOL_NAME"},
                    "reject": True,
                },
                {
                    "id": "after-reject",
                    "event": "pre_tool_use",
                    "if": 'tool == "Bash"',
                    "action": {"type": "prompt", "message": "should not run"},
                },
            ]
        )
        engine = HookEngine(hooks)

        async def run() -> ToolRejectedError | None:
            await engine.run_hooks("turn_start", HookContext(event_name="turn_start", message="world"))
            await engine.run_hooks("turn_start", HookContext(event_name="turn_start", message="again"))
            return await engine.run_pre_tool_hooks(HookContext(tool_name="Bash"))

        rejected = asyncio.run(run())
        self.assertIsNotNone(rejected)
        assert rejected is not None
        self.assertEqual(rejected.hook_id, "reject-bash")
        self.assertEqual(engine.get_prompt_messages(), ["hello world", "blocked Bash"])
        notifications = engine.drain_notifications()
        self.assertEqual([item.hook_id for item in notifications], ["prompt-once", "reject-bash"])

    def test_runtime_config_appends_hooks_from_settings_layers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            home = Path(td) / "home"
            root.mkdir()
            (home).mkdir()
            (home / "settings.json").write_text(
                '{"hooks":[{"id":"home","event":"turn_start","action":{"type":"prompt","message":"home"}}]}',
                encoding="utf-8",
            )
            cfg = root / ".bigcode"
            cfg.mkdir()
            (cfg / "settings.json").write_text(
                '{"hooks":[{"id":"project","event":"turn_start","action":{"type":"prompt","message":"project"}}]}',
                encoding="utf-8",
            )
            (cfg / "settings.local.json").write_text(
                '{"hooks":[{"id":"local","event":"turn_start","action":{"type":"prompt","message":"local"}}]}',
                encoding="utf-8",
            )
            _write_models(cfg)

            config = load_runtime_config(root, env={"BIGCODE_HOME": str(home)})

        self.assertEqual([hook.id for hook in config.hooks], ["home", "project", "local"])
        self.assertEqual(config.config_errors, [])

    def test_pre_tool_hook_rejects_before_write_executes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "blocked.txt"
            engine = HookEngine(
                load_hooks(
                    [
                        {
                            "id": "block-write",
                            "event": "pre_tool_use",
                            "if": 'tool == "Write" && args.file_path ~= "*.txt"',
                            "action": {"type": "prompt", "message": "no writes to $FILE_PATH"},
                            "reject": True,
                        }
                    ]
                )
            )
            ctx = _tool_ctx(root, engine)
            runner = ToolRunner(build_default_registry())
            result = asyncio.run(runner.run_one(ToolUse("toolu_1", "Write", {"file_path": str(target), "content": "x"}), ctx))

        self.assertTrue(result.is_error)
        self.assertIn("no writes to", result.error_message)
        self.assertFalse(target.exists())

    def test_pre_send_prompt_hook_is_visible_to_same_model_request(self) -> None:
        class FakeStreamClient:
            seen_requests: list[tuple[str, list[Any]]] = []

            async def stream(self, system_prompt: str, messages: list[Any], tools: list[dict[str, Any]]):
                FakeStreamClient.seen_requests.append((system_prompt, messages))
                yield TextDelta("ok")
                yield StreamEnd("end_turn", 3, 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            home = Path(td) / "home"
            root.mkdir()
            cfg = root / ".bigcode"
            cfg.mkdir()
            _write_models(cfg)
            (cfg / "settings.json").write_text(
                """
                {
                  "hooks": [
                    {
                      "id": "inject",
                      "event": "pre_send",
                      "action": {"type": "prompt", "message": "hook saw $MESSAGE"}
                    }
                  ]
                }
                """,
                encoding="utf-8",
            )
            config = load_runtime_config(root, env={"BIGCODE_HOME": str(home)})
            session = AgentSession(config, session_id="sess_hooks", non_interactive=True)

            with patch("bigcode.agent.session.create_client", lambda model: FakeStreamClient()):
                asyncio.run(_collect_events(session.run_turn_stream("hello hooks")))

        rendered = _render_api_messages(FakeStreamClient.seen_requests[0][1])
        self.assertIn("hook saw hello hooks", rendered)


def _write_models(cfg: Path) -> None:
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


def _tool_ctx(root: Path, engine: HookEngine) -> ToolExecutionContext:
    return ToolExecutionContext(
        cwd=root,
        workspace_roots=[root],
        permission_context=ToolPermissionContext(mode="acceptEdits", should_avoid_permission_prompts=True),
        read_file_state=ReadFileState(),
        abort_event=Event(),
        session_id="sess_hooks",
        is_non_interactive_session=True,
        hook_engine=engine,
    )


async def _collect_events(stream: Any) -> list[object]:
    events: list[object] = []
    async for event in stream:
        events.append(event)
    return events


def _render_api_messages(messages: list[Any]) -> str:
    rendered: list[str] = []
    for message in messages:
        if isinstance(message, ApiMessage):
            rendered.append(str(message.content))
        elif isinstance(message, dict):
            rendered.append(str(message))
        else:
            rendered.append(str(message))
    return "\n".join(rendered)
