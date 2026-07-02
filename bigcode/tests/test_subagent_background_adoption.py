from __future__ import annotations

import asyncio
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from bigcode.agent.events import StreamEvent, TurnCompleted
from bigcode.agent.session import AgentSession
from bigcode.context.messages import SystemPromptSnapshotMessage, UserMessage
from bigcode.subagents import AgentDef
from bigcode.subagents.task_manager import RUNNING_SUBAGENT_DONE, RunningSubagent, TaskManager
from bigcode.tools import ToolExecutionContext, build_default_registry
from bigcode.tools.agent_tool import AgentTool, AgentToolInput
from bigcode.tools.permissions import ToolPermissionContext
from bigcode.tools.read_file_state import ReadFileState


class FakeChild:
    def __init__(self) -> None:
        self.session_id = "subagent_fake"
        self.messages = []
        self.registry = build_default_registry()
        self.runner = SimpleNamespace(registry=self.registry)
        self.run_calls = 0

    async def run_turn_stream(self, prompt: str, *, max_steps: int = 50):
        self.run_calls += 1
        if False:
            yield None


def _running(child: FakeChild, prompt: str = "task") -> RunningSubagent:
    return RunningSubagent(
        agent_id=child.session_id,
        agent_type="Explore",
        agent=child,  # type: ignore[arg-type]
        prompt=prompt,
        events=asyncio.Queue(),
        producer_task=None,
        abort_event=threading.Event(),
        sidechain_transcript_path=Path("/tmp/subagent_fake.jsonl"),
    )


async def _produce(running: RunningSubagent, *, delay: float = 0.0) -> None:
    running.partial_text = "partial"
    await running.events.put(StreamEvent(session_id=running.agent_id, text="partial"))
    if delay:
        await asyncio.sleep(delay)
    running.partial_text = "done"
    running.stop_reason = "end_turn"
    await running.events.put(
        TurnCompleted(
            session_id=running.agent_id,
            assistant_text="done",
            stop_reason="end_turn",
            tool_result_count=0,
        )
    )
    await running.events.put(RUNNING_SUBAGENT_DONE)


class SubagentBackgroundAdoptionTests(unittest.TestCase):
    def test_foreground_completion_returns_existing_result_shape(self) -> None:
        async def run() -> None:
            child = FakeChild()
            running = _running(child)
            running.producer_task = asyncio.create_task(_produce(running))

            session = AgentSession.__new__(AgentSession)
            session.subagent_auto_background_after_seconds = 60
            session.task_manager = TaskManager()
            session.registry = build_default_registry()

            result = await AgentSession._consume_running_subagent_foreground(
                session,
                running,
                AgentDef(agent_type="Explore", when_to_use="test"),
                description="quick task",
            )

            self.assertNotIn("status", result)
            self.assertEqual(result["agent_id"], child.session_id)
            self.assertEqual(result["agent_type"], "Explore")
            self.assertEqual(result["content"], "done")
            self.assertEqual(result["stop_reason"], "end_turn")

        asyncio.run(run())

    def test_adopt_running_consumes_existing_queue_without_restarting_agent(self) -> None:
        async def run() -> None:
            child = FakeChild()
            running = _running(child)
            running.producer_task = asyncio.create_task(_produce(running, delay=0.01))

            first = await running.events.get()
            self.assertIsInstance(first, StreamEvent)

            manager = TaskManager()
            task_id = manager.adopt_running(running, name="Explore task", partial_result=running.partial_text)
            await manager._async_tasks[task_id]  # type: ignore[attr-defined]

            task = manager.get(task_id)
            assert task is not None
            self.assertEqual(task.status, "completed")
            self.assertEqual(task.result, "done")
            self.assertEqual(task.agent_id, child.session_id)
            self.assertEqual(child.run_calls, 0)

        asyncio.run(run())

    def test_foreground_timeout_adopts_and_background_finishes(self) -> None:
        async def run() -> None:
            child = FakeChild()
            running = _running(child)
            running.producer_task = asyncio.create_task(_produce(running, delay=0.05))

            session = AgentSession.__new__(AgentSession)
            session.subagent_auto_background_after_seconds = 0.01
            session.task_manager = TaskManager()
            session.registry = build_default_registry()

            result = await AgentSession._consume_running_subagent_foreground(
                session,
                running,
                AgentDef(agent_type="Explore", when_to_use="test"),
                description="slow task",
            )

            self.assertEqual(result["status"], "async_launched")
            self.assertFalse(running.abort_event.is_set())
            task = session.task_manager.get(result["agent_id"])
            assert task is not None
            await session.task_manager._async_tasks[result["agent_id"]]  # type: ignore[attr-defined]
            self.assertEqual(task.status, "completed")
            self.assertEqual(task.result, "done")

        asyncio.run(run())

    def test_foreground_cancel_adopts_without_aborting_child(self) -> None:
        async def run() -> None:
            child = FakeChild()
            running = _running(child)
            running.producer_task = asyncio.create_task(_produce(running, delay=0.05))

            session = AgentSession.__new__(AgentSession)
            session.subagent_auto_background_after_seconds = 60
            session.task_manager = TaskManager()
            session.registry = build_default_registry()

            consumer = asyncio.create_task(
                AgentSession._consume_running_subagent_foreground(
                    session,
                    running,
                    AgentDef(agent_type="Explore", when_to_use="test"),
                    description="cancelled wait",
                )
            )
            await asyncio.sleep(0.01)
            consumer.cancel()
            result = await consumer

            self.assertEqual(result["status"], "async_launched")
            self.assertFalse(running.abort_event.is_set())
            await session.task_manager._async_tasks[result["agent_id"]]  # type: ignore[attr-defined]
            task = session.task_manager.get(result["agent_id"])
            assert task is not None
            self.assertEqual(task.status, "completed")

        asyncio.run(run())

    def test_adopt_switches_child_registry_to_background_whitelist(self) -> None:
        async def run() -> None:
            child = FakeChild()
            running = _running(child)

            session = AgentSession.__new__(AgentSession)
            session.task_manager = TaskManager()
            session.registry = build_default_registry()

            result = AgentSession._adopt_running_subagent(
                session,
                running,
                AgentDef(agent_type="Explore", when_to_use="test"),
                "registry task",
            )

            self.assertEqual(result["status"], "async_launched")
            names = {tool.name for tool in child.registry.list_tools()}
            self.assertNotIn("Agent", names)
            self.assertNotIn("TaskCreate", names)
            self.assertNotIn("SendMessage", names)
            self.assertIs(child.runner.registry, child.registry)

            await running.events.put(RUNNING_SUBAGENT_DONE)
            await session.task_manager._async_tasks[result["agent_id"]]  # type: ignore[attr-defined]

        asyncio.run(run())

    def test_agent_tool_launches_fork_in_background_with_task_id_shape(self) -> None:
        class FakeSession:
            def __init__(self) -> None:
                self.config = SimpleNamespace(fork_enabled=True)
                self.messages = [SystemPromptSnapshotMessage("system"), UserMessage("context")]
                self.started_initial_messages = None

            async def start_background_subagent(self, definition, prompt, *, description, model_ref=None, initial_messages=None):
                self.started_initial_messages = initial_messages
                return {
                    "agent_id": "task_1",
                    "subagent_id": "subagent_1",
                    "agent_type": definition.agent_type,
                    "description": description,
                    "prompt": prompt,
                    "output_file": "/tmp/subagent_1.jsonl",
                    "transcript_path": "/tmp/subagent_1.jsonl",
                }

        session = FakeSession()
        ctx = ToolExecutionContext(
            cwd=Path.cwd(),
            workspace_roots=[Path.cwd()],
            permission_context=ToolPermissionContext(mode="default"),
            read_file_state=ReadFileState(),
            abort_event=threading.Event(),
            session_id="sess",
            agent_session=session,  # type: ignore[arg-type]
        )

        result = asyncio.run(
            AgentTool().call(
                AgentToolInput(prompt="do it", description="Do it"),
                ctx,
            )
        )

        self.assertEqual(result.data["status"], "async_launched")
        self.assertEqual(result.data["agent_id"], "task_1")
        self.assertEqual(result.data["subagent_id"], "subagent_1")
        self.assertEqual(result.data["agent_type"], "fork")
        self.assertIsNotNone(session.started_initial_messages)


if __name__ == "__main__":
    unittest.main()
