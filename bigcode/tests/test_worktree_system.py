from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from bigcode.commands import CommandRegistry
from bigcode.commands.handlers import register_all_commands
from bigcode.tools import ToolExecutionContext, ToolRunner, ToolUse, build_default_registry
from bigcode.tools.agent_tool import AgentTool, AgentToolInput
from bigcode.tools.permissions.models import ToolPermissionContext
from bigcode.tools.read_file_state import ReadFileState
from bigcode.worktree import WorktreeManager, flatten_slug, validate_slug
from bigcode.worktree.session import load_worktree_session, save_worktree_session


class WorktreeSystemTests(unittest.TestCase):
    def test_slug_validation_and_flattening(self) -> None:
        self.assertIsNone(validate_slug("feature/a_b-1"))
        self.assertIsNotNone(validate_slug("../escape"))
        self.assertEqual(flatten_slug("feature/a"), "feature+a")

    def test_session_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            from bigcode.worktree.models import WorktreeSession

            session = WorktreeSession(
                original_cwd="/repo",
                worktree_path="/state/worktrees/a",
                worktree_name="a",
                original_branch="main",
                original_head_commit="deadbeef",
                session_id="sess",
            )
            save_worktree_session(root, session)
            loaded = load_worktree_session(root)

        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.worktree_name, "a")
        self.assertEqual(loaded.original_head_commit, "deadbeef")

    def test_manager_defaults_worktree_dir_to_project_state_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            state = Path(td) / "home" / "projects" / "p"
            root.mkdir()

            manager = WorktreeManager(repo_root=root, project_state_dir=state)

            self.assertEqual(manager.project_state_dir, state)
            self.assertEqual(manager.worktree_dir, str(state / "worktrees"))

    def test_manager_without_project_state_keeps_repo_bigcode_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir()

            manager = WorktreeManager(repo_root=root)

            self.assertEqual(manager.project_state_dir, root / ".bigcode")
            self.assertEqual(manager.worktree_dir, str(root / ".bigcode" / "worktrees"))

    def test_manager_create_enter_exit_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            home = Path(td) / "home"
            root.mkdir()
            (root / ".git").mkdir()
            (root / ".git" / "hooks").mkdir(parents=True, exist_ok=True)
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
            (root / "file.txt").write_text("base", encoding="utf-8")
            state = home / "projects" / "p"
            manager = WorktreeManager(repo_root=root, project_state_dir=state)
            git_calls: list[tuple[list[str], str | None]] = []

            def fake_run_git(args, cwd=None):
                git_calls.append((args, cwd))
                return SimpleNamespace(returncode=0, stdout="deadbeef\n", stderr="")

            manager._run_git = fake_run_git  # type: ignore[method-assign]
            manager.read_worktree_head_sha = lambda path: None  # type: ignore[method-assign]

            async def run() -> None:
                with patch("bigcode.worktree.manager.perform_post_creation_setup", lambda *args, **kwargs: None):
                    wt = await manager.create("feature/a")
                self.assertEqual(wt.branch, "worktree-feature+a")
                self.assertEqual(wt.path, str(state / "worktrees" / "feature+a"))
                self.assertEqual(git_calls[0][0], ["worktree", "add", "-B", "worktree-feature+a", wt.path, "HEAD"])
                self.assertIsNone(git_calls[0][1])
                session = await manager.enter("feature/a", original_cwd=root, session_id="sess")
                self.assertEqual(session.worktree_name, "feature/a")
                await manager.exit("feature/a", action="keep")
                self.assertIsNone(manager.get_current_session())
                manager.read_worktree_head_sha = lambda path: "deadbeef"  # type: ignore[method-assign]
                save_worktree_session(manager.project_state_dir, session)
                restored = manager.restore_session()
                self.assertIsNotNone(restored)

            asyncio.run(run())

    def test_manager_refuses_second_active_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            home = Path(td) / "home"
            root.mkdir()
            manager = WorktreeManager(repo_root=root, project_state_dir=home / "projects" / "p")
            manager.current_session = SimpleNamespace(worktree_name="feature/a")  # type: ignore[assignment]
            with self.assertRaisesRegex(Exception, "already active"):
                asyncio.run(manager.enter("feature/b", original_cwd=root, session_id="sess"))

    def test_agent_tool_allows_worktree_isolation(self) -> None:
        class FakeSession:
            system_prompt = "system"
            messages = []
            called = None

            async def run_subagent(self, definition, prompt, *, model_ref=None):
                self.called = definition
                return {
                    "agent_id": "1",
                    "agent_type": definition.agent_type,
                    "content": "ok",
                    "total_tool_use_count": 0,
                    "total_duration_ms": 0,
                    "total_tokens": 0,
                    "stop_reason": "end_turn",
                }

        session = FakeSession()
        ctx = SimpleNamespace(agent_session=session)

        with patch("bigcode.tools.agent_tool.AgentTool._resolve_definition", return_value=SimpleNamespace(agent_type="Explore", when_to_use="d", system_prompt="p", disallowed_tools=[], model=None, permission_mode="plan", max_turns=3, background=False, isolation="", source="x")):
            result = asyncio.run(AgentTool().call(AgentToolInput(prompt="do", description="desc", subagent_type="Explore"), ctx))

        self.assertEqual(result.data["status"], "completed")
        self.assertEqual(result.data["agent_id"], "1")
        self.assertEqual(result.data["result"], "ok")
        self.assertEqual(session.called.agent_type, "Explore")

    def test_worktree_command_is_registered(self) -> None:
        registry = CommandRegistry()
        register_all_commands(registry)
        self.assertIsNotNone(registry.find("worktree"))
        self.assertIsNotNone(registry.find("wt"))

    def test_merge_worktree_tool_is_not_registered(self) -> None:
        registry = build_default_registry()
        tool = registry.get("MergeWorktree")
        self.assertIsNone(tool)

    def test_tool_search_reports_merge_worktree_as_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            registry = build_default_registry()
            ctx = ToolExecutionContext(
                cwd=workspace,
                workspace_roots=[workspace],
                permission_context=ToolPermissionContext(mode="default"),
                read_file_state=ReadFileState(),
                abort_event=Event(),
                session_id="sess",
                is_non_interactive_session=True,
                tool_registry=registry,
            )
            result = asyncio.run(
                ToolRunner(registry).run_one(
                    ToolUse("toolu_search", "Tool_Search", {"query": "select:MergeWorktree", "max_results": 5}),
                    ctx,
                )
            )
            self.assertFalse(result.is_error)
            assert result.output is not None
            self.assertEqual(result.output.data["matches"], [])
            self.assertEqual(result.output.data["missing"], ["MergeWorktree"])


if __name__ == "__main__":
    unittest.main()
