from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from bigcode.agent.session import AgentSession
from bigcode.config import load_runtime_config
from bigcode.context.messages import SystemPromptSnapshotMessage, UserMessage
from bigcode.context.transcript import Transcript
from bigcode.subagents.tool_filter import apply_coordinator_filter, build_teammate_tools
from bigcode.teams.coordinator import get_coordinator_system_prompt
from bigcode.teams import AgentNameRegistry, AgentTeam, Mailbox
from bigcode.teams.models import BackendType
from bigcode.teams.shared_task import SharedTaskStore
from bigcode.teams.spawn_tmux import build_cli_command
from bigcode.tools import ToolExecutionContext, ToolRunner, ToolUse, build_default_registry
from bigcode.tools.agent_tool import TEAMMATE_ADDENDUM, AgentTool
from bigcode.tools.bash.Bash import BashInput, BashTool
from bigcode.tools.permissions import decide_permission
from bigcode.tools.permissions.models import PermissionRule, ToolPermissionContext
from bigcode.tools.read_file_state import ReadFileState
from bigcode.tools.send_message import SendMessageInput, SendMessageTool
from bigcode.tools.task_create import TaskCreateInput, TaskCreateTool
from bigcode.tools.task_get import TaskGetInput, TaskGetTool
from bigcode.tools.task_list import TaskListInput, TaskListTool
from bigcode.tools.task_update import TaskUpdateInput, TaskUpdateTool
from bigcode.tools.team_create import TeamCreateTool
from bigcode.tools.team_delete import TeamDeleteTool


class TeamSpawnCommandTests(TestCase):
    def test_teammate_cli_command_carries_team_runtime_env(self):
        cmd = build_cli_command(
            team_name="story-writers",
            teammate_name="writer-1",
            agent_id="teammate_writer-1",
            worktree_path="/state/worktrees/team-story-writers+writer-1",
            prompt="",
            prompt_file="/state/team-prompts/teammate_writer-1.txt",
            agent_type="writer",
            model="local:test",
            mailbox_dir="/state/teams/story-writers/mailbox",
            transcript_path="/state/transcripts/teammate_writer-1.jsonl",
            repo_root="/repo",
            project_state_dir="/state",
            permission_mode="auto",
            max_turns=7,
        )

        self.assertIn("BIGCODE_TEAM_AGENT_ID=teammate_writer-1", cmd)
        self.assertIn("BIGCODE_TEAM_ROLE=teammate", cmd)
        self.assertIn("BIGCODE_TEAM_PERMISSION_MODE=auto", cmd)
        self.assertIn("BIGCODE_TEAM_REPO_ROOT=/repo", cmd)
        self.assertIn("BIGCODE_TEAM_PROJECT_STATE_DIR=/state", cmd)
        self.assertIn("BIGCODE_TEAM_PROMPT_FILE=/state/team-prompts/teammate_writer-1.txt", cmd)
        self.assertIn("BIGCODE_TEAM_TRANSCRIPT_PATH=/state/transcripts/teammate_writer-1.jsonl", cmd)
        self.assertIn("BIGCODE_TEAM_MAX_TURNS=7", cmd)
        self.assertIn("--cwd /state/worktrees/team-story-writers+writer-1 --model local:test", cmd)
        self.assertNotIn("--agent-type", cmd)
        self.assertNotIn("''", cmd)

    def test_teammate_prompt_file_includes_runtime_preamble(self):
        with tempfile.TemporaryDirectory() as td:
            session = SimpleNamespace(
                effective_cwd=Path("/repo/lead"),
                config=SimpleNamespace(project_state_dir=Path(td)),
            )
            prompt_file = AgentTool()._write_teammate_prompt_file(  # type: ignore[attr-defined]
                session,
                "teammate_writer-1",
                "/state/worktrees/team-story-writers+writer-1",
                "Finish the draft story.",
            )
            content = prompt_file.read_text(encoding="utf-8")
            self.assertIn("Authoritative working directory: /state/worktrees/team-story-writers+writer-1", content)
            self.assertIn("git status --short --ignored=matching", content)
            self.assertIn("git branch --show-current", content)
            self.assertIn("worktree_path", content)
            self.assertIn("MUST commit it in your own worktree", content)
            self.assertIn("git add <files>", content)
            self.assertIn("git add -f", content)
            self.assertIn("git commit -m", content)
            self.assertIn("dangerously_disable_sandbox: true", content)
            self.assertIn("status=completed|blocked", content)
            self.assertIn("head_commit", content)
            self.assertIn("changed_files", content)
            self.assertIn("git log --oneline -n 3", content)
            self.assertIn("do not claim completion", content)
            self.assertIn("git metadata or sandbox visibility problem", content)
            self.assertIn("Finish the draft story.", content)


class TeamTaskToolTests(TestCase):
    def test_task_tools_match_shared_task_store_api(self):
        with tempfile.TemporaryDirectory() as td:
            store = SharedTaskStore(Path(td) / "tasks.json")
            manager = SimpleNamespace(get_task_store=lambda team_name: store)
            ctx = SimpleNamespace(agent_session=SimpleNamespace(teammate_name="writer-1"), session_id="sess")

            created = asyncio.run(
                TaskCreateTool(manager, "team", "writer-1").call(
                    TaskCreateInput(title="Draft story", assignee="writer-1"),
                    ctx,
                )
            )
            task_id = created.data["task"]["id"]

            listed = asyncio.run(
                TaskListTool(manager, "team", "writer-1").call(
                    TaskListInput(assignee="writer-1"),
                    ctx,
                )
            )
            self.assertEqual([task["id"] for task in listed.data["tasks"]], [task_id])

            updated = asyncio.run(
                TaskUpdateTool(manager, "team", "writer-1").call(
                    TaskUpdateInput(task_id=task_id, status="completed", add_blocks=["2"]),
                    ctx,
                )
            )
            self.assertEqual(updated.data["task"]["status"], "completed")
            self.assertEqual(updated.data["task"]["blocks"], ["2"])

            fetched = asyncio.run(
                TaskGetTool(manager, "team", "writer-1").call(
                    TaskGetInput(task_id=task_id),
                    ctx,
                )
            )
            self.assertEqual(fetched.data["task"]["id"], task_id)
            self.assertEqual(fetched.data["task"]["status"], "completed")


class TeammatePermissionRegressionTests(TestCase):
    def _ctx(
        self,
        workspace: Path,
        mode: str,
        *,
        always_ask: list[PermissionRule] | None = None,
        agent_session: object | None = None,
    ) -> ToolExecutionContext:
        registry = build_default_registry()
        return ToolExecutionContext(
            cwd=workspace,
            workspace_roots=[workspace],
            permission_context=ToolPermissionContext(mode=mode, always_ask=always_ask or []),
            read_file_state=ReadFileState(),
            abort_event=Event(),
            session_id=f"sess-{mode}",
            is_non_interactive_session=True,
            tool_registry=registry,
            agent_session=agent_session,
        )

    def test_dontask_allows_unknown_bash_but_default_still_prompts(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)

            default_decision = asyncio.run(
                decide_permission(
                    BashTool(),
                    BashInput(command="python3 -c \"print('hi')\""),
                    self._ctx(workspace, "default"),
                )
            )
            self.assertEqual(default_decision.behavior, "ask")
            self.assertEqual(default_decision.reason, "bash-unknown")

            dontask_decision = asyncio.run(
                decide_permission(
                    BashTool(),
                    BashInput(command="python3 -c \"print('hi')\""),
                    self._ctx(workspace, "dontAsk"),
                )
            )
            self.assertEqual(dontask_decision.behavior, "allow")

    def test_dontask_keeps_dangerous_and_explicit_ask_boundaries(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            registry = build_default_registry()

            dangerous_result = asyncio.run(
                ToolRunner(registry).run_one(
                    ToolUse("toolu_danger", "Bash", {"command": "sudo true", "timeout": 5}),
                    self._ctx(workspace, "dontAsk"),
                )
            )
            self.assertTrue(dangerous_result.is_error)
            self.assertIn("Privilege escalation", dangerous_result.error_message)

            explicit_ask_result = asyncio.run(
                ToolRunner(registry).run_one(
                    ToolUse("toolu_ask", "Bash", {"command": "python3 --version", "timeout": 5}),
                    self._ctx(
                        workspace,
                        "dontAsk",
                        always_ask=[PermissionRule(tool_name="Bash", behavior="ask", pattern="python3*", source="test")],
                    ),
                )
            )
            self.assertTrue(explicit_ask_result.is_error)
            self.assertIn("permission denied", explicit_ask_result.error_message)

    def test_teammate_registry_does_not_expose_merge_worktree(self):
        registry = build_default_registry()
        teammate_registry = build_teammate_tools(
            registry,
            team_manager=SimpleNamespace(),
            team_name="story-writers",
            agent_id="agent-writer",
            agent_name="writer",
            backend_type=BackendType.TMUX.value,
        )

        self.assertIsNone(teammate_registry.get("MergeWorktree"))

    def test_coordinator_filter_keeps_manual_merge_tools(self):
        registry = build_default_registry()
        coordinator_registry = apply_coordinator_filter(registry)
        self.assertIsNone(coordinator_registry.get("MergeWorktree"))
        self.assertIsNotNone(coordinator_registry.get("Read"))
        self.assertIsNotNone(coordinator_registry.get("Bash"))
        self.assertIsNotNone(coordinator_registry.get("Edit"))
        self.assertIsNotNone(coordinator_registry.get("Write"))

    def test_lead_team_session_denies_final_git_operations(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            lead = SimpleNamespace(team_role="lead", team_name="story-writers")
            ctx = self._ctx(workspace, "dontAsk", agent_session=lead)

            for command in (
                "git add README.md",
                "git -C /repo commit -m done",
                "git config user.name Lead",
                "git push origin HEAD",
            ):
                with self.subTest(command=command):
                    decision = asyncio.run(decide_permission(BashTool(), BashInput(command=command), ctx))
                    self.assertEqual(decision.behavior, "deny")
                    self.assertEqual(decision.reason, "team-lead-git-boundary")

    def test_lead_team_session_allows_no_commit_git_integration(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            lead = SimpleNamespace(team_role="lead", team_name="story-writers")
            ctx = self._ctx(workspace, "default", agent_session=lead)

            for command in (
                "git merge --no-commit teammate-branch",
                "git cherry-pick --no-commit abc123",
                "git cherry-pick -n abc123",
            ):
                with self.subTest(command=command):
                    decision = asyncio.run(decide_permission(BashTool(), BashInput(command=command), ctx))
                    self.assertEqual(decision.behavior, "allow")

    def test_teammate_team_session_can_commit_in_own_worktree(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            teammate = SimpleNamespace(team_role="teammate", team_name="story-writers")
            ctx = self._ctx(workspace, "dontAsk", agent_session=teammate)

            decision = asyncio.run(decide_permission(BashTool(), BashInput(command="git commit -m done"), ctx))

        self.assertEqual(decision.behavior, "allow")


class TeamMessageRegressionTests(TestCase):
    def setUp(self):
        AgentNameRegistry.reset()

    def test_send_message_lead_aliases_resolve_to_lead_agent(self):
        with tempfile.TemporaryDirectory() as td:
            team = AgentTeam(name="story-writers", lead_agent_id="session_lead")
            mailbox = Mailbox(Path(td) / "mailbox")
            manager = SimpleNamespace(
                get_team=lambda team_name: team,
                get_mailbox=lambda team_name: mailbox,
                get_pane_id=lambda agent_id: None,
            )
            ctx = SimpleNamespace()
            tool = SendMessageTool(manager, "story-writers", "teammate_writer", "writer")

            for alias in ("lead", "team-lead", "parent"):
                result = asyncio.run(
                    tool.call(
                        SendMessageInput(to=alias, message=f"done via {alias}", summary="done"),
                        ctx,
                    )
                )
                self.assertTrue(result.data["sent"])
                self.assertEqual(result.data["recipient"], "session_lead")

            messages = mailbox.consume("session_lead")
            self.assertEqual([m.content for m in messages], ["done via lead", "done via team-lead", "done via parent"])


class TeammateRuntimeContextTests(TestCase):
    def test_teammate_env_permission_updates_runtime_config_and_stale_transcript(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            home = base / "home"
            repo.mkdir()
            (repo / ".git").mkdir()
            cfg = repo / ".bigcode"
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
            transcript_path = home / "projects" / "p" / "transcripts" / "teammate_alice.jsonl"
            Transcript(transcript_path).append(
                SystemPromptSnapshotMessage(
                    "Working directory: /old/worktree\nPermission mode: default"
                )
            )
            env = {
                "BIGCODE_HOME": str(home),
                "BIGCODE_TEAM_NAME": "story-writers",
                "BIGCODE_TEAMMATE_NAME": "alice",
                "BIGCODE_TEAM_ROLE": "teammate",
                "BIGCODE_TEAM_PERMISSION_MODE": "auto",
                "BIGCODE_TEAM_TRANSCRIPT_PATH": str(transcript_path),
            }
            config = load_runtime_config(repo, env=env)

            with patch.dict("os.environ", env, clear=False):
                session = AgentSession(
                    config,
                    session_id="teammate_alice",
                    non_interactive=True,
                    transcript_path=transcript_path,
                    load_transcript=True,
                )

            self.assertEqual(session.permission_context.mode, "auto")
            self.assertEqual(session.runtime_config.permission_context.mode, "auto")
            updates = [m for m in session.messages if isinstance(m, UserMessage) and m.origin == "runtime-environment"]
            self.assertEqual(len(updates), 1)
            update_text = updates[0].content[0].text  # type: ignore[attr-defined]
            self.assertIn("Permission mode: auto", update_text)
            self.assertIn(str(repo), update_text)

    def test_teamcreate_and_lead_workflow_prompt_prefer_git_integration(self):
        self.assertNotIn("MergeWorktree", TeamCreateTool.description)
        self.assertIn("BOTH team_name and name", TeamCreateTool.description)
        self.assertIn("Users cannot see teammate worktrees", TeamCreateTool.description)
        self.assertIn("integrated into the lead's current workspace", TeamCreateTool.description)
        self.assertIn("MUST commit any deliverable", TeamCreateTool.description)
        self.assertIn("git status --short", TeamCreateTool.description)
        self.assertIn("git branch --show-current", TeamCreateTool.description)
        self.assertIn("git log --oneline --decorate -n 5", TeamCreateTool.description)
        self.assertIn("Prefer git-based integration", TeamCreateTool.description)
        self.assertIn("git merge --no-commit", TeamCreateTool.description)
        self.assertIn("git cherry-pick -n", TeamCreateTool.description)
        self.assertIn("must not run `git add`, `git commit`, `git config`, or `git push`", TeamCreateTool.description)
        self.assertIn("Do not call TeamDelete before integration", TeamCreateTool.description)
        self.assertIn("TeamDelete is cleanup after integration", TeamCreateTool.description)
        self.assertIn("verify the target files exist in the lead's current workspace", TeamCreateTool.description)
        self.assertIn("Do not copy files", TeamCreateTool.description)
        self.assertIn("final staging and commit are left to the user", TeamCreateTool.description)
        self.assertIn("Do not rebuild missing teammate deliverables directly", TeamCreateTool.description)
        self.assertIn("git metadata was not visible", TeamCreateTool.description)

        with tempfile.TemporaryDirectory() as td:
            session = _make_session(Path(td))
            session.team_name = "story-writers"
            session.team_role = "lead"
            session._inject_team_workflow_reminder(save_snapshot=False)
            reminder = next(
                m for m in session.messages
                if isinstance(m, UserMessage) and m.origin == "team-workflow"
            )
            text = reminder.content[0].text  # type: ignore[attr-defined]
            self.assertNotIn("MergeWorktree", text)
            self.assertIn("user can only see final results that are integrated into your current workspace", text)
            self.assertIn("MUST commit any deliverable", text)
            self.assertIn("not summarizing and not TeamDelete", text)
            self.assertIn("git status --short", text)
            self.assertIn("git branch --show-current", text)
            self.assertIn("git log --oneline --decorate -n 5", text)
            self.assertIn("Prefer git-based integration", text)
            self.assertIn("git merge --no-commit", text)
            self.assertIn("git cherry-pick -n", text)
            self.assertIn("do not run `git add`, `git commit`, `git config`, or `git push`", text)
            self.assertIn("verify the target files exist in your current workspace", text)
            self.assertIn("Do not call TeamDelete before integration", text)
            self.assertIn("TeamDelete is cleanup after integration", text)
            self.assertIn("Do not copy files", text)
            self.assertIn("final staging and commit", text)
            self.assertIn("integrated into the current workspace and left for review/stage/commit", text)
            self.assertIn("Do not rebuild missing teammate deliverables directly", text)
            self.assertIn("sandbox or worktree visibility problem", text)

    def test_teammate_prompts_require_commit_and_fixed_report_fields(self):
        self.assertIn("MUST make it git-integrable by committing it in your own worktree", TEAMMATE_ADDENDUM)
        self.assertIn("git status --short --ignored=matching", TEAMMATE_ADDENDUM)
        self.assertIn("git add <files>", TEAMMATE_ADDENDUM)
        self.assertIn("git add -f <files>", TEAMMATE_ADDENDUM)
        self.assertIn("git commit -m", TEAMMATE_ADDENDUM)
        self.assertIn("dangerously_disable_sandbox: true", TEAMMATE_ADDENDUM)
        self.assertIn("status=completed|blocked", TEAMMATE_ADDENDUM)
        self.assertIn("worktree_path", TEAMMATE_ADDENDUM)
        self.assertIn("branch", TEAMMATE_ADDENDUM)
        self.assertIn("head_commit", TEAMMATE_ADDENDUM)
        self.assertIn("changed_files", TEAMMATE_ADDENDUM)
        self.assertIn("git status", TEAMMATE_ADDENDUM)
        self.assertIn("git log --oneline -n 3", TEAMMATE_ADDENDUM)
        self.assertIn("whether you used `git add -f`", TEAMMATE_ADDENDUM)
        self.assertIn("send `status=blocked`", TEAMMATE_ADDENDUM)

    def test_teamdelete_description_is_cleanup_after_integration(self):
        self.assertIn("Cleanup after integration only", TeamDeleteTool.description)
        self.assertIn("already integrated teammate commits into the current workspace", TeamDeleteTool.description)
        self.assertIn("verified the user-visible result", TeamDeleteTool.description)
        self.assertIn("Do not call before integration", TeamDeleteTool.description)

    def test_coordinator_prompt_prefers_git_integration_before_copy(self):
        prompt = get_coordinator_system_prompt()
        self.assertIn("user-visible completion means teammate work is integrated into the current workspace", prompt)
        self.assertIn("MUST commit any deliverable", prompt)
        self.assertIn("not summarizing and not TeamDelete", prompt)
        self.assertIn("git status --short", prompt)
        self.assertIn("git branch --show-current", prompt)
        self.assertIn("git log --oneline --decorate -n 5", prompt)
        self.assertIn("Prefer git-based integration", prompt)
        self.assertIn("git merge --no-commit", prompt)
        self.assertIn("git cherry-pick -n", prompt)
        self.assertIn("Do not run `git add`, `git commit`, `git config`, or `git push`", prompt)
        self.assertIn("verify the target files exist in the current workspace", prompt)
        self.assertIn("Do not call TeamDelete before integration", prompt)
        self.assertIn("TeamDelete is cleanup after integration", prompt)
        self.assertIn("Do not copy files", prompt)
        self.assertIn("final staging and commit belong to the user", prompt)
        self.assertIn("Do not rebuild missing teammate deliverables directly", prompt)


def _make_session(base: Path) -> AgentSession:
    repo = base / "repo"
    home = base / "home"
    repo.mkdir()
    (repo / ".git").mkdir()
    cfg = repo / ".bigcode"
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
    config = load_runtime_config(repo, env={"BIGCODE_HOME": str(home)})
    return AgentSession(config, session_id="sess", non_interactive=True)
