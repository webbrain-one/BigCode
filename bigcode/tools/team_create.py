from __future__ import annotations

from pydantic import BaseModel

from bigcode.subagents.tool_filter import apply_coordinator_filter
from bigcode.tasks import TaskStore
from bigcode.teams.backend_detect import BackendDetectionError
from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy


class TeamCreateInput(BaseModel):
    team_name: str
    description: str = ""


class TeamCreateTool(BaseTool[TeamCreateInput, dict]):
    name = "TeamCreate"
    description = (
        "Create a new team for coordinating multiple agents.\n\n"
        "## When to Use\n\n"
        "Use this tool proactively whenever:\n"
        "- The user explicitly asks to use a team, swarm, or group of agents\n"
        "- The user mentions wanting agents to work together, coordinate, or collaborate\n"
        "- A task requires sequential or parallel collaboration between multiple agents\n\n"
        "When in doubt about whether a task warrants a team, prefer spawning a team.\n\n"
        "## Team Workflow\n\n"
        "1. **Create a team** with TeamCreate\n"
        "2. Use **TaskCreate** to create shared tasks in the team task list; the team coordinates through TaskList\n"
        "3. **Spawn teammates with Agent using BOTH team_name and name** parameters "
        "— this is REQUIRED to create long-running team members\n"
        "4. Teammates share the same TaskList; the lead may assign or reassign with TaskUpdate(owner=...), while teammates start work with TaskUpdate(status=\"in_progress\") or idle auto-claim\n"
        "5. Use **SendMessage** for discussion, questions, blockers, and final integration details; do not use structured JSON messages as the primary status mechanism\n"
        "6. When a teammate finishes, it marks its task completed, calls TaskList for more work, and sends relevant result details to \"lead\" via SendMessage\n"
        "7. The teammate must commit deliverables that should enter the user's result in its own worktree and report the branch plus commit\n"
        "8. The lead integrates the teammate commit into the current workspace, verifies the files are visible there, then calls TeamDelete only after integration\n"
        "9. The lead reports that the result is integrated into the current workspace and left for user review/stage/commit\n\n"
        "## CRITICAL: Spawning Teammates\n\n"
        "To add a member to a team, you MUST pass both team_name and name to the Agent tool:\n"
        "```\nAgent({\n"
        '  "team_name": "<team name from step 1>",\n'
        '  "name": "<member name, e.g. reviewer>",\n'
        '  "prompt": "...",\n'
        '  "description": "..."\n'
        "})\n```\n"
        "Without team_name, the agent runs as a one-shot sub-agent that blocks and returns inline "
        "— it will NOT be a team member.\n\n"
        "## Teammate Idle State\n\n"
        "Teammates go idle after every turn — this is completely normal. "
        "Sending a message to an idle teammate wakes them up.\n\n"
        "Do not use shell sleep loops, transcript tailing, tmux/ps polling, or manual mailbox checks as the primary control flow.\n\n"
        "## Communication\n\n"
        "- Use SendMessage to talk to teammates by name\n"
        "- Messages from teammates arrive as system reminders at the start of each turn\n"
        "- Messages are delivered automatically — you do NOT need to manually check your inbox\n"
        "- Users cannot see teammate worktrees, branches, AgentTeam internals, or worktree paths as the final deliverable; user-visible completion means the result is integrated into the lead's current workspace\n"
        "- Teammates deliver through their own worktrees and MUST commit any deliverable that should enter the user's result; the lead only integrates\n"
        "- The lead must not run `git add`, `git commit`, `git config`, or `git push`; final staging and commit are left to the user\n"
        "- Wait for the teammate to report `status=completed` and become idle before integrating; if it reports `status=blocked`, resolve the block instead of claiming completion\n"
        "- Before integration, check the lead workspace state with `git status --short`; if a merge, rebase, cherry-pick, or dirty state blocks integration, explain and handle that first\n"
        "- When a teammate reports a completed worktree, inspect the reported `worktree_path` and check `git status --short`, `git branch --show-current`, and `git log --oneline --decorate -n 5` before integrating anything\n"
        "- Prefer git-based integration: use `git merge --no-commit` or `git cherry-pick --no-commit`/`git cherry-pick -n` for the reported branch or commit before considering file copies\n"
        "- After integration, verify the target files exist in the lead's current workspace and are visible to the user\n"
        "- Do not call TeamDelete before integration; TeamDelete is cleanup after integration because it removes teammate worktrees\n"
        "- Do not copy files until you have confirmed the teammate deliverable is only ignored, uncommitted, or otherwise unsuitable for git history\n"
        "- If expected deliverables do not appear in `git status`, check `git status --ignored=matching` or `git check-ignore -v`\n"
        "- If an ignored deliverable should be versioned, ask the teammate to commit it from their own worktree or copy the actual teammate file into the lead workspace and leave it unstaged for the user\n"
        "- Do not rebuild missing teammate deliverables directly in the lead workspace because a report was incomplete; integrate only from the teammate's actual worktree files or commit\n"
        "- If a teammate reports that `git status` failed because git metadata was not visible, treat that as a worktree visibility problem rather than a reason to skip git inspection"
    )
    input_model = TeamCreateInput
    permission_category = "state"
    state_effect = "app_state"

    def is_enabled(self, ctx: ToolExecutionContext) -> bool:
        return ctx.agent_session is not None

    def is_concurrency_safe(self, input: TeamCreateInput, ctx: ToolExecutionContext) -> bool:
        return False

    def is_read_only(self, input: TeamCreateInput, ctx: ToolExecutionContext) -> bool:
        return False

    async def validate_input(self, input: TeamCreateInput, ctx: ToolExecutionContext) -> ValidationResult:
        if ctx.agent_session is None:
            return ValidationResult(False, "Agent session is not available.")
        if not input.team_name.strip():
            return ValidationResult(False, "team_name must not be empty.")
        return ValidationResult(True)

    async def check_permissions(self, input: TeamCreateInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Team creation allowed.")

    async def call(self, input: TeamCreateInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        session = ctx.agent_session
        assert session is not None

        teammate_mode = getattr(session.config, "teammate_mode", "")
        is_interactive = not getattr(session, "non_interactive", True)

        try:
            backend = session.team_manager.detect_backend(teammate_mode, is_interactive)
        except BackendDetectionError as e:
            raise RuntimeError(str(e)) from e

        try:
            team = session.team_manager.create_team(
                name=input.team_name,
                lead_agent_id=session.session_id,
                description=input.description,
                teammate_mode=teammate_mode,
                is_interactive=is_interactive,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to create team: {e}") from e

        session.team_name = team.name
        session.team_role = "lead"
        session.task_list_id = team.name
        task_store = TaskStore(session.config.project_state_dir)
        task_store.ensure_tasks_dir(team.name)
        task_store.reset_task_list(team.name)
        session._inject_team_workflow_reminder()

        coordinator_note = ""
        if hasattr(session.config, "coordinator_mode") and session.config.coordinator_mode:
            session.registry = apply_coordinator_filter(session.registry)
            if hasattr(session, "runner") and session.runner:
                session.runner.registry = session.registry
            session.coordinator_mode = True
            coordinator_note = "\nCoordinator Mode activated: tools narrowed to dispatch-only."

        return ToolResult(
            {
                "team_name": team.name,
                "task_list_id": session.task_list_id,
                "backend": backend.value,
                "config_path": str(team.config_path),
            }
        )
