from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy
from bigcode.worktree import count_worktree_changes, WorktreeManager


class ExitWorktreeInput(BaseModel):
    action: str = Field(
        description='"keep" leaves the worktree and branch on disk; "remove" deletes both.',
    )
    discard_changes: Optional[bool] = Field(
        default=None,
        description=(
            'Required true when action is "remove" and the worktree has '
            "uncommitted files or unmerged commits. "
            "The tool will refuse and list them otherwise."
        ),
    )


class ExitWorktreeTool(BaseTool[ExitWorktreeInput, dict]):
    name = "ExitWorktree"
    description = (
        "Exits a worktree session created by EnterWorktree and restores "
        "the original working directory"
    )
    input_model = ExitWorktreeInput
    permission_category = "write"
    state_effect = "workspace_write"
    should_defer = True

    def is_enabled(self, ctx: ToolExecutionContext) -> bool:
        return ctx.agent_session is not None and getattr(ctx.agent_session, "worktree_manager", None) is not None

    def is_concurrency_safe(self, input: ExitWorktreeInput, ctx: ToolExecutionContext) -> bool:
        return False

    def is_read_only(self, input: ExitWorktreeInput, ctx: ToolExecutionContext) -> bool:
        return False

    async def validate_input(self, input: ExitWorktreeInput, ctx: ToolExecutionContext) -> ValidationResult:
        if ctx.agent_session is None:
            return ValidationResult(False, "Agent session is not available.")
        if input.action not in ("keep", "remove"):
            return ValidationResult(False, 'action must be "keep" or "remove".')
        return ValidationResult(True)

    async def check_permissions(self, input: ExitWorktreeInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Worktree exit allowed.")

    async def call(self, input: ExitWorktreeInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        session = ctx.agent_session
        assert session is not None

        wt_manager: WorktreeManager = session.worktree_manager
        wt_session = wt_manager.get_current_session()
        if wt_session is None:
            raise RuntimeError(
                "No-op: there is no active EnterWorktree session to exit. "
                "This tool only operates on worktrees created by EnterWorktree "
                "in the current session — it will not touch worktrees created "
                "manually or in a previous session. No filesystem changes were made."
            )

        action = input.action
        discard = input.discard_changes or False

        if action == "remove" and not discard:
            changes = count_worktree_changes(
                wt_session.worktree_path, wt_session.original_head_commit
            )
            if changes.uncommitted > 0 or changes.new_commits > 0:
                parts = []
                if changes.uncommitted > 0:
                    word = "file" if changes.uncommitted == 1 else "files"
                    parts.append(f"{changes.uncommitted} uncommitted {word}")
                if changes.new_commits > 0:
                    word = "commit" if changes.new_commits == 1 else "commits"
                    parts.append(f"{changes.new_commits} {word}")
                raise RuntimeError(
                    f"Worktree has {' and '.join(parts)}. "
                    "Removing will discard this work permanently. "
                    "Confirm with the user, then re-invoke with "
                    'discard_changes: true — or use action: "keep" '
                    "to preserve the worktree."
                )

        worktree_path = wt_session.worktree_path
        original_cwd = wt_session.original_cwd
        wt_name = wt_session.worktree_name

        try:
            await wt_manager.exit(wt_name, action=action, discard_changes=discard)
        except Exception as e:
            raise RuntimeError(f"Error exiting worktree: {e}") from e

        if action == "keep":
            return ToolResult(
                {
                    "worktree_path": str(worktree_path),
                    "original_cwd": str(original_cwd),
                    "preserved": True,
                }
            )

        return ToolResult(
            {
                "worktree_path": str(worktree_path),
                "original_cwd": str(original_cwd),
                "removed": True,
            }
        )
