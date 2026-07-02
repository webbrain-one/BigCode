from __future__ import annotations

import secrets
from typing import Optional

from pydantic import BaseModel, Field

from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy
from bigcode.worktree import validate_slug, WorktreeManager


class EnterWorktreeInput(BaseModel):
    name: Optional[str] = Field(
        default=None,
        description=(
            'Optional name for the worktree. Each "/"-separated segment may '
            "contain only letters, digits, dots, underscores, and dashes; "
            "max 64 chars total. A random name is generated if not provided."
        ),
    )


class EnterWorktreeTool(BaseTool[EnterWorktreeInput, dict]):
    name = "EnterWorktree"
    description = "Creates an isolated worktree (via git) and switches the session into it"
    input_model = EnterWorktreeInput
    permission_category = "write"
    state_effect = "workspace_write"
    should_defer = True

    def is_enabled(self, ctx: ToolExecutionContext) -> bool:
        return ctx.agent_session is not None and getattr(ctx.agent_session, "worktree_manager", None) is not None

    def is_concurrency_safe(self, input: EnterWorktreeInput, ctx: ToolExecutionContext) -> bool:
        return False

    def is_read_only(self, input: EnterWorktreeInput, ctx: ToolExecutionContext) -> bool:
        return False

    async def validate_input(self, input: EnterWorktreeInput, ctx: ToolExecutionContext) -> ValidationResult:
        if ctx.agent_session is None:
            return ValidationResult(False, "Agent session is not available.")
        return ValidationResult(True)

    async def check_permissions(self, input: EnterWorktreeInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Worktree creation allowed.")

    async def call(self, input: EnterWorktreeInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        session = ctx.agent_session
        assert session is not None

        wt_manager: WorktreeManager = session.worktree_manager
        if wt_manager.get_current_session() is not None:
            raise RuntimeError("Already in a worktree session")

        slug = input.name or f"wt-{secrets.token_hex(4)}"

        err = validate_slug(slug)
        if err:
            raise RuntimeError(f"Invalid worktree name: {err}")

        try:
            wt = await wt_manager.create(slug)
            wt_session = await wt_manager.enter(slug)
        except Exception as e:
            raise RuntimeError(f"Error creating worktree: {e}") from e

        branch_info = f" on branch {wt.branch}" if wt.branch else ""
        return ToolResult(
            {
                "worktree_path": str(wt_session.worktree_path),
                "branch": wt.branch,
                "name": slug,
            }
        )
