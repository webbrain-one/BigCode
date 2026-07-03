from __future__ import annotations

from pydantic import BaseModel

from bigcode.teams import TeamError
from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy


class TeamDeleteInput(BaseModel):
    team_name: str


class TeamDeleteTool(BaseTool[TeamDeleteInput, dict]):
    name = "TeamDelete"
    description = (
        "Cleanup after integration only. Delete an Agent Team after the lead has "
        "already integrated teammate commits into the current workspace and verified "
        "the user-visible result. Terminates all pane processes, removes worktrees, "
        "cleans up mailbox and team directory. Requires all members to be idle. "
        "Do not call before integration because removed worktrees can no longer be used "
        "as the source for merging or cherry-picking teammate work."
    )
    input_model = TeamDeleteInput
    permission_category = "state"
    state_effect = "app_state"

    def is_enabled(self, ctx: ToolExecutionContext) -> bool:
        return ctx.agent_session is not None

    def is_concurrency_safe(self, input: TeamDeleteInput, ctx: ToolExecutionContext) -> bool:
        return False

    def is_read_only(self, input: TeamDeleteInput, ctx: ToolExecutionContext) -> bool:
        return False

    async def validate_input(self, input: TeamDeleteInput, ctx: ToolExecutionContext) -> ValidationResult:
        if ctx.agent_session is None:
            return ValidationResult(False, "Agent session is not available.")
        if not input.team_name.strip():
            return ValidationResult(False, "team_name must not be empty.")
        return ValidationResult(True)

    async def check_permissions(self, input: TeamDeleteInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Team deletion allowed.")

    async def call(self, input: TeamDeleteInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        session = ctx.agent_session
        assert session is not None

        try:
            session.team_manager.delete_team(input.team_name)
        except TeamError as e:
            raise RuntimeError(str(e)) from e
        except Exception as e:
            raise RuntimeError(f"Failed to delete team: {e}") from e

        if session.team_name == input.team_name:
            session.team_name = None
            session.teammate_name = None
            session.team_role = None
            session._inject_team_workflow_reminder()

        return ToolResult({"deleted": True, "team_name": input.team_name})
