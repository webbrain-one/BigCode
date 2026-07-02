from __future__ import annotations

from pydantic import BaseModel

from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy


class TaskCreateInput(BaseModel):
    title: str
    description: str = ""
    assignee: str = ""
    blocks: list[str] | None = None
    blocked_by: list[str] | None = None


class TaskCreateTool(BaseTool[TaskCreateInput, dict]):
    name = "TaskCreate"
    description = (
        "Create a shared task in the team's task board. "
        "Supports dependency tracking with blocks/blocked_by fields."
    )
    input_model = TaskCreateInput
    permission_category = "state"
    state_effect = "app_state"

    def __init__(self, team_manager, team_name, agent_name, backend_type=None):
        super().__init__()
        self._team_manager = team_manager
        self._team_name = team_name
        self._agent_name = agent_name
        self._backend_type = backend_type

    def is_enabled(self, ctx: ToolExecutionContext) -> bool:
        return self._team_manager is not None and self._team_manager.get_task_store(self._team_name) is not None

    def is_concurrency_safe(self, input: TaskCreateInput, ctx: ToolExecutionContext) -> bool:
        return False

    def is_read_only(self, input: TaskCreateInput, ctx: ToolExecutionContext) -> bool:
        return False

    async def validate_input(self, input: TaskCreateInput, ctx: ToolExecutionContext) -> ValidationResult:
        store = self._team_manager.get_task_store(self._team_name)
        if store is None:
            return ValidationResult(False, "Task store is not configured.")
        if not input.title.strip():
            return ValidationResult(False, "title must not be empty.")
        return ValidationResult(True)

    async def check_permissions(self, input: TaskCreateInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Task state update allowed.")

    async def call(self, input: TaskCreateInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        store = self._team_manager.get_task_store(self._team_name)
        assert store is not None

        task = store.create(
            title=input.title,
            description=input.description,
            assignee=input.assignee,
            blocks=input.blocks,
            blocked_by=input.blocked_by,
            created_by=getattr(ctx.agent_session, "teammate_name", None) or "",
        )

        return ToolResult(
            {
                "task": {
                    "id": task.id,
                    "title": task.title,
                    "status": task.status,
                    "assignee": task.assignee or "(unassigned)",
                }
            }
        )
