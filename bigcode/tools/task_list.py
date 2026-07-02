from __future__ import annotations

from pydantic import BaseModel

from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy


class TaskListInput(BaseModel):
    status: str | None = None
    assignee: str | None = None


class TaskListTool(BaseTool[TaskListInput, dict]):
    name = "TaskList"
    description = (
        "List all shared tasks in the team's task board. "
        "Optionally filter by status (pending/in_progress/completed/blocked) or assignee."
    )
    input_model = TaskListInput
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

    def is_concurrency_safe(self, input: TaskListInput, ctx: ToolExecutionContext) -> bool:
        return True

    def is_read_only(self, input: TaskListInput, ctx: ToolExecutionContext) -> bool:
        return True

    async def validate_input(self, input: TaskListInput, ctx: ToolExecutionContext) -> ValidationResult:
        store = self._team_manager.get_task_store(self._team_name)
        if store is None:
            return ValidationResult(False, "Task store is not configured.")
        return ValidationResult(True)

    async def check_permissions(self, input: TaskListInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Task read allowed.")

    async def call(self, input: TaskListInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        store = self._team_manager.get_task_store(self._team_name)
        assert store is not None

        tasks = store.list_tasks(status=input.status, assignee=input.assignee)

        return ToolResult({"tasks": [task.to_dict() for task in tasks]})
