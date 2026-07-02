from __future__ import annotations

from pydantic import BaseModel

from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy


class TaskGetInput(BaseModel):
    task_id: str


class TaskGetTool(BaseTool[TaskGetInput, dict]):
    name = "TaskGet"
    description = "Get details of a shared task by ID, including dependency information."
    input_model = TaskGetInput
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

    def is_concurrency_safe(self, input: TaskGetInput, ctx: ToolExecutionContext) -> bool:
        return True

    def is_read_only(self, input: TaskGetInput, ctx: ToolExecutionContext) -> bool:
        return True

    async def validate_input(self, input: TaskGetInput, ctx: ToolExecutionContext) -> ValidationResult:
        store = self._team_manager.get_task_store(self._team_name)
        if store is None:
            return ValidationResult(False, "Task store is not configured.")
        if not input.task_id.strip():
            return ValidationResult(False, "task_id must not be empty.")
        return ValidationResult(True)

    async def check_permissions(self, input: TaskGetInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Task read allowed.")

    async def call(self, input: TaskGetInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        store = self._team_manager.get_task_store(self._team_name)
        assert store is not None

        task = store.get(input.task_id)
        if task is None:
            raise RuntimeError(f"Task '{input.task_id}' not found")

        return ToolResult({"task": task.to_dict()})
