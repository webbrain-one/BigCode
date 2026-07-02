from __future__ import annotations

from pydantic import BaseModel

from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy


class TaskUpdateInput(BaseModel):
    task_id: str
    status: str | None = None
    assignee: str | None = None
    description: str | None = None
    add_blocks: list[str] | None = None
    add_blocked_by: list[str] | None = None


VALID_STATUSES = {"pending", "in_progress", "completed", "blocked"}


class TaskUpdateTool(BaseTool[TaskUpdateInput, dict]):
    name = "TaskUpdate"
    description = (
        "Update a shared task's status, assignee, description, or dependencies. "
        "Use add_blocks/add_blocked_by to add dependency relations."
    )
    input_model = TaskUpdateInput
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

    def is_concurrency_safe(self, input: TaskUpdateInput, ctx: ToolExecutionContext) -> bool:
        return False

    def is_read_only(self, input: TaskUpdateInput, ctx: ToolExecutionContext) -> bool:
        return False

    async def validate_input(self, input: TaskUpdateInput, ctx: ToolExecutionContext) -> ValidationResult:
        store = self._team_manager.get_task_store(self._team_name)
        if store is None:
            return ValidationResult(False, "Task store is not configured.")
        if not input.task_id.strip():
            return ValidationResult(False, "task_id must not be empty.")
        if input.status and input.status not in VALID_STATUSES:
            return ValidationResult(False, f"status must be one of: {', '.join(sorted(VALID_STATUSES))}")
        return ValidationResult(True)

    async def check_permissions(self, input: TaskUpdateInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Task state update allowed.")

    async def call(self, input: TaskUpdateInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        store = self._team_manager.get_task_store(self._team_name)
        assert store is not None

        task = store.update(
            task_id=input.task_id,
            status=input.status,
            assignee=input.assignee,
            description=input.description,
            add_blocks=input.add_blocks,
            add_blocked_by=input.add_blocked_by,
        )

        if task is None:
            raise RuntimeError(f"Task '{input.task_id}' not found")

        return ToolResult({"task": task.to_dict()})
