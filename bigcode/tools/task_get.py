from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from bigcode.tasks.store import task_to_public_dict
from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy
from bigcode.tools.task_common import has_task_store_context, resolve_task_store


class TaskGetInput(BaseModel):
    id: str | None = None
    task_id: str | None = None


class TaskGetTool(BaseTool[TaskGetInput, dict]):
    name = "TaskGet"
    description = (
        "Read a task by ID from the current task list. Use before updating when stale state is possible, "
        "and to inspect the full description, owner, dependencies, metadata, and current status."
    )
    input_model = TaskGetInput
    permission_category = "state"
    state_effect = "app_state"

    def __init__(self, team_manager: Any | None = None, team_name: str | None = None, agent_name: str | None = None, backend_type: str | None = None):
        super().__init__()
        self._legacy_team_manager = team_manager
        self._legacy_team_name = team_name
        self._legacy_agent_name = agent_name
        self._backend_type = backend_type

    def is_enabled(self, ctx: ToolExecutionContext) -> bool:
        return has_task_store_context(ctx) or self._legacy_store() is not None

    def is_concurrency_safe(self, input: TaskGetInput, ctx: ToolExecutionContext) -> bool:
        return True

    def is_read_only(self, input: TaskGetInput, ctx: ToolExecutionContext) -> bool:
        return True

    async def validate_input(self, input: TaskGetInput, ctx: ToolExecutionContext) -> ValidationResult:
        if not has_task_store_context(ctx) and self._legacy_store() is None:
            return ValidationResult(False, "Task store is not configured.")
        if not _task_id(input).strip():
            return ValidationResult(False, "id must not be empty.")
        return ValidationResult(True)

    async def check_permissions(self, input: TaskGetInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Task read allowed.")

    async def call(self, input: TaskGetInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        task_id = _task_id(input)
        legacy = self._legacy_store()
        if legacy is not None and not has_task_store_context(ctx):
            task = legacy.get(task_id)
            if task is None:
                raise RuntimeError(f"Task '{task_id}' not found")
            return ToolResult({"task": task.to_dict()})

        store, task_list_id = resolve_task_store(ctx)
        task = store.get_task(task_list_id, task_id)
        if task is None:
            raise RuntimeError(f"Task '{task_id}' not found")
        tasks = {item.id: item for item in store.list_tasks(task_list_id)}
        return ToolResult({"task_list_id": task_list_id, "task": task_to_public_dict(task, tasks)})

    def _legacy_store(self) -> Any | None:
        manager = self._legacy_team_manager
        if manager is None or not hasattr(manager, "get_task_store") or not self._legacy_team_name:
            return None
        try:
            return manager.get_task_store(self._legacy_team_name)
        except Exception:
            return None


def _task_id(input: TaskGetInput) -> str:
    return str(input.id or input.task_id or "").strip()
