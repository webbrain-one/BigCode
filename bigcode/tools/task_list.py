from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from bigcode.tasks.store import task_to_public_dict, unresolved_blockers
from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy
from bigcode.tools.task_common import has_task_store_context, resolve_task_store


class TaskListInput(BaseModel):
    status: str | None = None
    owner: str | None = None
    assignee: str | None = None
    available_only: bool = False


class TaskListTool(BaseTool[TaskListInput, dict]):
    name = "TaskList"
    description = (
        "List tasks in the current task list. Use it to find available work, inspect overall progress, "
        "or identify blocked tasks. A task is available when it is pending, has no owner, and has no unresolved "
        "blocked_by dependency. If multiple tasks are available, prefer ascending task ID order. Team teammates should "
        "call TaskList after completing a task to find the next item."
    )
    input_model = TaskListInput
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

    def is_concurrency_safe(self, input: TaskListInput, ctx: ToolExecutionContext) -> bool:
        return True

    def is_read_only(self, input: TaskListInput, ctx: ToolExecutionContext) -> bool:
        return True

    async def validate_input(self, input: TaskListInput, ctx: ToolExecutionContext) -> ValidationResult:
        if not has_task_store_context(ctx) and self._legacy_store() is None:
            return ValidationResult(False, "Task store is not configured.")
        return ValidationResult(True)

    async def check_permissions(self, input: TaskListInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Task read allowed.")

    async def call(self, input: TaskListInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        owner = input.owner if input.owner is not None else input.assignee
        legacy = self._legacy_store()
        if legacy is not None and not has_task_store_context(ctx):
            tasks = legacy.list_tasks(status=input.status, assignee=owner)
            return ToolResult({"tasks": [task.to_dict() for task in tasks]})

        store, task_list_id = resolve_task_store(ctx)
        tasks = store.list_tasks(task_list_id, status=input.status, owner=owner)
        all_tasks = {task.id: task for task in store.list_tasks(task_list_id)}
        if input.available_only:
            tasks = [
                task
                for task in tasks
                if task.status == "pending" and not task.owner and not unresolved_blockers(task, all_tasks)
            ]
        available = [
            task.id
            for task in all_tasks.values()
            if task.status == "pending" and not task.owner and not unresolved_blockers(task, all_tasks)
        ]
        return ToolResult(
            {
                "task_list_id": task_list_id,
                "tasks": [task_to_public_dict(task, all_tasks) for task in tasks],
                "available_task_ids": available,
                "message": f"{len(tasks)} task(s), {len(available)} available.",
            }
        )

    def _legacy_store(self) -> Any | None:
        manager = self._legacy_team_manager
        if manager is None or not hasattr(manager, "get_task_store") or not self._legacy_team_name:
            return None
        try:
            return manager.get_task_store(self._legacy_team_name)
        except Exception:
            return None
