from __future__ import annotations

from pathlib import Path
from typing import Any

from bigcode.tasks import TaskStore, get_task_list_id
from bigcode.tools.base import ToolExecutionContext


TASK_TOOL_NAMES = {"TaskCreate", "TaskGet", "TaskList", "TaskUpdate"}


def resolve_task_store(ctx: ToolExecutionContext) -> tuple[TaskStore, str]:
    project_state_dir = _project_state_dir(ctx)
    if project_state_dir is None:
        raise RuntimeError("Project state directory is not available.")
    session = getattr(ctx, "agent_session", None)
    task_list_id = get_task_list_id(session) if session is not None else (ctx.session_id or "default")
    return TaskStore(project_state_dir), task_list_id


def has_task_store_context(ctx: ToolExecutionContext) -> bool:
    return _project_state_dir(ctx) is not None


def _project_state_dir(ctx: ToolExecutionContext) -> Path | None:
    project_state_dir = getattr(ctx, "project_state_dir", None)
    if project_state_dir:
        return Path(project_state_dir)
    session = getattr(ctx, "agent_session", None)
    config = getattr(session, "config", None)
    project_state_dir = getattr(config, "project_state_dir", None)
    return Path(project_state_dir) if project_state_dir else None
