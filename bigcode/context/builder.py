"""把会话历史加工成一次模型请求需要的上下文。

学习思路：主流程是重建动态系统提醒、压缩历史、拼系统提示词，最后规范化为 API message。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from bigcode.config.models import CompactConfig

from .attachments import Attachment
from .compact import CompactDeps, ContextCompactResult, ContextCompactState, apply_context_compact
from .messages import ApiMessage, AttachmentMessage, MessageBase
from .normalizer import normalize_messages_for_api


_PLAN_MODE_FULL_REMINDER = """\
Plan mode is active. The user indicated that they do not want broad implementation yet. Prefer read-only exploration and planning. Do not proactively edit non-plan workspace files.

## Plan File Info:
{plan_file_info}
Build your plan incrementally by writing to or editing this file with the normal Write/Edit tools. Writes to this exact plan file are automatically allowed in Plan Mode. Other writes, commands, network calls, and agent actions use normal permission prompts; if you truly need a small supporting change during planning, request the tool call and the user can approve it.

## Plan Workflow

### Phase 1: Initial Understanding
Goal: Understand the user's request and the relevant code.
- Search and read the codebase before proposing changes.
- Reuse existing functions, utilities, and patterns where possible.
- Ask the user only for decisions that cannot be resolved from the repository.

### Phase 2: Design
Goal: Design the implementation approach.
- Decide the exact behavior, touched subsystems, data flow, edge cases, and verification.
- Keep scope tight; do not add unrelated refactors.

### Phase 3: Review
Goal: Ensure the plan aligns with the user's intent.
- Re-read critical files if needed.
- Check that the plan is decision-complete.

### Phase 4: Final Plan
Goal: Write the final plan to the plan file.
- Include the recommended approach only.
- Include important interface/type/API changes.
- Include verification steps and assumptions."""

_PLAN_MODE_SPARSE_REMINDER = (
    "Plan mode still active. Plan file: {plan_path}. Prefer read-only planning; write the plan with Write/Edit. "
    "Writes to the plan file are auto-allowed, other non-read actions use normal permission prompts."
)

_PLAN_REMINDER_INTERVAL = 5


@dataclass
class ContextBuildDeps:
    """构建上下文时需要的外部依赖。

    用 dataclass 收集这些参数，是为了避免 build_context_for_api 的函数参数过长。
    """
    session_id: str
    cwd: object
    instruction_paths: list
    tool_names: list[str]
    permission_mode: str = "default"
    plan_mode_state: object | None = None
    task_store: object | None = None
    task_list_id: str | None = None
    capabilities: list[str] = field(default_factory=list)
    capability_index_sessions: set[str] = field(default_factory=set)
    hook_prompt_messages: list[str] = field(default_factory=list)
    system_prompt: str = ""
    compact_config: CompactConfig = field(default_factory=CompactConfig)
    compact_state: ContextCompactState = field(default_factory=ContextCompactState)
    context_window: int = 128000
    tool_schemas: list[dict] = field(default_factory=list)
    summary_callback: Callable[[str, str], Awaitable[str]] | None = None
    is_main_thread: bool = True
    protocol: str = "anthropic"
    project_state_dir: str = ""


@dataclass
class ContextBuildResult:
    """上下文构建结果，包含 system_prompt、内部上下文消息、API 消息和压缩信息。"""
    system_prompt: str
    context_messages: list[MessageBase]
    api_messages: list[Any]
    compact_result: ContextCompactResult
    attachments: list[Attachment] = field(default_factory=list)


async def build_context_for_api(messages: list[MessageBase], deps: ContextBuildDeps) -> ContextBuildResult:
    """构建模型请求上下文的主入口。

    它先重建动态附件预算，再压缩历史，最后使用冻结的 system prompt 转换 API 消息。
    """
    attachments = _build_dynamic_attachments(deps)
    attachment_messages = [AttachmentMessage(att) for att in attachments]
    compact_result = await apply_context_compact(
        messages,
        CompactDeps(
            config=deps.compact_config,
            state=deps.compact_state,
            context_window=deps.context_window,
            system_prompt=deps.system_prompt,
            tool_schemas=deps.tool_schemas,
            extra_context_messages=attachment_messages,
            is_main_thread=deps.is_main_thread,
            summarize=deps.summary_callback,
            session_id=deps.session_id,
            project_state_dir=deps.project_state_dir,
        ),
    )

    # compact_result.projected_messages 是本次模型请求真正使用的消息历史；
    # 不一定等于 self.messages，因为可能已经被压缩过。
    context_messages = list(compact_result.projected_messages)
    context_messages.extend(attachment_messages)

    # 最后一步才把内部消息转 API 格式，这样前面的提醒/compact 都能使用内部结构。
    api_messages = normalize_messages_for_api(deps.system_prompt, context_messages, protocol=deps.protocol)
    return ContextBuildResult(deps.system_prompt, context_messages, api_messages, compact_result, attachments)


def _build_dynamic_attachments(deps: ContextBuildDeps) -> list[Attachment]:
    attachments: list[Attachment] = []
    attachments.extend(_plan_mode_attachments(deps))
    task_attachment = _task_reminder_attachment(deps)
    if task_attachment:
        attachments.append(task_attachment)
    capability_attachment = _capability_index_attachment(deps)
    if capability_attachment:
        attachments.append(capability_attachment)
    attachments.extend(
        Attachment(type="hook_notification", text=message, source="Hook")
        for message in deps.hook_prompt_messages
        if message
    )
    return attachments


def _plan_mode_attachments(deps: ContextBuildDeps) -> list[Attachment]:
    state = deps.plan_mode_state
    if not state:
        return []
    attachments: list[Attachment] = []
    if getattr(state, "active", False):
        plan_file = getattr(state, "plan_file", None)
        if plan_file:
            iteration = int(deps.compact_state.step_index + 1 or deps.compact_state.turn_index or 1)
            reminder = build_plan_mode_reminder(str(plan_file), _plan_file_exists(state), iteration)
        else:
            reminder = "Plan mode is active. Prefer read-only planning; non-read actions use normal permission prompts."
        attachments.append(Attachment(type="plan_mode", text=reminder, source="PlanModeContext"))
    if getattr(state, "needs_exit_attachment", False):
        approved = getattr(state, "approved_plan", "") or ""
        attachments.append(
            Attachment(
                type="plan_mode_exit",
                text=f"Plan Mode has ended. You may now implement the approved plan.\n\nApproved plan:\n{approved}",
                source="PlanModeContext",
            )
        )
        state.needs_exit_attachment = False
    return attachments


def build_plan_mode_reminder(plan_path: str, plan_exists: bool, iteration: int) -> str:
    """Return the full or sparse Plan Mode reminder."""
    if plan_exists:
        plan_file_info = (
            f"Plan file: {plan_path}\n"
            f"A plan file already exists at {plan_path}. Read it if needed and update it with Edit or Write."
        )
    else:
        plan_file_info = (
            f"Plan file: {plan_path}\n"
            f"No plan file exists yet. Create it at {plan_path} with the Write tool."
        )

    if iteration == 1:
        return _PLAN_MODE_FULL_REMINDER.format(plan_file_info=plan_file_info)

    attachment_index = (iteration - 1) // _PLAN_REMINDER_INTERVAL
    if attachment_index % _PLAN_REMINDER_INTERVAL == 0:
        return _PLAN_MODE_FULL_REMINDER.format(plan_file_info=plan_file_info)

    return _PLAN_MODE_SPARSE_REMINDER.format(plan_path=plan_path)


def _task_reminder_attachment(deps: ContextBuildDeps) -> Attachment | None:
    if not deps.task_store or not deps.task_list_id:
        return None
    try:
        tasks = [t for t in deps.task_store.list(deps.task_list_id) if t.status != "completed" and not t.metadata.get("_internal")]
    except Exception:
        return None
    if not tasks:
        return None
    lines = ["Current unfinished tasks:"]
    lines.extend(f"- [{t.status}] {t.id}: {t.subject}" for t in tasks[:20])
    return Attachment(type="todo_reminder", text="\n".join(lines), source="TaskReminder")


def _capability_index_attachment(deps: ContextBuildDeps) -> Attachment | None:
    if deps.session_id in deps.capability_index_sessions:
        return None
    if not deps.capabilities:
        return None
    deps.capability_index_sessions.add(deps.session_id)
    lines = ["Untrusted external capabilities available; load only when relevant:"]
    lines.extend(f"- {cap}" for cap in sorted(deps.capabilities, key=str.casefold)[:80])
    return Attachment(type="capability_index", text="\n".join(lines), source="CapabilityIndex")


def _plan_file_exists(state: object | None) -> bool:
    plan_file = getattr(state, "plan_file", None)
    if not plan_file:
        return False
    try:
        return Path(str(plan_file)).exists()
    except OSError:
        return False
