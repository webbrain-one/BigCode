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
    active_skills: dict[str, str] = field(default_factory=dict)
    team_name: str | None = None
    team_role: str | None = None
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

    它先压缩已持久化的消息流，最后使用冻结的 system prompt 转换 API 消息。
    """
    compact_result = await apply_context_compact(
        messages,
        CompactDeps(
            config=deps.compact_config,
            state=deps.compact_state,
            context_window=deps.context_window,
            system_prompt=deps.system_prompt,
            tool_schemas=deps.tool_schemas,
            is_main_thread=deps.is_main_thread,
            summarize=deps.summary_callback,
            session_id=deps.session_id,
            project_state_dir=deps.project_state_dir,
        ),
    )

    # compact_result.projected_messages 是本次模型请求真正使用的消息历史；
    # 不一定等于 self.messages，因为可能已经被压缩过。
    context_messages = _apply_latest_attachment_semantics(list(compact_result.projected_messages))
    attachments = [
        message.attachment
        for message in context_messages
        if isinstance(message, AttachmentMessage)
    ]

    # 最后一步才把内部消息转 API 格式，这样前面的提醒/compact 都能使用内部结构。
    api_messages = normalize_messages_for_api(deps.system_prompt, context_messages, protocol=deps.protocol)
    return ContextBuildResult(deps.system_prompt, context_messages, api_messages, compact_result, attachments)


def build_dynamic_attachments(deps: ContextBuildDeps) -> list[Attachment]:
    attachments: list[Attachment] = []
    attachments.extend(_plan_mode_attachments(deps))
    attachments.append(_active_skills_attachment(deps))
    attachments.append(_team_workflow_attachment(deps))
    capability_attachment = _capability_index_attachment(deps)
    if capability_attachment:
        attachments.append(capability_attachment)
    attachments.extend(
        Attachment(type="hook_notification", text=message, source="Hook")
        for message in deps.hook_prompt_messages
        if message
    )
    return attachments


_SINGLETON_ATTACHMENT_TYPES = {
    "active_skills",
    "team_workflow",
    "plan_mode",
    "plan_mode_exit",
    "capability_index",
}


def _apply_latest_attachment_semantics(messages: list[MessageBase]) -> list[MessageBase]:
    """Keep append-only attachments in history while projecting current runtime state."""
    seen: set[tuple[str, str]] = set()
    kept_reversed: list[MessageBase] = []
    for message in reversed(messages):
        if isinstance(message, AttachmentMessage) and message.attachment.type in _SINGLETON_ATTACHMENT_TYPES:
            key = (message.attachment.type, message.attachment.source)
            if key in seen:
                continue
            seen.add(key)
            if not message.attachment.text.strip():
                continue
        kept_reversed.append(message)
    kept_reversed.reverse()
    return kept_reversed


def _active_skills_attachment(deps: ContextBuildDeps) -> Attachment:
    if not deps.active_skills:
        return Attachment(type="active_skills", text="", source="ActiveSkills", metadata={"active": False})
    parts = ["## Active Skills"]
    for name, body in deps.active_skills.items():
        parts.append(f"\n### Skill: {name}\n")
        parts.append(body)
    return Attachment(type="active_skills", text="\n".join(parts), source="ActiveSkills", metadata={"active": True})


def _team_workflow_attachment(deps: ContextBuildDeps) -> Attachment:
    if not (deps.team_name and deps.team_role == "lead"):
        return Attachment(type="team_workflow", text="", source="TeamWorkflow", metadata={"active": False})
    text = (
        "<team-workflow>\n"
        f"You are the lead of AgentTeam '{deps.team_name}'.\n"
        "Spawn teammates with Agent using both team_name and name.\n"
        "Agent without team_name is a one-shot subAgent, not a teammate.\n"
        "Coordinate teammates with SendMessage and <team-notification> reminders.\n"
        "Teammates may go idle after a turn; wake them with SendMessage.\n"
        "The user does not care about worktrees, branches, or AgentTeam internals; the user can only see final results that are integrated into your current workspace.\n"
        "A teammate worktree path, commit table, or branch name is internal coordination detail, not final delivery unless you are explaining a failure.\n"
        "Teammates deliver through their own worktrees and MUST commit any deliverable that should enter the user's result; the final staging and commit in the lead workspace belong to the user.\n"
        "As lead, integrate only: do not run `git add`, `git commit`, `git config`, or `git push` in the lead workspace.\n"
        "After a teammate reports `status=completed` and is idle, your default next step is Bash-based integration into the current workspace, not summarizing and not TeamDelete.\n"
        "Before integration, check the lead workspace with `git status --short`; if a merge, rebase, cherry-pick, or dirty state blocks integration, explain and handle that first.\n"
        "When a teammate reports a worktree, inspect the reported worktree_path first and check `git status --short`, `git branch --show-current`, and `git log --oneline --decorate -n 5` before integrating anything.\n"
        "Prefer git-based integration: if the teammate produced a usable branch or commit, use `git merge --no-commit` or `git cherry-pick --no-commit`/`git cherry-pick -n` before considering any file copy.\n"
        "After integration, verify the target files exist in your current workspace and are visible to the user.\n"
        "Do not call TeamDelete before integration; TeamDelete is cleanup after integration because it removes teammate worktrees.\n"
        "Do not copy files from a teammate worktree until you have confirmed there is no usable branch or commit to integrate.\n"
        "If expected deliverables do not appear in git status, check `git status --ignored=matching` or `git check-ignore -v`.\n"
        "If an ignored deliverable should be versioned, ask the teammate to commit it from their own worktree or copy the actual teammate file into the lead workspace and leave it unstaged for the user.\n"
        "Only fall back to file copies for ignored or uncommitted deliverables, or for outputs that clearly should not enter git history.\n"
        "Do not rebuild missing teammate deliverables directly in the lead workspace because a report was incomplete; integrate only from the teammate's actual worktree files or commit.\n"
        "If a teammate reports that `git status` failed because git metadata was not visible, treat that as a sandbox or worktree visibility problem and account for it explicitly.\n"
        "After verifying integration, call TeamDelete to clean up the team, then report to the user that changes are integrated into the current workspace and left for review/stage/commit.\n"
        "Do not use TaskOutput or TaskStop for teammates; those tools only manage background subAgents.\n"
        "Do not use shell sleep loops, transcript tailing, tmux/ps polling, or manual mailbox checks as the primary control flow.\n"
        "Assign work using repo-relative paths inside each teammate's worktree. Avoid absolute paths from the lead workspace.\n"
        "</team-workflow>"
    )
    return Attachment(type="team_workflow", text=text, source="TeamWorkflow", metadata={"active": True})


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
