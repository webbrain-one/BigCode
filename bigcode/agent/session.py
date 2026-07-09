"""AgentSession 是 BigCode 的主控制器。

学习思路：一次用户提问会进入 run_turn_stream()，它负责构造上下文、请求模型、执行工具、保存 transcript/snapshot，并在需要时继续下一轮模型调用。
"""
from __future__ import annotations

import asyncio
import os
import re
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from bigcode.agent.events import AgentEvent, ErrorEvent, StatusEvent, StreamEvent, ToolCompleted, TurnCompleted
from bigcode.agent.snapshot import SessionSnapshot, cleanup_old_sessions, load_session_snapshot, next_session_id, save_session_snapshot
from bigcode.config.models import ResolvedModel, RuntimeConfig
from bigcode.context.budget import ToolBudgetState, apply_tool_result_budget
from bigcode.context.builder import ContextBuildDeps, build_context_for_api, build_dynamic_attachments
from bigcode.context.compact import ContextCompactState
from bigcode.context.messages import (
    ApiMessage,
    AssistantMessage,
    AttachmentMessage,
    CompactRecordMessage,
    MessageBase,
    SystemPromptMessage,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    UserMessage,
    text_from_blocks,
)
from bigcode.context.normalizer import tool_run_result_to_message
from bigcode.context.system_prompt import build_environment_context, build_system_prompt
from bigcode.context.transcript import SessionState, Transcript
from bigcode.hooks import HookContext, HookEngine, LifecycleEvent
from bigcode.mcp import McpClientManager
from bigcode.memory import MemoryManager
from bigcode.memory.auto_memory import schedule_memory_extraction
from bigcode.models import (
    ClaudeCompatibleModelClient,
    StreamEnd,
    TextDelta,
    ThinkingComplete,
    ToolCallComplete,
    ToolCallStart,
    create_client,
)
from bigcode.plan import PlanModeState, PlanStore
from bigcode.skills import load_skills
from bigcode.skills.directory import register_skill_tools
from bigcode.skills.parser import substitute_arguments
from bigcode.subagents import AgentDef, AgentLoader, RunningSubagent, TaskManager, resolve_agent_tools, build_teammate_tools, format_task_notification
from bigcode.subagents.task_manager import RUNNING_SUBAGENT_DONE
from bigcode.tasks import TaskStore, get_task_list_id, sanitize_task_list_id
from bigcode.tools.artifacts import ArtifactStore
from bigcode.tools import ToolExecutionContext, ToolRegistry, ToolRunner, ToolRunResult, ToolUse, build_default_registry
from bigcode.tools.mcp import register_mcp_tools_from_capabilities
from bigcode.tools.permissions import ToolPermissionContext, PermissionRule
from bigcode.tools.read_file_state import ReadFileState
from bigcode.teams import TeamManager
from bigcode.utils.ids import new_id
from bigcode.worktree import WorktreeManager, build_worktree_notice, generate_worktree_name


TurnStopReason = Literal["end_turn", "max_steps", "unknown_tool_limit", "cancelled"]
AUTO_BACKGROUND_AFTER_SECONDS = 120.0


def _resolve_model_ref(input_model: str | None, definition_model: str | None, parent_model_ref: str) -> str:
    """Resolve model reference, filtering out 'inherit' sentinel value."""
    if input_model and input_model != "inherit":
        return input_model
    if definition_model and definition_model != "inherit":
        return definition_model
    return parent_model_ref


class AgentSession:
    """一次 BigCode 会话的完整状态和主流程。

    它把配置、消息历史、工具注册表、技能、MCP、任务和快照都串起来，是阅读本项目最重要的类。
    """
    def __init__(
        self,
        config: RuntimeConfig,
        *,
        session_id: str | None = None,
        model_ref: str | None = None,
        registry: ToolRegistry | None = None,
        non_interactive: bool = False,
        transcript_path: Path | None = None,
        persist_snapshot: bool = True,
        load_transcript: bool = True,
        abort_event: threading.Event | None = None,
        system_instruction: str | None = None,
        is_main_thread: bool = True,
        initial_messages: list[MessageBase] | None = None,
    ) -> None:
        """初始化会话状态。

        这里会尝试加载已有快照，创建工具运行器、技能注册表、MCP 管理器、transcript 和 artifact store。
        """
        explicit_model_ref = model_ref is not None
        self.config = config
        self.persist_snapshot = persist_snapshot
        self.is_main_thread = is_main_thread
        registry_provided = registry is not None

        # session_id 传进来通常表示“恢复旧会话”；能读到 snapshot 时优先复用旧状态，
        # 读不到时就按新会话处理。这样 resume 和新建会话走同一个初始化路径。
        if persist_snapshot and is_main_thread:
            cleanup_old_sessions(config.project_state_dir)
        snapshot = load_session_snapshot(config.project_state_dir, session_id) if session_id and persist_snapshot else None
        self.session_id = session_id or next_session_id(config.project_state_dir)
        env_task_list_id = os.environ.get("BIGCODE_TASK_LIST_ID", "").strip()
        self.task_list_id = (snapshot.task_list_id if snapshot else None) or env_task_list_id or config.task_default_list_id or self.session_id
        self.model_ref = model_ref or (snapshot.model if snapshot else None) or config.default_model_ref

        # 权限上下文会在 Plan Mode、resume 等流程中被修改，所以这里必须复制一份，
        # 不能直接拿 config.permission_context 原对象来改。
        self.permission_context = _clone_permission_context(config.permission_context)
        if snapshot and snapshot.permission_mode in {"default", "acceptEdits", "plan", "bypassPermissions", "dontAsk", "auto"}:
            self.permission_context.mode = snapshot.permission_mode

        self.base_workspace_roots = _dedupe_paths([*config.workspace_roots])
        self.effective_cwd = config.cwd
        self.effective_workspace_roots = list(self.base_workspace_roots)
        self.runtime_config = _config_with_runtime_paths(config, self.effective_cwd, self.effective_workspace_roots)
        self.worktree_manager = WorktreeManager(
            repo_root=str(config.repo_root),
            project_state_dir=str(config.project_state_dir),
            symlink_directories=config.worktree_symlink_directories,
        )
        restored_worktree = self.worktree_manager.restore_session() if is_main_thread else None
        if restored_worktree is not None:
            self.set_effective_cwd(Path(restored_worktree.worktree_path), include_workspace_root=True, save_snapshot=False)

        # 从权限规则推导沙箱配置。沙箱只在 Linux/WSL 上生效，
        # 且只包裹 Bash 命令。
        self.sandbox_config = None

        # registry 保存工具定义，runner 负责真正执行工具；二者分开后，
        # 子代理可以拿到“裁剪过的 registry”，但仍复用同一套执行逻辑。
        self.registry = registry or build_default_registry()
        self.runner = ToolRunner(self.registry)
        self.messages: list[MessageBase] = []
        self.compact_state = ContextCompactState(
            turn_index=snapshot.compact_turn_index if snapshot else 0,
            auto_compact_failures=snapshot.compact_auto_failures if snapshot else 0,
        )
        self.tool_budget_state = ToolBudgetState(
            seen_ids=set(snapshot.tool_budget_seen_ids) if snapshot else set(),
            replacements=dict(snapshot.tool_budget_replacements) if snapshot else {},
        )

        # 下面这些字段是 resume 时最需要恢复的会话状态：
        # 文件快照保护编辑安全，技能/验证命令则影响后续上下文提醒。
        self.read_file_state = ReadFileState.from_snapshot(snapshot.read_file_snapshots) if snapshot else ReadFileState()
        self.loaded_skills: set[str] = set(snapshot.loaded_skills if snapshot else [])
        self.active_skills: dict[str, str] = dict(snapshot.active_skills if snapshot else {})
        self.last_verification: dict[str, Any] | None = snapshot.last_verification if snapshot else None
        self.abort_event = abort_event or threading.Event()
        self.plan_state = PlanModeState()
        self.plan_store = PlanStore(config.plan_default_dir)
        if snapshot and snapshot.plan_state:
            self.plan_state.apply_snapshot(snapshot.plan_state)
        self._repair_plan_state_after_restore()
        self.task_manager = TaskManager()
        self.team_manager = TeamManager(
            project_state_dir=config.project_state_dir,
            worktree_manager=self.worktree_manager,
            trace_manager=None,
        )
        self.agent_loader = AgentLoader(
            str(config.cwd),
            enable_verification=config.enable_verification_agent,
            agent_roots=config.agent_roots,
            plugin_agents=config.plugin_agents,
        )
        self.agent_loader.load_all()
        self.skill_registry = load_skills(config.skill_roots, plugin_skills=config.plugin_skills)
        self.mcp_manager = McpClientManager(
            config.mcp_servers,
            enabled=config.mcp_enabled,
            log_dir=config.project_state_dir / "mcp-logs",
        )
        self.non_interactive = non_interactive
        self.approval_callback: Any | None = None
        self.plan_approval_callback: Any | None = None
        self.terminal_interaction_callback: Any | None = None
        self.approval_cache: dict[str, bool] = {}
        self.hook_engine = HookEngine(list(config.hooks))
        self._capability_index_sessions: set[str] = set()
        self.memory_manager = MemoryManager.for_config(config) if is_main_thread else None
        self._memory_tasks: set[asyncio.Task[None]] = set()
        self._mcp_discovery_task: asyncio.Task[list[str]] | None = None

        # transcript 是唯一可 replay 的事实源；snapshot 只作为会话列表和兼容缓存。
        self.transcript = Transcript(transcript_path or config.project_state_dir / "transcripts" / f"{self.session_id}.jsonl")
        self._last_state_metadata_payload: dict[str, Any] | None = None
        self.artifact_store = ArtifactStore(config.project_state_dir, self.session_id)
        self.team_name = snapshot.team_name if snapshot else None
        self.teammate_name = snapshot.teammate_name if snapshot else None
        self.team_role = snapshot.team_role if snapshot else None
        if session_id and load_transcript:
            replayed = self.transcript.replay()
            self.messages = replayed.messages
            self._apply_replayed_state(replayed.state, preserve_model_override=explicit_model_ref)
        self.coordinator_mode = False
        self.team_max_turns = 50
        teammate_agent_type = os.environ.get("BIGCODE_TEAM_AGENT_TYPE", "").strip() or None
        teammate_permission_mode = os.environ.get("BIGCODE_TEAM_PERMISSION_MODE", "").strip() or None
        teammate_max_turns = os.environ.get("BIGCODE_TEAM_MAX_TURNS", "").strip() or None
        if not self.team_name:
            env_team_name = os.environ.get("BIGCODE_TEAM_NAME", "").strip()
            env_teammate_name = os.environ.get("BIGCODE_TEAMMATE_NAME", "").strip()
            if env_team_name:
                self.team_name = env_team_name
                self.teammate_name = env_teammate_name or None
                self.team_role = os.environ.get("BIGCODE_TEAM_ROLE", "").strip() or "teammate"
                if not env_task_list_id and not (snapshot and snapshot.task_list_id):
                    self.task_list_id = sanitize_task_list_id(env_team_name)
        if self.team_name:
            pass
        if teammate_permission_mode in {"default", "acceptEdits", "plan", "bypassPermissions", "dontAsk", "auto"}:
            self.permission_context.mode = teammate_permission_mode
        self.runtime_config = replace(self.runtime_config, permission_context=self.permission_context)
        if teammate_max_turns and teammate_max_turns.isdigit():
            self.team_max_turns = max(1, int(teammate_max_turns))
        if self.team_name and self.team_role == "teammate" and not registry_provided:
            self._configure_teammate_registry(teammate_agent_type)
        if session_id and load_transcript:
            self._inject_resume_gap_reminder()
            self._inject_resume_memory_context()
        if initial_messages is not None:
            self.system_prompt = build_system_prompt(
                cwd=self.runtime_config.cwd,
                repo_root=self.config.repo_root,
                tool_names=[tool.name for tool in self.registry.list_tools()],
                instruction_paths=self.config.instruction_paths,
                role_instruction=system_instruction,
                permission_mode=self.permission_context.mode,
                memory_content=self.memory_manager.load_index_for_prompt() if self.memory_manager else "",
            ).render()
            self.append_messages(initial_messages, save_snapshot=False)
        else:
            system_prompt_message = next(
                (message for message in self.messages if isinstance(message, SystemPromptMessage)),
                None,
            )
            if system_prompt_message:
                self.system_prompt = system_prompt_message.prompt
                self._inject_runtime_environment_update_if_needed(system_prompt_message)
            elif snapshot and snapshot.system_prompt:
                self.system_prompt = snapshot.system_prompt
                system_prompt_message = SystemPromptMessage(self.system_prompt)
                self.append_message(system_prompt_message, save_snapshot=False)
            else:
                self.system_prompt = build_system_prompt(
                    cwd=self.runtime_config.cwd,
                    repo_root=self.config.repo_root,
                    tool_names=[tool.name for tool in self.registry.list_tools()],
                    instruction_paths=self.config.instruction_paths,
                    role_instruction=system_instruction,
                    permission_mode=self.permission_context.mode,
                    memory_content=self.memory_manager.load_index_for_prompt() if self.memory_manager else "",
                ).render()
                if self.coordinator_mode:
                    pass
                system_prompt_message = SystemPromptMessage(self.system_prompt)
                self.append_message(system_prompt_message, save_snapshot=False)
                environment = UserMessage(
                    build_environment_context(
                        config=self.runtime_config,
                        registry=self.registry,
                        model_ref=self.model_ref,
                        capabilities=self._capabilities(),
                    ),
                    is_meta=True,
                    origin="environment",
                )
                self.append_message(environment, save_snapshot=False)
        self._active_skill_message_uuid: str | None = None
        self._registered_skill_tools: dict[str, list[str]] = {}
        self._refresh_active_skill_message(save_snapshot=False)
        self._inject_team_workflow_reminder(save_snapshot=False)
        if self.team_name and self.team_role == "teammate":
            team = self.team_manager.get_team(self.team_name)
            if team is not None:
                member = team.get_member(self.session_id) or (team.get_member(self.teammate_name or "") if self.teammate_name else None)
                if member is not None and self.teammate_name is None:
                    self.teammate_name = member.name
                if self.teammate_name:
                    team.set_member_active(self.teammate_name, True)
                    team.save()
        self._refresh_runtime_and_sandbox()

    def _inject_runtime_environment_update_if_needed(self, system_prompt_message: SystemPromptMessage) -> None:
        """Append current runtime context when a loaded transcript has stale env data."""

        if self.team_role != "teammate":
            return
        expected_mode = f"Permission mode: {self.permission_context.mode}"
        expected_cwd = f"Working directory: {self.runtime_config.cwd}"
        prompt = system_prompt_message.prompt or ""
        if expected_mode in prompt and expected_cwd in prompt:
            return
        for message in self.messages:
            if not isinstance(message, UserMessage) or message.origin != "runtime-environment":
                continue
            text = text_from_blocks(message.content)
            if expected_mode in text and expected_cwd in text:
                return
        update = UserMessage(
            "Current teammate runtime context. This supersedes any stale environment "
            "details loaded from an older transcript.\n\n"
            + build_environment_context(
                config=self.runtime_config,
                registry=self.registry,
                model_ref=self.model_ref,
                capabilities=self._capabilities(),
            ),
            is_meta=True,
            origin="runtime-environment",
        )
        self.append_message(update)

    @property
    def model(self) -> ResolvedModel:
        """根据 model_ref 从配置表中取出当前模型。

        如果没有默认模型或模型名不存在，会提前报错，避免真正请求模型时才失败。
        """
        if not self.model_ref:
            raise RuntimeError("No default model configured. Add .bigcode/models.json and default_model.")
        model = self.config.models.get(self.model_ref)
        if not model:
            raise RuntimeError(f"Model {self.model_ref!r} is not configured.")
        return model

    def make_tool_context(self) -> ToolExecutionContext:
        """构造工具执行上下文。

        ToolRunner 不直接依赖 AgentSession，而是通过这个轻量对象拿 cwd、权限、任务、技能、MCP 等能力。
        """
        self._refresh_runtime_and_sandbox()
        # 这里没有复制状态对象，而是把同一批状态引用传给工具。
        # 所以工具更新 read_file_state、plan_state 等状态时，AgentSession 能立刻看到。
        return ToolExecutionContext(
            cwd=self.runtime_config.cwd,
            workspace_roots=_dedupe_paths([*self.effective_workspace_roots, self.config.project_state_dir]),
            permission_context=self.permission_context,
            read_file_state=self.read_file_state,
            abort_event=self.abort_event,
            session_id=self.session_id,
            is_non_interactive_session=self.non_interactive,
            plan_state=self.plan_state,
            plan_store=self.plan_store,
            skill_registry=self.skill_registry,
            mcp_manager=self.mcp_manager,
            agent_session=self,
            artifact_store=self.artifact_store,
            project_state_dir=self.config.project_state_dir,
            tool_registry=self.registry,
            approval_callback=self.approval_callback,
            plan_approval_callback=self.plan_approval_callback,
            terminal_interaction_callback=self.terminal_interaction_callback,
            approval_cache=self.approval_cache,
            sandbox_config=self.sandbox_config,
            hook_engine=self.hook_engine,
        )

    def _configure_teammate_registry(self, teammate_agent_type: str | None) -> None:
        if not self.team_name or self.team_role != "teammate":
            return
        team = self.team_manager.get_team(self.team_name)
        member = None
        backend_type = "in-process"
        if team is not None:
            member = team.get_member(self.session_id) or (team.get_member(self.teammate_name or "") if self.teammate_name else None)
            if member is not None:
                backend_type = member.backend_type or backend_type
        definition = _runtime_teammate_definition(self, teammate_agent_type)
        self.registry = build_teammate_tools(
            build_default_registry(),
            self.team_manager,
            self.team_name,
            self.session_id,
            self.teammate_name or "",
            backend_type=backend_type,
            definition=definition,
        )
        self.runner.registry = self.registry

    def _refresh_runtime_and_sandbox(self) -> None:
        self.runtime_config = replace(
            _config_with_runtime_paths(self.config, self.effective_cwd, self.effective_workspace_roots),
            permission_context=self.permission_context,
        )
        extra_allow_write, extra_allow_read = _team_sandbox_paths(self)
        self.sandbox_config = _init_sandbox_config(
            config=self.runtime_config,
            permission_context=self.permission_context,
            extra_allow_write=extra_allow_write,
            extra_allow_read=extra_allow_read,
        )

    def _apply_replayed_state(self, state: SessionState, *, preserve_model_override: bool) -> None:
        """Apply metadata replayed from the single transcript JSONL file."""
        seen = state.seen_metadata_types
        if "model_set" in seen and state.model and not preserve_model_override:
            self.model_ref = state.model
        if "task_list_id_set" in seen and state.task_list_id:
            self.task_list_id = state.task_list_id
        if "permission_mode_set" in seen and state.permission_mode in {"default", "acceptEdits", "plan", "bypassPermissions", "dontAsk", "auto"}:
            self.permission_context.mode = state.permission_mode
        if "cwd_set" in seen and state.cwd:
            include_workspace_root = Path(state.cwd).resolve(strict=False) != self.config.cwd.resolve(strict=False)
            self.set_effective_cwd(Path(state.cwd), include_workspace_root=include_workspace_root, save_snapshot=False)
        if "active_skills_set" in seen:
            self.active_skills = dict(state.active_skills)
        if "loaded_skill_added" in seen:
            self.loaded_skills = set(state.loaded_skills)
        if "last_verification_set" in seen:
            self.last_verification = dict(state.last_verification) if state.last_verification else None
        if "tool_budget_state_set" in seen:
            self.tool_budget_state = ToolBudgetState(
                seen_ids=set(state.tool_budget_seen_ids),
                replacements=dict(state.tool_budget_replacements),
            )
        if "read_file_state_snapshot" in seen:
            self.read_file_state = ReadFileState.from_snapshot(state.read_file_snapshots)
        if "plan_state_set" in seen:
            self.plan_state.apply_snapshot(state.plan_state)
        self._repair_plan_state_after_restore()
        if "compact_state_set" in seen:
            self.compact_state = ContextCompactState(
                turn_index=state.compact_turn_index,
                step_index=state.compact_step_index,
                snip_applied_turn=state.compact_snip_applied_turn,
                auto_compact_failures=state.compact_auto_failures,
            )
        if "team_state_set" in seen:
            self.team_name = state.team_name
            self.teammate_name = state.teammate_name
            self.team_role = state.team_role

    def _repair_plan_state_after_restore(self) -> None:
        if self.permission_context.mode == "plan":
            self.plan_state.active = True
            if not self.plan_state.pre_plan_permission_mode or self.plan_state.pre_plan_permission_mode == "plan":
                self.plan_state.pre_plan_permission_mode = "default"
            if not self.plan_state.plan_file:
                path = self.plan_store.get_path(self.session_id)
                self.plan_state.plan_file = str(path)
                self.plan_state.plan_slug = path.stem
            elif not self.plan_state.plan_slug:
                self.plan_state.plan_slug = Path(self.plan_state.plan_file).stem
        elif self.plan_state.active:
            self.plan_state.active = False

    def set_effective_cwd(
        self,
        cwd: Path,
        *,
        include_workspace_root: bool,
        save_snapshot: bool = True,
        announce: bool = False,
    ) -> None:
        """Update the cwd used by tools and prompts without mutating process cwd."""
        previous_cwd = self.effective_cwd
        resolved = cwd.expanduser().resolve(strict=False)
        roots = [resolved] if include_workspace_root else list(self.base_workspace_roots)
        self.effective_cwd = resolved
        self.effective_workspace_roots = _dedupe_paths(roots)
        self._refresh_runtime_and_sandbox()
        if announce:
            note = UserMessage(
                (
                    "<worktree-context>\n"
                    f"Working directory is now: {self.effective_cwd}\n"
                    f"Previous directory was: {previous_cwd}\n"
                    "Use the current worktree path for file reads and edits.\n"
                    "</worktree-context>"
                ),
                is_meta=True,
                origin="worktree-context",
            )
            self.append_message(note, save_snapshot=False)
        if save_snapshot:
            self._save_snapshot()

    async def start(self) -> None:
        """启动会话时的初始化动作。

        它启动后台 MCP discovery，并保存一次快照。
        """
        await self._run_hook_event(LifecycleEvent.STARTUP.value)
        await self._run_hook_event(LifecycleEvent.SESSION_START.value)
        self._start_mcp_discovery_background()
        self._save_snapshot()

    async def handle_command(self, line: str) -> bool:
        """Compatibility wrapper for tests and callers that used session-level slash commands."""
        from bigcode.ui.repl import BigCodeRepl

        return await BigCodeRepl(self).handle_command(line)

    async def _run_hook_event(self, event: str, *, message: str = "", error: str = "") -> None:
        try:
            await self.hook_engine.run_hooks(
                event,
                HookContext(
                    event_name=event,
                    message=message,
                    error=error,
                ),
            )
        except Exception:
            return

    async def shutdown(self) -> None:
        """Release external resources and mark unfinished background work as cancelled."""
        await self._run_hook_event(LifecycleEvent.SESSION_END.value)
        await self._run_hook_event(LifecycleEvent.SHUTDOWN.value)
        if self.team_role == "teammate" and self.teammate_name:
            try:
                TaskStore(self.config.project_state_dir).unassign_owner_tasks(
                    get_task_list_id(self),
                    [self.teammate_name],
                    "teammate shutdown",
                )
            except Exception:
                pass
        if self._mcp_discovery_task is not None:
            task = self._mcp_discovery_task
            self._mcp_discovery_task = None
            if task.done():
                try:
                    task.result()
                except Exception:
                    pass
            else:
                task.cancel()
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
        for task in list(self._memory_tasks):
            if task.done():
                self._memory_tasks.discard(task)
                continue
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            finally:
                self._memory_tasks.discard(task)
        await self.task_manager.cancel_all()
        try:
            await self.mcp_manager.close_all()
        except Exception:
            pass

    async def run_turn_stream(self, prompt: str, *, max_steps: int = 50) -> AsyncIterator[AgentEvent]:
        """执行一次用户输入，并以 AgentEvent 流形式产出进度和结果。

        一次 turn 可能包含多步：模型先回复工具调用，工具执行结果再回填给模型，直到模型输出最终文本或达到 max_steps。
        """
        def complete(
            stop_reason: TurnStopReason,
            *,
            provider_stop_reason: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> TurnCompleted:
            event_metadata = dict(metadata or {})
            if provider_stop_reason is not None:
                event_metadata["provider_stop_reason"] = provider_stop_reason
            return TurnCompleted(
                session_id=self.session_id,
                assistant_text=assistant_text,
                stop_reason=stop_reason,
                tool_result_count=len(tool_results),
                metadata=event_metadata,
            )

        yield StatusEvent(session_id=self.session_id, status="turn_started", metadata={"max_steps": max_steps})
        self.approval_cache.clear()
        self.compact_state.turn_index += 1
        if prompt:
            user_msg = UserMessage(prompt)
            self.append_message(user_msg)
        await self._run_hook_event(LifecycleEvent.TURN_START.value, message=prompt)
        assistant_text = ""
        tool_results: list[Any] = []
        injected_plan_reminders: set[tuple[str, str, str]] = set()
        consecutive_unknown_tools = 0
        turn_completed = False
        try:
            for step in range(max_steps):
                self.compact_state.step_index = step
                yield StatusEvent(session_id=self.session_id, status="model_request_started", metadata={"step": step})
                self._collect_mcp_discovery_background()
                self._inject_completed_subagent_notifications()
                self._inject_team_notifications()
                await self._run_hook_event(LifecycleEvent.PRE_SEND.value, message=prompt)
                hook_prompt_messages = self.hook_engine.get_prompt_messages()
                dynamic_deps = self._context_build_deps(hook_prompt_messages)
                for attachment in build_dynamic_attachments(dynamic_deps):
                    if not self._should_append_dynamic_attachment(attachment):
                        continue
                    dedupe_key = (attachment.type, attachment.source, attachment.text)
                    if attachment.type == "plan_mode" and dedupe_key in injected_plan_reminders:
                        continue
                    if attachment.type == "plan_mode":
                        injected_plan_reminders.add(dedupe_key)
                    attachment_msg = AttachmentMessage(attachment)
                    self.append_message(attachment_msg)

                # 每一步请求模型前都重新构建上下文，因为上一轮工具结果、动态提醒、
                # Plan Mode 状态等都可能刚刚变化。
                yield StatusEvent(session_id=self.session_id, status="compact_started", metadata={"step": step, "type": "auto"})
                budgeted_messages = apply_tool_result_budget(
                    self.messages,
                    self.tool_budget_state,
                    self.artifact_store,
                )
                self._append_session_state_metadata()
                built = await build_context_for_api(
                    budgeted_messages,
                    self._context_build_deps([]),
                )
                yield StatusEvent(
                    session_id=self.session_id,
                    status="compact_completed",
                    metadata={
                        "step": step,
                        "type": "auto",
                        "tokens_before": built.compact_result.tokens_before,
                        "tokens_after": built.compact_result.tokens_after,
                        "blocked": built.compact_result.blocked,
                    },
                )
                self._append_compact_records(built.compact_result.records_to_append)
                if built.compact_result.blocked:
                    message = (
                        "Context is too large after compaction "
                        f"({built.compact_result.utilization_after:.1%} of the model context window)."
                    )
                    yield StatusEvent(
                        session_id=self.session_id,
                        status="context_compaction_blocked",
                        metadata={"step": step, "tokens_before": built.compact_result.tokens_before, "tokens_after": built.compact_result.tokens_after},
                    )
                    raise RuntimeError(message)

                assistant: AssistantMessage | None = None
                async for item in self._request_model_stream(
                    built.system_prompt,
                    built.api_messages,
                    self.registry.schemas_for_model(),
                ):
                    if isinstance(item, AssistantMessage):
                        assistant = item
                    else:
                        yield item
                if assistant is None:
                    raise RuntimeError("Model stream ended without an assistant message.")

                yield StatusEvent(session_id=self.session_id, status="model_response_completed", metadata={"step": step})
                await self._run_hook_event(LifecycleEvent.POST_RECEIVE.value, message=text_from_blocks(assistant.content))
                self.append_message(assistant)
                text = text_from_blocks(assistant.content)
                if text:
                    assistant_text = text
                tool_uses = [ToolUse(block.id, block.name, block.input) for block in assistant.content if isinstance(block, ToolUseBlock)]
                if not tool_uses:
                    yield StatusEvent(
                        session_id=self.session_id,
                        status="turn_completed",
                        metadata={"stop_reason": "end_turn", "provider_stop_reason": assistant.stop_reason},
                    )
                    self._schedule_memory_extraction()
                    await self._run_hook_event(LifecycleEvent.TURN_END.value, message=assistant_text)
                    turn_completed = True
                    yield complete("end_turn", provider_stop_reason=assistant.stop_reason)
                    return
                # 模型请求工具时，不直接把结果返回给用户；先执行工具，再把 tool_result
                # 作为新的用户侧 meta 消息塞回 messages，让模型基于结果继续推理。
                step_results: list[ToolRunResult[Any]] = []
                tool_ctx = self.make_tool_context()
                async for item in self.runner.run_tool_uses(tool_uses, tool_ctx):
                    if isinstance(item, ToolRunResult):
                        step_results.append(item)
                        if item.metadata.get("unknown_tool") is True:
                            consecutive_unknown_tools += 1
                        else:
                            consecutive_unknown_tools = 0
                    else:
                        yield item
                if tool_ctx.force_turn_end:
                    tool_results.extend(step_results)
                    for result in step_results:
                        result_msg = tool_run_result_to_message(result)
                        self.append_message(result_msg)
                    self._schedule_memory_extraction()
                    await self._run_hook_event(LifecycleEvent.TURN_END.value, message=assistant_text)
                    turn_completed = True
                    yield complete("end_turn")
                    return
                tool_results.extend(step_results)
                for result in step_results:
                    result_msg = tool_run_result_to_message(result)
                    self.append_message(result_msg)
                if consecutive_unknown_tools >= 3:
                    message = "Stopping turn after 3 consecutive unknown tool calls."
                    yield ErrorEvent(
                        session_id=self.session_id,
                        message=message,
                        metadata={"limit": 3, "consecutive_unknown_tools": consecutive_unknown_tools},
                    )
                    await self._run_hook_event(LifecycleEvent.TURN_END.value, message=message)
                    turn_completed = True
                    yield complete(
                        "unknown_tool_limit",
                        metadata={"limit": 3, "consecutive_unknown_tools": consecutive_unknown_tools},
                    )
                    return
            yield StatusEvent(session_id=self.session_id, status="turn_max_steps", metadata={"max_steps": max_steps})
            self._schedule_memory_extraction()
            await self._run_hook_event(LifecycleEvent.TURN_END.value, message=assistant_text)
            turn_completed = True
            yield complete("max_steps", metadata={"max_steps": max_steps})
        except asyncio.CancelledError:
            self.abort_event.set()
            yield ErrorEvent(session_id=self.session_id, message="Operation cancelled")
            await self._run_hook_event(LifecycleEvent.ERROR.value, error="Operation cancelled")
            await self._run_hook_event(LifecycleEvent.TURN_END.value, message="Operation cancelled")
            turn_completed = True
            yield complete("cancelled")
            return
        except Exception as exc:
            await self._run_hook_event(LifecycleEvent.ERROR.value, error=str(exc))
            if not turn_completed:
                await self._run_hook_event(LifecycleEvent.TURN_END.value, message=str(exc))
            raise

    async def _request_model_stream(
        self,
        system_prompt: str,
        api_messages: list[Any],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[AgentEvent | AssistantMessage]:
        """请求模型流并收集成一条 AssistantMessage。"""
        text_parts: list[str] = []
        thinking_blocks: list[ThinkingBlock] = []
        tool_blocks: list[ToolUseBlock] = []
        stop_reason: str | None = None
        usage: dict[str, Any] = {}

        client = _create_model_client(self.model)
        async for event in client.stream(system_prompt, api_messages, tool_schemas):
            if isinstance(event, TextDelta):
                text_parts.append(event.text)
                yield StreamEvent(session_id=self.session_id, text=event.text)
            elif isinstance(event, ThinkingComplete):
                thinking_blocks.append(ThinkingBlock(thinking=event.thinking, signature=event.signature))
            elif isinstance(event, ToolCallStart):
                yield StatusEvent(
                    session_id=self.session_id,
                    status="model_tool_call_started",
                    metadata={"tool_use_id": event.id, "tool_name": event.name},
                )
            elif isinstance(event, ToolCallComplete):
                tool_blocks.append(ToolUseBlock(id=event.id, name=event.name, input=event.input))
            elif isinstance(event, StreamEnd):
                stop_reason = event.stop_reason
                usage = {
                    "input_tokens": event.input_tokens,
                    "output_tokens": event.output_tokens,
                    "cache_read_input_tokens": event.cache_read_input_tokens,
                    "cache_creation_input_tokens": event.cache_creation_input_tokens,
                }

        content = []
        content.extend(thinking_blocks)
        if text_parts:
            content.append(TextBlock(text="".join(text_parts)))
        content.extend(tool_blocks)
        yield AssistantMessage(content, model=self.model.ref, stop_reason=stop_reason, usage=usage)

    async def run_subagent(
        self,
        definition: AgentDef,
        prompt: str,
        *,
        model_ref: str | None = None,
        agent_id: str | None = None,
        is_background: bool = False,
        sidechain_transcript_path: Path | None = None,
        abort_event: threading.Event | None = None,
        initial_messages: list[MessageBase] | None = None,
    ) -> dict[str, Any]:
        """Run a subagent in the foreground until it finishes or is adopted."""
        running = await self.start_running_subagent(
            definition,
            prompt,
            model_ref=model_ref,
            agent_id=agent_id,
            is_background=is_background,
            sidechain_transcript_path=sidechain_transcript_path,
            abort_event=abort_event,
            initial_messages=initial_messages,
        )
        return await self._consume_running_subagent_foreground(
            running,
            definition,
            description=prompt.strip()[:120],
        )

    async def start_running_subagent(
        self,
        definition: AgentDef,
        prompt: str,
        *,
        model_ref: str | None = None,
        agent_id: str | None = None,
        is_background: bool = False,
        sidechain_transcript_path: Path | None = None,
        abort_event: threading.Event | None = None,
        initial_messages: list[MessageBase] | None = None,
    ) -> RunningSubagent:
        """Create one child session and one producer task for a subagent run."""
        if definition.isolation == "worktree":
            return await self._start_running_subagent_with_worktree(
                definition,
                prompt,
                model_ref=model_ref,
                agent_id=agent_id,
                is_background=is_background,
                sidechain_transcript_path=sidechain_transcript_path,
                abort_event=abort_event,
                initial_messages=initial_messages,
            )

        child_agent_id = agent_id or new_id(f"subagent_{definition.agent_type}")
        transcript_path = sidechain_transcript_path or self.config.project_state_dir / "transcripts" / f"{child_agent_id}.jsonl"
        child_abort_event = abort_event or (threading.Event() if is_background else self.abort_event)
        child = AgentSession(
            self.config,
            session_id=child_agent_id,
            model_ref=_resolve_model_ref(model_ref, definition.model, self.model_ref),
            registry=resolve_agent_tools(self.registry, definition, is_background=is_background),
            non_interactive=True,
            transcript_path=transcript_path,
            persist_snapshot=False,
            load_transcript=False,
            abort_event=child_abort_event,
            system_instruction=definition.system_prompt,
            is_main_thread=False,
            initial_messages=initial_messages,
        )
        self._configure_child_subagent(child, definition)

        return self._make_running_subagent(
            definition,
            prompt,
            child=child,
            agent_id=child_agent_id,
            abort_event=child_abort_event,
            sidechain_transcript_path=transcript_path,
            run_prompt="" if initial_messages is not None else prompt,
        )

    async def _start_running_subagent_with_worktree(
        self,
        definition: AgentDef,
        prompt: str,
        *,
        model_ref: str | None,
        agent_id: str | None,
        is_background: bool,
        sidechain_transcript_path: Path | None,
        abort_event: threading.Event | None,
        initial_messages: list[MessageBase] | None,
    ) -> RunningSubagent:
        wt_name = generate_worktree_name()
        wt = await self.worktree_manager.create(wt_name, "HEAD")
        child_agent_id = agent_id or new_id(f"subagent_{definition.agent_type}")
        worktree_notice = build_worktree_notice(str(self.effective_cwd), wt.path)
        child_prompt = f"{worktree_notice}\n\n{prompt}"
        transcript_path = sidechain_transcript_path or self.config.project_state_dir / "transcripts" / f"{child_agent_id}.jsonl"
        child_initial_messages = (
            [*initial_messages, UserMessage(worktree_notice, is_meta=True, origin="worktree")]
            if initial_messages is not None
            else None
        )

        child_config = _config_with_runtime_paths(self.config, Path(wt.path), [Path(wt.path)])
        child_abort_event = abort_event or (threading.Event() if is_background else self.abort_event)
        child = AgentSession(
            child_config,
            session_id=child_agent_id,
            model_ref=_resolve_model_ref(model_ref, definition.model, self.model_ref),
            registry=resolve_agent_tools(self.registry, definition, is_background=is_background),
            non_interactive=True,
            transcript_path=transcript_path,
            persist_snapshot=False,
            load_transcript=False,
            abort_event=child_abort_event,
            system_instruction=definition.system_prompt,
            is_main_thread=False,
            initial_messages=child_initial_messages,
        )
        child.worktree_manager = self.worktree_manager
        child.set_effective_cwd(Path(wt.path), include_workspace_root=True, save_snapshot=False)
        self._configure_child_subagent(child, definition)

        async def transform_turn_completed(event: TurnCompleted) -> TurnCompleted:
            cleanup = await self.worktree_manager.auto_cleanup(wt_name, wt.head_commit)
            if cleanup.kept:
                assistant_text = (
                    event.assistant_text.rstrip()
                    + f"\n\n[Worktree kept at {cleanup.path} on branch {cleanup.branch}]"
                ).lstrip()
                return replace(event, assistant_text=assistant_text)
            return event

        async def cleanup_on_error() -> None:
            await self.worktree_manager.auto_cleanup(wt_name, wt.head_commit)

        return self._make_running_subagent(
            definition,
            prompt,
            child=child,
            agent_id=child_agent_id,
            abort_event=child_abort_event,
            sidechain_transcript_path=transcript_path,
            run_prompt=child_prompt if initial_messages is None else "",
            transform_turn_completed=transform_turn_completed,
            cleanup_on_error=cleanup_on_error,
        )

    def _configure_child_subagent(self, child: "AgentSession", definition: AgentDef) -> None:
        child.permission_context.mode = _resolve_subagent_permission_mode(self.permission_context.mode, definition)
        child.task_list_id = self.task_list_id
        child.plan_store = self.plan_store
        child.skill_registry = self.skill_registry
        child.mcp_manager = self.mcp_manager
        child._capability_index_sessions = self._capability_index_sessions
        child.read_file_state = self.read_file_state.clone()

    def _make_running_subagent(
        self,
        definition: AgentDef,
        prompt: str,
        *,
        child: "AgentSession",
        agent_id: str,
        abort_event: threading.Event,
        sidechain_transcript_path: Path,
        run_prompt: str,
        transform_turn_completed: Any | None = None,
        cleanup_on_error: Any | None = None,
    ) -> RunningSubagent:
        running = RunningSubagent(
            agent_id=agent_id,
            agent_type=definition.agent_type,
            agent=child,
            prompt=prompt,
            events=asyncio.Queue(),
            producer_task=None,
            abort_event=abort_event,
            sidechain_transcript_path=sidechain_transcript_path,
        )

        async def produce() -> None:
            try:
                async for event in child.run_turn_stream(run_prompt, max_steps=definition.max_turns):
                    if isinstance(event, ToolCompleted):
                        running.tool_use_count += 1
                    elif isinstance(event, StreamEvent):
                        running.partial_text += event.text
                    elif isinstance(event, TurnCompleted):
                        if transform_turn_completed is not None:
                            event = await transform_turn_completed(event)
                        running.partial_text = event.assistant_text
                        running.stop_reason = event.stop_reason
                    await running.events.put(event)
                self._merge_child_written_snapshots(child)
            except asyncio.CancelledError:
                running.stop_reason = "cancelled"
                if cleanup_on_error is not None:
                    await cleanup_on_error()
                raise
            except BaseException as exc:
                running.exception = exc
                running.stop_reason = "error"
                if cleanup_on_error is not None:
                    await cleanup_on_error()
            finally:
                await running.events.put(RUNNING_SUBAGENT_DONE)

        running.producer_task = asyncio.create_task(produce())
        return running

    async def _consume_running_subagent_foreground(
        self,
        running: RunningSubagent,
        definition: AgentDef,
        *,
        description: str,
    ) -> dict[str, Any]:
        timeout = float(getattr(self, "subagent_auto_background_after_seconds", AUTO_BACKGROUND_AFTER_SECONDS))
        deadline = time.monotonic() + timeout if timeout > 0 else None
        try:
            while True:
                try:
                    if deadline is None:
                        item = await running.events.get()
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return self._adopt_running_subagent(running, definition, description)
                        item = await asyncio.wait_for(running.events.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    return self._adopt_running_subagent(running, definition, description)

                if item is RUNNING_SUBAGENT_DONE:
                    break
            if running.producer_task is not None:
                await running.producer_task
            if running.exception is not None:
                raise running.exception
            return {
                "agent_id": running.agent_id,
                "agent_type": running.agent_type,
                "content": running.partial_text,
                "total_tool_use_count": running.tool_use_count,
                "total_duration_ms": int((time.perf_counter() - running.started_at) * 1000),
                "total_tokens": _total_tokens(running.agent.messages),
                "stop_reason": running.stop_reason,
                "sidechain_transcript_path": str(running.sidechain_transcript_path),
            }
        except asyncio.CancelledError:
            if running.producer_task is not None and not running.producer_task.done():
                return self._adopt_running_subagent(running, definition, description)
            raise

    def _adopt_running_subagent(
        self,
        running: RunningSubagent,
        definition: AgentDef,
        description: str,
    ) -> dict[str, Any]:
        self._switch_running_subagent_to_background_tools(running, definition)
        task_id = self.task_manager.adopt_running(
            running,
            name=description or definition.agent_type,
            partial_result=running.partial_text,
        )
        return {
            "status": "async_launched",
            "agent_id": task_id,
            "subagent_id": running.agent_id,
            "agent_type": running.agent_type,
            "content": running.partial_text,
            "total_tool_use_count": running.tool_use_count,
            "total_duration_ms": int((time.perf_counter() - running.started_at) * 1000),
            "total_tokens": _total_tokens(running.agent.messages),
            "stop_reason": running.stop_reason,
            "sidechain_transcript_path": str(running.sidechain_transcript_path),
            "transcript_path": str(running.sidechain_transcript_path),
        }

    def _switch_running_subagent_to_background_tools(
        self,
        running: RunningSubagent,
        definition: AgentDef,
    ) -> None:
        registry = resolve_agent_tools(self.registry, definition, is_background=True)
        running.agent.registry = registry
        running.agent.runner.registry = registry

    async def start_background_subagent(
        self,
        definition: AgentDef,
        prompt: str,
        *,
        description: str,
        model_ref: str | None = None,
        initial_messages: list[MessageBase] | None = None,
    ) -> dict[str, Any]:
        """启动后台子代理并立即返回任务 ID。

        真正的子代理运行由 TaskManager 异步管理。
        """
        running = await self.start_running_subagent(
            definition,
            prompt,
            model_ref=model_ref,
            is_background=True,
            abort_event=threading.Event(),
            initial_messages=initial_messages,
        )
        task_id = self.task_manager.launch_running(running, name=description)
        return {
            "status": "async_launched",
            "agent_id": task_id,
            "subagent_id": running.agent_id,
            "agent_type": running.agent_type,
            "description": description,
            "prompt": prompt,
            "output_file": str(running.sidechain_transcript_path),
            "transcript_path": str(running.sidechain_transcript_path),
        }


    def _inject_completed_subagent_notifications(self) -> None:
        injected = False
        for task in self.task_manager.poll_completed():
            notification = format_task_notification(task)
            message = UserMessage(notification, is_meta=True, origin="task-notification")
            self.append_message(message, save_snapshot=False)
            injected = True
        if injected:
            self._save_snapshot()

    def _inject_team_notifications(self) -> None:
        injected = False
        if self.team_role == "lead":
            for notification in self.team_manager.drain_lead_mailbox():
                message = UserMessage(notification, is_meta=True, origin="team-notification")
                self.append_message(message, save_snapshot=False)
                injected = True
        elif self.team_name and self.teammate_name:
            mailbox = self.team_manager.get_mailbox(self.team_name)
            if mailbox:
                msgs = mailbox.consume(self.session_id)
                if msgs:
                    parts = [f'<team-notification team="{self.team_name}">']
                    for m in msgs:
                        parts.append(f"from={m.from_agent}: {m.content}")
                    parts.append("</team-notification>")
                    notification = "\n".join(parts)
                    message = UserMessage(notification, is_meta=True, origin="team-mailbox")
                    self.append_message(message, save_snapshot=False)
                    injected = True
        if injected:
            self._save_snapshot()

    def _merge_child_written_snapshots(self, child: "AgentSession") -> None:
        """把子代理写入文件后的快照合并回父会话。

        这样父会话后续编辑同一文件时，能知道最新磁盘状态来自子代理写入。
        """
        for snapshot in child.read_file_state.snapshots():
            if snapshot.source == "write":
                self.read_file_state.merge_written_snapshot(snapshot.path, snapshot)

    def _capabilities(self) -> list[str]:
        """生成要注入上下文的外部能力摘要，比如已注册技能和 MCP 状态。"""
        caps = self.skill_registry.capabilities()
        if self.config.mcp_enabled:
            if self.mcp_manager.fastmcp_available:
                sources = self.mcp_manager.server_summaries()
                if sources:
                    parts = [f"{name}: {desc}" for name, desc in sources]
                    caps.append("MCP servers: " + "; ".join(parts))
                else:
                    caps.append("MCP configured (no servers connected yet)")
            else:
                caps.append("MCP configured but FastMCP is not installed; MCP calls will report dependency_missing")
        return caps

    async def _sync_mcp_tools_to_registry(self) -> list[str]:
        """发现 MCP tools，并把它们注册成可被 Tool_Search 加载的动态工具。"""
        if not self.config.mcp_enabled or not self.mcp_manager.fastmcp_available:
            return []
        try:
            capabilities = await self.mcp_manager.discover()
        except Exception:
            return []
        added = register_mcp_tools_from_capabilities(self.registry, capabilities)
        ts_tool = self.registry.get("Tool_Search")
        if ts_tool and hasattr(ts_tool, "set_mcp_sources"):
            ts_tool.set_mcp_sources(self.mcp_manager.server_summaries())
        return added

    def _start_mcp_discovery_background(self) -> None:
        """Start silent MCP discovery without delaying session startup."""
        if not self.is_main_thread:
            return
        if not self.config.mcp_enabled or not self.mcp_manager.fastmcp_available:
            return
        if self._mcp_discovery_task is not None and not self._mcp_discovery_task.done():
            return
        try:
            self._mcp_discovery_task = asyncio.create_task(self._sync_mcp_tools_to_registry())
        except RuntimeError:
            self._mcp_discovery_task = None

    def _collect_mcp_discovery_background(self) -> None:
        """Observe completed MCP discovery tasks so exceptions stay silent."""
        task = self._mcp_discovery_task
        if task is None or not task.done():
            return
        self._mcp_discovery_task = None
        try:
            task.result()
        except Exception:
            return

    def model_protocol_label(self) -> str:
        """返回当前模型协议；配置错误时返回占位文本。"""
        if not self.model_ref:
            return "(none)"
        try:
            return self.model.protocol
        except Exception:
            return "(invalid)"

    def record_loaded_skill(self, name: str) -> None:
        """记录本会话已经加载过的技能，并保存快照。"""
        if name not in self.loaded_skills:
            self.loaded_skills.add(name)
            self._save_snapshot()

    def activate_skill(self, name: str, prompt_body: str) -> None:
        self.active_skills[name] = prompt_body
        self._refresh_active_skill_message()

    def clear_active_skills(self) -> None:
        if not self.active_skills:
            return
        self.active_skills.clear()
        self._refresh_active_skill_message()

    def active_skill_names(self) -> list[str]:
        return list(self.active_skills)

    def refresh_skill_registry(self) -> None:
        self.skill_registry = load_skills(self.config.skill_roots, plugin_skills=self.config.plugin_skills)

    def unregister_skill_directory_tools(self, skill_name: str) -> list[str]:
        names = self._registered_skill_tools.pop(skill_name, [])
        for tool_name in names:
            self.registry.unregister(tool_name)
        return names

    def unregister_all_skill_directory_tools(self) -> None:
        for skill_name in list(self._registered_skill_tools):
            self.unregister_skill_directory_tools(skill_name)

    def register_skill_directory_tools(self, skill_name: str) -> list[str]:
        skill = self.skill_registry.get(skill_name)
        if skill is None or not skill.is_directory:
            return []
        self.unregister_skill_directory_tools(skill_name)
        names = register_skill_tools(skill, self.registry)
        if names:
            self._registered_skill_tools[skill_name] = names
        return names

    async def invoke_skill(self, name: str, args: str = "") -> dict[str, Any]:
        skill = self.skill_registry.get(name)
        if skill is None:
            raise RuntimeError(f"Unknown skill: {name}")
        prompt = substitute_arguments(skill.prompt_body, args)
        self.record_loaded_skill(skill.name)
        self.activate_skill(skill.name, prompt)
        tool_names = self.register_skill_directory_tools(skill.name)
        if skill.mode == "inline":
            return {"status": "activated", "name": skill.name, "mode": skill.mode, "tools_registered": tool_names}
        definition = AgentDef(
            agent_type=f"skill-{skill.name}",
            when_to_use=skill.description,
            system_prompt="You are a focused skill executor. Complete the requested skill and return concise results.",
            tools=skill.allowed_tools or [],
            model=skill.model or "inherit",
            permission_mode="default",
            max_turns=50,
        )
        child_prompt = self._skill_fork_prompt(skill, prompt)
        result = await self.run_subagent(definition, child_prompt, model_ref=skill.model)
        return {
            "status": "completed",
            "name": skill.name,
            "mode": skill.mode,
            "tools_registered": tool_names,
            "result": result["content"],
            "agent_type": result["agent_type"],
            "stop_reason": result["stop_reason"],
        }

    def record_last_verification(self, *, command: str, exit_code: int | None) -> None:
        """记录最近一次看起来像测试/构建/检查的 Bash 命令及退出码。"""
        self.last_verification = {
            "command": command,
            "exit_code": exit_code,
            "timestamp": time.time(),
        }
        self._save_snapshot()

    def append_message(self, message: MessageBase, *, save_snapshot: bool = True) -> None:
        """Append one message to the transcript first, then memory.

        The transcript is the durable source of truth. If the write fails, the
        in-memory message list is left unchanged.
        """
        self.transcript.append_message(message)
        self.messages.append(message)
        if save_snapshot:
            self._save_snapshot()

    def append_messages(self, messages: list[MessageBase], *, save_snapshot: bool = True) -> None:
        """Append a batch of messages through the same durable path."""
        if not messages:
            return
        for message in messages:
            self.append_message(message, save_snapshot=False)
        if save_snapshot:
            self._save_snapshot()

    def _append_compact_records(self, records: list[CompactRecordMessage]) -> None:
        """把本轮新生成的压缩事件追加到 UI Context 和 transcript。"""
        self.append_messages(records)

    def _context_build_deps(self, hook_prompt_messages: list[str]) -> ContextBuildDeps:
        return ContextBuildDeps(
            session_id=self.session_id,
            cwd=self.effective_cwd,
            instruction_paths=self.config.instruction_paths,
            tool_names=[tool.name for tool in self.registry.list_tools()],
            permission_mode=self.permission_context.mode,
            plan_mode_state=self.plan_state,
            active_skills=dict(self.active_skills),
            team_name=self.team_name,
            team_role=self.team_role,
            capabilities=self._capabilities(),
            capability_index_sessions=self._capability_index_sessions,
            hook_prompt_messages=hook_prompt_messages,
            system_prompt=self.system_prompt,
            compact_config=self.config.compact,
            compact_state=self.compact_state,
            context_window=self.model.context_window or 128000,
            tool_schemas=self.registry.schemas_for_model(),
            summary_callback=self._summarize_context,
            is_main_thread=self.is_main_thread,
            protocol=self.model.protocol,
            project_state_dir=str(self.config.project_state_dir),
            task_list_id=self.task_list_id,
            messages=list(self.messages),
            include_empty_singleton_attachments=True,
        )

    def _should_append_dynamic_attachment(self, attachment: Any) -> bool:
        text = str(getattr(attachment, "text", "")).strip()
        key = (getattr(attachment, "type", ""), getattr(attachment, "source", ""))
        if text:
            if key[0] in {"active_skills", "team_workflow", "plan_mode", "plan_mode_exit", "capability_index", "task_reminder"}:
                for message in reversed(self.messages):
                    if not isinstance(message, AttachmentMessage):
                        continue
                    if (message.attachment.type, message.attachment.source) != key:
                        continue
                    return message.attachment.text.strip() != text
            return True
        key = (getattr(attachment, "type", ""), getattr(attachment, "source", ""))
        for message in reversed(self.messages):
            if not isinstance(message, AttachmentMessage):
                continue
            if (message.attachment.type, message.attachment.source) != key:
                continue
            return bool(message.attachment.text.strip())
        return False

    def _inject_resume_gap_reminder(self) -> None:
        """提醒模型恢复旧会话时重新验证磁盘状态。"""
        if not self.messages:
            return
        latest = max((msg.timestamp for msg in self.messages if isinstance(msg, MessageBase)), default=0.0)
        if latest <= 0 or time.time() - latest < 24 * 60 * 60:
            return
        reminder = UserMessage(
            (
                "This session is being resumed after more than 24 hours. "
                "Files in the workspace may have changed since the previous activity. "
                "Before relying on old file contents or making edits, re-read the relevant files."
            ),
            is_meta=True,
            origin="resume",
        )
        self.append_message(reminder, save_snapshot=False)

    def _inject_resume_memory_context(self) -> None:
        """Add current long-term memory index when resuming a frozen prompt."""
        if not self.memory_manager:
            return
        memory = self.memory_manager.load_index_for_prompt()
        if not memory:
            return
        message = UserMessage(
            (
                "# Long-Term Memory\n\n"
                "The following memory index was loaded while resuming this session. "
                "Use it when relevant, and verify project facts against files before making edits.\n\n"
                + memory
            ),
            is_meta=True,
            origin="memory",
        )
        self.append_message(message, save_snapshot=False)

    def _schedule_memory_extraction(self) -> None:
        """Run long-term memory extraction in the background after a completed turn."""
        if not self.is_main_thread or not self.memory_manager:
            return
        try:
            task = schedule_memory_extraction(
                self.memory_manager,
                client_factory=lambda: _create_model_client(self.model),
                protocol=self.model.protocol,
                messages=self.messages,
            )
        except Exception:
            return
        if task is None:
            return
        self._memory_tasks.add(task)
        task.add_done_callback(lambda done: self._memory_tasks.discard(done))

    async def _summarize_context(self, compact_type: str, content: str) -> str:
        """用独立模型请求生成 Collapse/Auto Compact 摘要。"""
        if compact_type == "collapse":
            instruction = (
                "Create a concise context-collapse summary. Preserve user intent, active goals, "
                "tool calls and results that still matter, file paths and edits, exact relevant "
                "errors, decisions, current state, and pending work."
            )
        else:
            instruction = (
                "You are summarizing a conversation that has exceeded the context window. "
                "Your summary will become the ONLY context the model has about the earlier conversation.\n\n"
                "Generate your response in TWO phases:\n\n"
                "Phase 1 — <analysis>\n"
                "Think through the conversation systematically. Identify:\n"
                "- What the user is trying to accomplish\n"
                "- Key technical decisions and their rationale\n"
                "- Files touched and why\n"
                "- Errors encountered and root causes\n"
                "- What has been completed vs. what remains\n"
                "- The user's explicit preferences and constraints\n\n"
                "Phase 2 — <summary>\n"
                "Based on your analysis, produce a structured summary with these 9 sections:\n\n"
                "1. Primary Request and Intent\n"
                "   What the user wants to achieve. Be specific.\n\n"
                "2. Key Technical Concepts\n"
                "   Important technologies, patterns, libraries, or architectural decisions discussed.\n\n"
                "3. Files and Code Sections\n"
                "   List every file path mentioned. Include key code snippets, function signatures, "
                "or configuration values that were read or modified.\n\n"
                "4. Errors and Fixes\n"
                "   Every error encountered, its root cause, and how it was resolved. Preserve exact "
                "error messages when available.\n\n"
                "5. Problem-Solving Approach\n"
                "   The reasoning and methodology used to tackle the problem.\n\n"
                "6. All User Messages\n"
                "   Preserve the user's original words whenever possible. Verbatim quotes are preferred "
                "over paraphrasing — the user's exact phrasing conveys intent, preferences, and tone "
                "that summarization loses. If space is limited, prioritize recent messages.\n\n"
                "7. Pending Tasks\n"
                "   What has NOT been done yet. Explicit TODOs, unfinished work, or deferred decisions.\n\n"
                "8. Current Work\n"
                "   The most detailed section. What was being done in the most recent turns — active "
                "tool calls, in-progress edits, recent decisions, and the immediate next step.\n\n"
                "9. Possible Next Steps\n"
                "   What the model should consider doing next when the conversation resumes.\n\n"
                "Output format:\n"
                "<analysis>\n"
                "... (your internal analysis — this will be discarded)\n"
                "</analysis>\n\n"
                "<summary>\n"
                "... (the 9-section summary — this will be kept)\n"
                "</summary>"
            )
        messages: list[Any]
        if self.model.protocol == "openai":
            messages = [{"role": "user", "content": content}]
        else:
            messages = [ApiMessage(role="user", content=[{"type": "text", "text": content}])]
        assistant: AssistantMessage | None = None
        async for item in self._request_model_stream(instruction, messages, []):
            if isinstance(item, AssistantMessage):
                assistant = item
        if assistant is None:
            return ""
        full_text = text_from_blocks(assistant.content).strip()
        if compact_type == "auto":
            match = re.search(r"<summary>(.*?)</summary>", full_text, re.DOTALL)
            if match:
                return match.group(1).strip()
        return full_text

    def _state_metadata_payload(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "cwd": str(self.effective_cwd),
            "repo_root": str(self.config.repo_root),
            "model": self.model_ref,
            "permission_mode": self.permission_context.mode,
            "task_list_id": self.task_list_id,
            "read_file_snapshots": self.read_file_state.to_snapshot(),
            "loaded_skills": sorted(self.loaded_skills),
            "active_skills": dict(self.active_skills),
            "last_verification": self.last_verification,
            "compact_auto_failures": self.compact_state.auto_compact_failures,
            "compact_turn_index": self.compact_state.turn_index,
            "compact_step_index": self.compact_state.step_index,
            "compact_snip_applied_turn": self.compact_state.snip_applied_turn,
            "tool_budget_seen_ids": sorted(self.tool_budget_state.seen_ids),
            "tool_budget_replacements": dict(self.tool_budget_state.replacements),
            "team_name": self.team_name,
            "teammate_name": self.teammate_name,
            "team_role": self.team_role,
            "plan_state": self.plan_state.to_snapshot(),
        }

    def _append_session_state_metadata(self) -> None:
        transcript = getattr(self, "transcript", None)
        if transcript is None:
            return
        payload = self._state_metadata_payload()
        if payload == self._last_state_metadata_payload:
            return
        transcript.append_metadata("session_state_snapshot", payload)
        self._last_state_metadata_payload = payload

    def _save_snapshot(self) -> None:
        """Persist recoverable state to transcript metadata and snapshot cache."""
        self._append_session_state_metadata()
        if not self.persist_snapshot:
            return
        save_session_snapshot(
            self.config.project_state_dir,
            SessionSnapshot(
                session_id=self.session_id,
                cwd=str(self.effective_cwd),
                repo_root=str(self.config.repo_root),
                model=self.model_ref,
                permission_mode=self.permission_context.mode,
                task_list_id=self.task_list_id,
                transcript_path=str(self.transcript.path),
                message_count=len(self.messages),
                read_file_snapshots=self.read_file_state.to_snapshot(),
                loaded_skills=sorted(self.loaded_skills),
                active_skills=dict(self.active_skills),
                last_verification=self.last_verification,
                system_prompt=self.system_prompt,
                compact_auto_failures=self.compact_state.auto_compact_failures,
                compact_turn_index=self.compact_state.turn_index,
                tool_budget_seen_ids=sorted(self.tool_budget_state.seen_ids),
                tool_budget_replacements=dict(self.tool_budget_state.replacements),
                team_name=self.team_name,
                teammate_name=self.teammate_name,
                team_role=self.team_role,
                plan_state=self.plan_state.to_snapshot(),
            ),
        )

    def _refresh_active_skill_message(self, *, save_snapshot: bool = True) -> None:
        self._active_skill_message_uuid = None
        if save_snapshot:
            self._save_snapshot()

    def _inject_team_workflow_reminder(self, *, save_snapshot: bool = True) -> None:
        if save_snapshot:
            self._save_snapshot()

    def _skill_fork_prompt(self, skill: Any, prompt: str) -> str:
        if skill.context == "none":
            return prompt
        history = [msg for msg in self.messages if isinstance(msg, (UserMessage, AssistantMessage))]
        content_messages = [msg for msg in history if getattr(msg, "content", None)]
        if skill.context == "recent":
            relevant = content_messages[-5:]
            summary = []
            for message in relevant:
                role = "User" if isinstance(message, UserMessage) else "Assistant"
                text = text_from_blocks(message.content)[:300]
                if text:
                    summary.append(f"{role}: {text}")
            if not summary:
                return prompt
            return "## Recent conversation\n\n" + "\n\n".join(summary) + "\n\n" + prompt
        summary = []
        for message in content_messages:
            role = "User" if isinstance(message, UserMessage) else "Assistant"
            text = text_from_blocks(message.content)[:200]
            if not text:
                continue
            if len(text_from_blocks(message.content)) > 200:
                text += "..."
            summary.append(f"{role}: {text}")
        if not summary:
            return prompt
        return "## Previous conversation summary\n\n" + "\n\n".join(summary) + "\n\n" + prompt


def _clone_permission_context(ctx: ToolPermissionContext) -> ToolPermissionContext:
    """复制权限上下文，避免会话运行时修改污染全局配置对象。"""
    return ToolPermissionContext(
        mode=ctx.mode,
        always_allow=[PermissionRule(**rule.__dict__) for rule in ctx.always_allow],
        always_deny=[PermissionRule(**rule.__dict__) for rule in ctx.always_deny],
        always_ask=[PermissionRule(**rule.__dict__) for rule in ctx.always_ask],
        should_avoid_permission_prompts=ctx.should_avoid_permission_prompts,
    )


def _create_model_client(model: ResolvedModel) -> Any:
    """创建模型客户端；测试替换旧 complete 客户端时自动适配成流式接口。"""
    if getattr(ClaudeCompatibleModelClient, "__module__", "") != "bigcode.models.claude_compatible":
        return _CompleteClientAdapter(ClaudeCompatibleModelClient(model))
    return create_client(model)


class _CompleteClientAdapter:
    """把旧 complete() 客户端适配成 stream()，用于保留旧测试和扩展兼容性。"""

    def __init__(self, client: Any) -> None:
        self.client = client

    async def stream(
        self,
        system_prompt: str,
        messages: list[Any],
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        response = await self.client.complete(system_prompt, messages, tools or [])
        usage = response.message.usage or {}
        for block in response.message.content:
            if isinstance(block, TextBlock):
                yield TextDelta(text=block.text)
            elif isinstance(block, ThinkingBlock):
                yield ThinkingComplete(thinking=block.thinking, signature=block.signature)
            elif isinstance(block, ToolUseBlock):
                yield ToolCallStart(id=block.id, name=block.name)
                yield ToolCallComplete(id=block.id, name=block.name, input=block.input)
        yield StreamEnd(
            stop_reason=response.message.stop_reason,
            input_tokens=usage.get("input_tokens", 0) if isinstance(usage.get("input_tokens"), int) else 0,
            output_tokens=usage.get("output_tokens", 0) if isinstance(usage.get("output_tokens"), int) else 0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        )


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for path in paths:
        resolved = path.resolve(strict=False)
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(resolved)
    return out


def _config_with_runtime_paths(config: RuntimeConfig, cwd: Path, workspace_roots: list[Path]) -> RuntimeConfig:
    return replace(config, cwd=cwd, workspace_roots=_dedupe_paths(workspace_roots))


def _team_sandbox_paths(session: AgentSession) -> tuple[list[Path], list[Path]]:
    extra_write, extra_read = _linked_git_metadata_sandbox_paths(getattr(session, "effective_cwd", Path(session.config.cwd)))

    if getattr(session, "team_role", None) != "lead" or not getattr(session, "team_name", None):
        return extra_write, extra_read

    repo_root = getattr(session.config, "repo_root", None)
    if repo_root is None:
        return extra_write, extra_read

    read_roots: list[Path] = [session.config.project_state_dir / "worktrees", *extra_read]
    team_manager = getattr(session, "team_manager", None)
    if team_manager is not None:
        team = team_manager.get_team(session.team_name)
        if team is not None:
            for member in team.members:
                if member.worktree_path:
                    read_roots.append(Path(member.worktree_path))

    write_roots = [Path(repo_root), *extra_write]
    return _dedupe_paths(write_roots), _dedupe_paths(read_roots)


def _linked_git_metadata_sandbox_paths(cwd: Path) -> tuple[list[Path], list[Path]]:
    gitdir, commondir = _resolve_linked_git_metadata_paths(cwd)
    if gitdir is None:
        return [], []

    read_roots = [gitdir]
    if commondir is not None:
        read_roots.append(commondir)
    return [gitdir], _dedupe_paths(read_roots)


def _resolve_linked_git_metadata_paths(cwd: Path) -> tuple[Path | None, Path | None]:
    git_file = cwd / ".git"
    try:
        if not git_file.is_file():
            return None, None
        content = git_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None, None

    if not content.startswith("gitdir:"):
        return None, None

    gitdir_text = content.split(":", 1)[1].strip()
    if not gitdir_text:
        return None, None

    gitdir = Path(gitdir_text)
    if not gitdir.is_absolute():
        gitdir = (cwd / gitdir).resolve(strict=False)
    else:
        gitdir = gitdir.resolve(strict=False)

    commondir = gitdir
    commondir_file = gitdir / "commondir"
    try:
        if commondir_file.exists():
            commondir_text = commondir_file.read_text(encoding="utf-8").strip()
            if commondir_text:
                commondir_path = Path(commondir_text)
                if commondir_path.is_absolute():
                    commondir = commondir_path.resolve(strict=False)
                else:
                    commondir = (gitdir / commondir_path).resolve(strict=False)
    except OSError:
        commondir = gitdir

    return gitdir, commondir


def _total_tokens(messages: list[MessageBase]) -> int:
    """从 AssistantMessage.usage 中累加 token 数，用于子代理结果统计。"""
    total = 0
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        for value in message.usage.values():
            if isinstance(value, int):
                total += value
    return total


def _resolve_subagent_permission_mode(parent_mode: str, definition: AgentDef) -> str:
    """决定子代理继承或覆盖哪种权限模式。

    父会话如果已经放宽权限，子代理也继承；否则使用子代理定义中的 permission_mode。
    """
    if parent_mode in {"bypassPermissions", "acceptEdits", "auto"}:
        return parent_mode
    return definition.permission_mode if definition.permission_mode != "default" else "auto"


def _runtime_teammate_definition(session: AgentSession, teammate_agent_type: str | None) -> AgentDef:
    if teammate_agent_type:
        definition = session.agent_loader.get(teammate_agent_type)
        if definition is not None:
            return definition
    return AgentDef(
        agent_type=teammate_agent_type or "fork",
        when_to_use="Runtime teammate definition",
        system_prompt=getattr(session, "system_prompt", ""),
        disallowed_tools=[],
        model="inherit",
        permission_mode=session.permission_context.mode,
        max_turns=session.team_max_turns,
        source="fork",
    )


# ---------------------------------------------------------------------------
# Sandbox initialization
# ---------------------------------------------------------------------------


def _init_sandbox_config(
    *,
    config: RuntimeConfig,
    permission_context: ToolPermissionContext,
    extra_allow_write: list[Path] | None = None,
    extra_allow_read: list[Path] | None = None,
) -> Any | None:
    """Derive effective sandbox config from permission rules. Returns None if disabled."""
    if config.sandbox_config is None:
        return None
    from bigcode.sandbox import check_dependencies, derive_sandbox_config, detect_platform

    platform = detect_platform()
    if platform not in ("linux", "wsl"):
        if config.sandbox_config.fail_if_unavailable:
            raise SystemExit(
                f"sandbox.enabled is set but {platform} is not supported "
                f"(requires Linux or WSL2)."
            )
        return None

    deps = check_dependencies()
    if deps.errors:
        if config.sandbox_config.fail_if_unavailable:
            raise SystemExit(
                f"sandbox.enabled is set but dependencies are missing: "
                f"{', '.join(deps.errors)}"
            )
        return None

    import tempfile
    return derive_sandbox_config(
        permission_context=permission_context,
        sandbox_config=config.sandbox_config,
        cwd=config.cwd,
        workspace_roots=config.workspace_roots,
        config_roots=config.config_roots,
        skill_roots=config.skill_roots,
        agent_roots=config.agent_roots,
        bigcode_home=config.bigcode_home,
        temp_dir=tempfile.gettempdir(),
        extra_allow_write=extra_allow_write or [],
        extra_allow_read=extra_allow_read or [],
    )
