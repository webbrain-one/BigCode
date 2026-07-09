from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from bigcode.subagents import (
    AgentDef,
    AgentLoader,
    ForkError,
    build_forked_messages,
    build_teammate_tools,
)
from bigcode.teams import (
    BackendType,
    TeammateInfo,
    AgentNameRegistry,
)
from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permission_helpers import allow_with_mode_policy
from bigcode.worktree import WorktreeManager
from bigcode.worktree.integration import build_worktree_notice

log = logging.getLogger(__name__)


class AgentToolInput(BaseModel):
    prompt: str
    description: str
    subagent_type: str | None = None
    model: str | None = None
    run_in_background: bool = False
    name: str | None = None
    isolation: str | None = None
    team_name: str | None = Field(
        default=None,
        description=(
            "REQUIRED when creating team members. Spawns the agent as a long-running "
            "teammate under this team (created via TeamCreate). Unlike regular sub-agents, "
            "team members run in their own terminal, persist after the lead returns, and "
            "communicate with each other via SendMessage. Without team_name the agent "
            "runs as a one-shot sub-agent that blocks and returns inline."
        ),
    )


def _resolve_model_ref(input_model: str | None, definition_model: str | None, parent_model_ref: str) -> str:
    """Resolve model reference, filtering out 'inherit' sentinel value."""
    if input_model and input_model != "inherit":
        return input_model
    if definition_model and definition_model != "inherit":
        return definition_model
    return parent_model_ref


PERMISSION_MODE_MAP = {
    "default": "default",
    "acceptEdits": "acceptEdits",
    "dontAsk": "dontAsk",
    "auto": "auto",
}


TEAMMATE_ADDENDUM = (
    "\n\nIMPORTANT: You are running as an agent in a team.\n"
    "Just writing a response in text is not visible to others\n"
    "on your team - you MUST use the SendMessage tool.\n"
    "The user interacts primarily with the team lead.\n"
    "Your work is coordinated through the shared TaskList\n"
    "and teammate messaging. Start work with TaskUpdate(status=\"in_progress\") so the task is claimed for you, "
    "use TaskUpdate(status=\"completed\") when verified, "
    "and call TaskList after completing a task to find the next available item. "
    "Use SendMessage for discussion, blockers, and final integration details; "
    "do not use structured JSON messages as the primary status mechanism.\n\n"
    "You are working in an isolated Git worktree. "
    "Your current working directory and assigned worktree path are authoritative. "
    "All file paths you use MUST be relative to your current working directory. "
    "If the task mentions absolute paths from the lead workspace or a sibling worktree, translate them into your own worktree before reading or editing. "
    "Never write to the parent workspace or a sibling worktree. "
    "If your deliverable should enter the user's final result, you MUST make it git-integrable by committing it in your own worktree. "
    "Before committing, run `git status --short --ignored=matching`. "
    "Run `git add <files>` for all deliverables; if an ignored deliverable should be included, run `git add -f <files>`. "
    "Then run `git commit -m \"<clear message>\"`. "
    "If `git add` or `git commit` fails because the sandbox or linked `.git` metadata blocks writes, retry the same git add/git commit commands with `dangerously_disable_sandbox: true`. "
    "Before you finish, run `git branch --show-current`, `git log --oneline -n 3`, and `git status --short --ignored=matching`. "
    "Your final SendMessage to the lead MUST include these fixed fields: `status=completed|blocked`, `worktree_path`, `branch`, `head_commit`, `changed_files`, `git status`, `git log --oneline -n 3`, and whether you used `git add -f`. "
    "If there is no commit for a deliverable that should enter the user result, send `status=blocked` with the reason; do not claim completion. "
    "If `git status` fails, explicitly report that as a git metadata or sandbox visibility problem instead of skipping it."
)


def _build_teammate_runtime_preamble(parent_cwd: str, worktree_path: str) -> str:
    return (
        "[TEAMMATE RUNTIME]\n"
        f"Authoritative working directory: {worktree_path}\n"
        f"Lead or parent directory references may point at: {parent_cwd}\n"
        "Use the current worktree path as the source of truth.\n"
        "If the task mentions an absolute path from the parent workspace or a sibling worktree, translate it into your current worktree before reading or writing.\n"
        "Never edit files in the parent workspace or a sibling worktree.\n"
        "If your deliverable should enter the user's final result, you MUST commit it in your own worktree.\n"
        "Before committing, run `git status --short --ignored=matching`.\n"
        "Run `git add <files>` for all deliverables; if an ignored deliverable should be included, run `git add -f <files>`.\n"
        "Then run `git commit -m \"<clear message>\"`.\n"
        "If `git add` or `git commit` fails because the sandbox or linked `.git` metadata blocks writes, retry the same git add/git commit commands with `dangerously_disable_sandbox: true`.\n"
        "Before finishing, run `git branch --show-current`, `git log --oneline -n 3`, and `git status --short --ignored=matching`.\n"
        "Your final SendMessage to the lead MUST include these fixed fields: `status=completed|blocked`, `worktree_path`, `branch`, `head_commit`, `changed_files`, `git status`, `git log --oneline -n 3`, and whether you used `git add -f`.\n"
        "If there is no commit for a deliverable that should enter the user result, send `status=blocked` with the reason; do not claim completion.\n"
        "If `git status` fails, explicitly report that as a git metadata or sandbox visibility problem instead of skipping it.\n"
        "[/TEAMMATE RUNTIME]"
    )


class AgentTool(BaseTool[AgentToolInput, dict]):
    name = "Agent"
    description = (
        "Launch a sub-agent to handle a task in an isolated context. "
        "Use subagent_type to select a predefined agent type (e.g. Explore, Plan, general-purpose), "
        "or leave it empty to fork the current conversation. "
        "Use team_name to spawn a teammate in an existing team."
    )
    input_model = AgentToolInput
    permission_category = "agent"
    state_effect = "external"

    def is_enabled(self, ctx: ToolExecutionContext) -> bool:
        return ctx.agent_session is not None

    def is_concurrency_safe(self, input: AgentToolInput, ctx: ToolExecutionContext) -> bool:
        return False

    def is_read_only(self, input: AgentToolInput, ctx: ToolExecutionContext) -> bool:
        definition = self._resolve_definition(ctx, input.subagent_type) if input.subagent_type else None
        return bool(definition and definition.permission_mode == "plan" and not input.run_in_background)

    async def validate_input(self, input: AgentToolInput, ctx: ToolExecutionContext) -> ValidationResult:
        if not input.prompt.strip():
            return ValidationResult(False, "prompt must not be empty.")
        if not input.description.strip():
            return ValidationResult(False, "description must not be empty.")
        if input.team_name and not (input.name or "").strip():
            return ValidationResult(False, "name is required when team_name is provided.")
        if input.isolation and input.isolation not in {"worktree"}:
            return ValidationResult(False, "isolation must be 'worktree' when provided.")
        if input.subagent_type:
            loader = self._get_agent_loader(ctx)
            if loader and loader.get(input.subagent_type) is None:
                available = ", ".join(t for t, _ in loader.list_agents())
                return ValidationResult(False, f"Unknown agent type: '{input.subagent_type}'. Available types: {available}")
        return ValidationResult(True)

    async def check_permissions(self, input: AgentToolInput, ctx: ToolExecutionContext) -> PermissionDecision:
        return allow_with_mode_policy(self, input, ctx, "Agent launch allowed.")

    async def call(self, input: AgentToolInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        session = ctx.agent_session
        if session is None:
            raise RuntimeError("Agent session is not available; run this task in the main session.")

        if input.team_name:
            return await self._execute_as_teammate(input, ctx)

        isolation = input.isolation or ""
        if input.subagent_type:
            defn = self._resolve_definition(ctx, input.subagent_type)
            if defn and defn.isolation:
                isolation = defn.isolation

        if isolation == "worktree":
            return await self._execute_with_worktree(input, ctx)

        definition: AgentDef | None = None
        initial_messages = None

        if input.subagent_type:
            definition = self._resolve_definition(ctx, input.subagent_type)
            if definition is None:
                loader = self._get_agent_loader(ctx)
                available = ", ".join(t for t, _ in loader.list_agents()) if loader else ""
                raise RuntimeError(f"Unknown agent type: '{input.subagent_type}'. Available types: {available}")
        else:
            fork_enabled = getattr(session.config, "fork_enabled", False)
            if not fork_enabled:
                raise RuntimeError(
                    "Fork mode is not enabled. "
                    "Set 'fork_enabled: true' in config.yaml to use fork, "
                    "or specify a subagent_type parameter."
                )
            try:
                initial_messages = build_forked_messages(session.messages, input.prompt)
            except ForkError as e:
                raise RuntimeError(str(e)) from e

            definition = AgentDef(
                agent_type="fork",
                when_to_use="Forked from parent agent",
                system_prompt="",
                disallowed_tools=[],
                model="inherit",
                max_turns=getattr(session, "max_iterations", 50),
                permission_mode="auto",
                source="builtin",
            )

        is_background = input.run_in_background or not input.subagent_type or (definition and definition.background)

        if is_background:
            state = await session.start_background_subagent(
                definition,
                input.prompt,
                description=input.description.strip()[:120],
                model_ref=input.model,
                initial_messages=initial_messages,
            )
            return ToolResult(
                {
                    "status": "async_launched",
                    "agent_id": state["agent_id"],
                    "subagent_id": state.get("subagent_id"),
                    "agent_type": definition.agent_type,
                    "description": state.get("description", input.description.strip()[:120]),
                    "prompt": state.get("prompt", input.prompt),
                    "output_file": state.get("output_file"),
                    "transcript_path": state.get("transcript_path"),
                }
            )

        run_kwargs: dict[str, Any] = {"model_ref": input.model}
        if initial_messages is not None:
            run_kwargs["initial_messages"] = initial_messages
        result = await session.run_subagent(definition, input.prompt, **run_kwargs)
        if result.get("status") == "async_launched":
            return ToolResult(
                {
                    "status": "async_launched",
                    "agent_id": result["agent_id"],
                    "subagent_id": result.get("subagent_id"),
                    "agent_type": result["agent_type"],
                    "description": input.description.strip()[:120],
                    "prompt": input.prompt,
                    "output_file": result.get("transcript_path") or result.get("sidechain_transcript_path"),
                    "transcript_path": result.get("transcript_path") or result.get("sidechain_transcript_path"),
                    "partial_result": result.get("content", ""),
                    "total_tool_use_count": result.get("total_tool_use_count", 0),
                    "total_duration_ms": result.get("total_duration_ms", 0),
                    "total_tokens": result.get("total_tokens", 0),
                }
            )
        return ToolResult(
            {
                "status": "completed",
                "agent_id": result["agent_id"],
                "agent_type": result["agent_type"],
                "result": result["content"],
                "total_tool_use_count": result["total_tool_use_count"],
                "total_duration_ms": result["total_duration_ms"],
                "total_tokens": result["total_tokens"],
                "stop_reason": result["stop_reason"],
            }
        )

    async def _execute_as_teammate(self, input: AgentToolInput, ctx: ToolExecutionContext) -> ToolResult[dict]:
        session = ctx.agent_session
        assert session is not None

        if getattr(session, "team_role", None) == "teammate":
            raise RuntimeError("Teammates cannot spawn additional team members.")

        team_manager = session.team_manager
        if team_manager is None:
            raise RuntimeError("TeamManager not configured.")

        worktree_manager: WorktreeManager = session.worktree_manager
        if worktree_manager is None:
            raise RuntimeError("WorktreeManager not configured for team spawn.")

        team = team_manager.get_team(input.team_name)
        if team is None:
            raise RuntimeError(f"Team '{input.team_name}' not found. Create it first with TeamCreate.")

        base_name = input.name or input.subagent_type or "worker"
        existing_names = {m.name for m in team.members}
        teammate_name = base_name
        if teammate_name in existing_names:
            counter = 2
            while f"{base_name}-{counter}" in existing_names:
                counter += 1
            teammate_name = f"{base_name}-{counter}"

        definition: AgentDef
        is_fork = False

        if input.subagent_type:
            defn = self._resolve_definition(ctx, input.subagent_type)
            if defn is None:
                loader = self._get_agent_loader(ctx)
                available = ", ".join(t for t, _ in loader.list_agents()) if loader else ""
                raise RuntimeError(f"Unknown agent type: '{input.subagent_type}'. Available: {available}")
            definition = defn
        else:
            fork_enabled = getattr(session.config, "fork_enabled", False)
            if fork_enabled:
                initial_messages = build_forked_messages(session.messages, input.prompt)
                is_fork = True
            definition = AgentDef(
                agent_type="teammate",
                when_to_use="Team member",
                system_prompt="",
                disallowed_tools=[],
                model="inherit",
                max_turns=getattr(session, "max_iterations", 50),
                permission_mode="auto",
                source="builtin",
            )

        wt_name = f"team-{team.name}/{teammate_name}"
        try:
            wt = await worktree_manager.create(wt_name, "HEAD")
        except Exception as e:
            raise RuntimeError(f"Failed to create worktree for teammate: {e}") from e

        backend = team_manager.detect_backend(
            getattr(session.config, "teammate_mode", ""),
            not getattr(session, "non_interactive", True),
        )

        agent_id = f"teammate_{teammate_name}"

        full_registry = getattr(session, "_full_registry", None) or session.registry
        teammate_registry = build_teammate_tools(
            parent_registry=full_registry,
            team_manager=team_manager,
            team_name=team.name,
            agent_id=agent_id,
            agent_name=teammate_name,
            backend_type=backend.value,
            definition=definition,
        )

        instructions = (definition.system_prompt or "") + TEAMMATE_ADDENDUM

        AgentNameRegistry.instance().register(teammate_name, agent_id)

        member = TeammateInfo(
            name=teammate_name,
            agent_id=agent_id,
            agent_type=definition.agent_type,
            model=input.model or definition.model,
            worktree_path=wt.path,
            backend_type=backend.value,
            is_active=True,
        )
        team_manager.register_member(team.name, member)

        if backend in (BackendType.TMUX, BackendType.ITERM2):
            return self._spawn_pane_teammate(input, team, member, backend, wt, agent_id, teammate_name, ctx)

        from bigcode.agent.session import AgentSession
        from bigcode.context.system_prompt import build_environment_context, build_system_prompt
        from bigcode.context.messages import SystemPromptMessage, UserMessage
        import threading

        mailbox = team_manager.get_mailbox(team.name)
        mailbox_dir = str(mailbox._base_dir) if mailbox else ""

        child_config = replace(
            self._clone_config_for_paths(session, Path(wt.path), [Path(wt.path)]),
            permission_context=replace(session.permission_context, mode="auto"),
        )

        child_system_prompt = build_system_prompt(
            cwd=child_config.cwd,
            repo_root=session.config.repo_root,
            tool_names=[tool.name for tool in teammate_registry.list_tools()],
            instruction_paths=child_config.instruction_paths,
            role_instruction=instructions,
            permission_mode="auto",
            memory_content="",
        ).render()

        worktree_notice = build_worktree_notice(str(session.effective_cwd), wt.path)
        child_initial_messages = [
            SystemPromptMessage(child_system_prompt),
            UserMessage(
                build_environment_context(
                    config=child_config,
                    registry=teammate_registry,
                    model_ref=_resolve_model_ref(input.model, definition.model, session.model_ref),
                    capabilities=getattr(session, "_capabilities", lambda: [])() or [],
                ),
                is_meta=True,
                origin="environment",
            ),
            UserMessage(worktree_notice, is_meta=True, origin="worktree"),
        ]
        child = AgentSession(
            child_config,
            session_id=agent_id,
            model_ref=_resolve_model_ref(input.model, definition.model, session.model_ref),
            registry=teammate_registry,
            non_interactive=True,
            abort_event=threading.Event(),
            system_instruction=instructions,
            is_main_thread=False,
            initial_messages=child_initial_messages,
        )
        child.worktree_manager = worktree_manager
        child.set_effective_cwd(Path(wt.path), include_workspace_root=True, save_snapshot=False)
        child.task_list_id = team.name
        child.team_name = team.name
        child.teammate_name = teammate_name
        child.team_role = "teammate"
        child._save_snapshot()

        from bigcode.teams.spawn_inprocess import spawn_inprocess_teammate

        handle = spawn_inprocess_teammate(
            agent=child,
            prompt=self._build_teammate_prompt(session, wt.path, input.prompt),
            team_name=team.name,
            teammate_name=teammate_name,
            agent_id=agent_id,
            mailbox=mailbox,
            lead_agent_id=session.session_id,
            manager=team_manager,
        )

        team_manager.register_inprocess_handle(agent_id, handle)

        return ToolResult(
            {
                "status": "teammate_started",
                "team_name": team.name,
                "task_list_id": team.name,
                "agent_id": agent_id,
                "agent_type": definition.agent_type,
                "backend": backend.value,
                "worktree_path": wt.path,
            }
        )

    def _spawn_pane_teammate(
        self,
        p: AgentToolInput,
        team: Any,
        member: TeammateInfo,
        backend: BackendType,
        wt: Any,
        agent_id: str,
        teammate_name: str,
        ctx: ToolExecutionContext,
    ) -> ToolResult[dict]:
        session = ctx.agent_session
        assert session is not None

        mailbox = session.team_manager.get_mailbox(team.name)
        mailbox_dir = str(mailbox._base_dir) if mailbox else ""
        prompt_file = self._write_teammate_prompt_file(session, agent_id, wt.path, p.prompt)
        transcript_path = session.config.project_state_dir / "transcripts" / f"{agent_id}.jsonl"
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        permission_mode = "auto"
        max_turns = getattr(session, "team_max_turns", None)

        try:
            if backend == BackendType.TMUX:
                from bigcode.teams.spawn_tmux import spawn_tmux_teammate
                pane_info = spawn_tmux_teammate(
                    team_name=team.name,
                    teammate_name=teammate_name,
                    agent_id=agent_id,
                    worktree_path=wt.path,
                    prompt="",
                    prompt_file=str(prompt_file),
                    agent_type=p.subagent_type or "",
                    model=p.model or "",
                    mailbox_dir=mailbox_dir,
                    transcript_path=str(transcript_path),
                    repo_root=str(session.config.repo_root),
                    project_state_dir=str(session.config.project_state_dir),
                    task_list_id=team.name,
                    permission_mode=permission_mode,
                    max_turns=max_turns,
                )
                session.team_manager.register_pane_id(agent_id, pane_info.pane_id)
            elif backend == BackendType.ITERM2:
                from bigcode.teams.spawn_iterm2 import spawn_iterm2_teammate
                pane_info = spawn_iterm2_teammate(
                    team_name=team.name,
                    teammate_name=teammate_name,
                    agent_id=agent_id,
                    worktree_path=wt.path,
                    prompt="",
                    prompt_file=str(prompt_file),
                    agent_type=p.subagent_type or "",
                    model=p.model or "",
                    mailbox_dir=mailbox_dir,
                    transcript_path=str(transcript_path),
                    repo_root=str(session.config.repo_root),
                    project_state_dir=str(session.config.project_state_dir),
                    task_list_id=team.name,
                    permission_mode=permission_mode,
                    max_turns=max_turns,
                )
        except Exception as e:
            log.warning("Pane spawn failed, falling back to in-process: %s", e)
            raise RuntimeError(f"Pane spawn failed ({e}), teammate not started. Retry or set teammate_mode to in-process.") from e

        return ToolResult(
            {
                "status": "teammate_started",
                "team_name": team.name,
                "task_list_id": team.name,
                "agent_id": agent_id,
                "agent_type": p.subagent_type or "",
                "backend": backend.value,
                "worktree_path": wt.path,
                "prompt_file": str(prompt_file),
                "transcript_path": str(transcript_path),
            }
        )

    def _write_teammate_prompt_file(self, session: Any, agent_id: str, worktree_path: str, prompt: str) -> Path:
        prompt_dir = session.config.project_state_dir / "team-prompts"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        prompt_file = prompt_dir / f"{agent_id}.txt"
        prompt_file.write_text(self._build_teammate_prompt(session, worktree_path, prompt), encoding="utf-8")
        return prompt_file

    def _build_teammate_prompt(self, session: Any, worktree_path: str, prompt: str) -> str:
        preamble = _build_teammate_runtime_preamble(str(session.effective_cwd), worktree_path)
        if not prompt.strip():
            return preamble
        return f"{preamble}\n\n{prompt}"

    async def _execute_with_worktree(self, input: AgentToolInput, ctx: ToolExecutionContext) -> ToolResult[dict]:
        session = ctx.agent_session
        assert session is not None

        worktree_manager: WorktreeManager = session.worktree_manager
        if worktree_manager is None:
            raise RuntimeError("Worktree isolation is not available: WorktreeManager not configured.")

        definition: AgentDef | None = None
        if input.subagent_type:
            definition = self._resolve_definition(ctx, input.subagent_type)
            if definition is None:
                loader = self._get_agent_loader(ctx)
                available = ", ".join(t for t, _ in loader.list_agents()) if loader else ""
                raise RuntimeError(f"Unknown agent type: '{input.subagent_type}'. Available: {available}")
        else:
            definition = AgentDef(
                agent_type="worktree-agent",
                when_to_use="Isolated worktree agent",
                system_prompt="",
                disallowed_tools=[],
                model="inherit",
                max_turns=getattr(session, "max_iterations", 50),
                permission_mode="auto",
                source="builtin",
            )
        if isinstance(definition, AgentDef) and definition.isolation != "worktree":
            definition = replace(definition, isolation="worktree")

        if input.run_in_background or definition.background:
            state = await session.start_background_subagent(
                definition,
                input.prompt,
                description=input.description.strip()[:120],
                model_ref=input.model,
            )
            return ToolResult(
                {
                    "status": "async_launched",
                    "agent_id": state["agent_id"],
                    "subagent_id": state.get("subagent_id"),
                    "agent_type": definition.agent_type,
                    "description": state.get("description", input.description.strip()[:120]),
                    "prompt": state.get("prompt", input.prompt),
                    "output_file": state.get("output_file"),
                    "transcript_path": state.get("transcript_path"),
                }
            )

        result = await session.run_subagent(definition, input.prompt, model_ref=input.model)
        if result.get("status") == "async_launched":
            return ToolResult(
                {
                    "status": "async_launched",
                    "agent_id": result["agent_id"],
                    "subagent_id": result.get("subagent_id"),
                    "agent_type": result["agent_type"],
                    "description": input.description.strip()[:120],
                    "prompt": input.prompt,
                    "output_file": result.get("transcript_path") or result.get("sidechain_transcript_path"),
                    "transcript_path": result.get("transcript_path") or result.get("sidechain_transcript_path"),
                    "partial_result": result.get("content", ""),
                }
            )

        return ToolResult(
            {
                "status": "completed",
                "agent_id": result["agent_id"],
                "agent_type": definition.agent_type,
                "result": result["content"] or "(sub-agent returned no output)",
                "total_tool_use_count": result["total_tool_use_count"],
                "total_duration_ms": result["total_duration_ms"],
                "total_tokens": result["total_tokens"],
                "stop_reason": result["stop_reason"],
                "transcript_path": result["sidechain_transcript_path"],
            }
        )

    def _resolve_definition(self, ctx: ToolExecutionContext, subagent_type: str | None) -> AgentDef | None:
        if not subagent_type:
            return None
        loader = self._get_agent_loader(ctx)
        if loader:
            return loader.get(subagent_type)
        return None

    def _get_agent_loader(self, ctx: ToolExecutionContext) -> AgentLoader | None:
        session = ctx.agent_session
        if session and hasattr(session, "agent_loader"):
            return session.agent_loader
        return None

    def _clone_config_for_paths(self, session: Any, cwd: Path, workspace_roots: list[Path]) -> Any:
        from dataclasses import replace
        return replace(session.config, cwd=cwd, workspace_roots=workspace_roots)
