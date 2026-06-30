from __future__ import annotations

from pydantic import BaseModel

from bigcode.subagents.definitions import AgentDefinition, builtin_agent_map
from bigcode.subagents.fork import ForkError, build_forked_messages
from bigcode.tools.base import BaseTool, PermissionDecision, ToolExecutionContext, ToolResult, ValidationResult
from bigcode.tools.permissions import build_permission_target, check_content_policy, check_mode_policy_for_target


class AgentToolInput(BaseModel):
    prompt: str
    description: str
    subagent_type: str | None = None
    model: str | None = None
    background: bool = False
    run_in_background: bool | None = False
    name: str | None = None
    isolation: str | None = None


class AgentTool(BaseTool[AgentToolInput, dict]):
    name = "Agent"
    description = (
        "Run a SubAgent in an isolated context. Specify subagent_type for a predefined agent, or leave it empty "
        "to fork the current conversation as a background worker. Provide a complete prompt, short description, "
        "and expected output. Background runs return an id; results are also injected as task notifications."
    )
    input_model = AgentToolInput
    permission_category = "agent"
    state_effect = "external"
    max_result_chars = 100_000

    def is_enabled(self, ctx: ToolExecutionContext) -> bool:
        return True

    def is_concurrency_safe(self, input: AgentToolInput, ctx: ToolExecutionContext) -> bool:
        return False

    def is_read_only(self, input: AgentToolInput, ctx: ToolExecutionContext) -> bool:
        definition = _resolve_definition(ctx, input.subagent_type) if input.subagent_type else None
        return bool(definition and definition.permission_mode == "plan" and not (input.background or input.run_in_background))

    async def validate_input(self, input: AgentToolInput, ctx: ToolExecutionContext) -> ValidationResult:
        if not input.prompt.strip():
            return ValidationResult(False, "prompt must not be empty.")
        if not input.description.strip():
            return ValidationResult(False, "description must not be empty.")
        if input.isolation and input.isolation not in {"worktree"}:
            return ValidationResult(False, "isolation must be 'worktree' when provided.")
        if input.subagent_type:
            if _resolve_definition(ctx, input.subagent_type) is None:
                available = ", ".join(_available_agents(ctx))
                return ValidationResult(False, f"Unknown subAgent type: {input.subagent_type}. Available types: {available}")
        return ValidationResult(True)

    async def check_permissions(self, input: AgentToolInput, ctx: ToolExecutionContext) -> PermissionDecision:
        target = build_permission_target(self, input)
        decision = check_content_policy(target, ctx)
        if decision:
            return decision
        decision = check_mode_policy_for_target(target, ctx, self)
        if decision:
            return decision
        return PermissionDecision("passthrough", updated_input=input)

    async def call(self, input: AgentToolInput, ctx: ToolExecutionContext, on_progress=None) -> ToolResult[dict]:
        if ctx.agent_session is None:
            return ToolResult(
                {
                    "status": "unavailable",
                    "agent": input.subagent_type or "fork",
                    "result": "Agent session is not available; run this task in the main session.",
                }
            )
        if input.isolation == "worktree":
            raise RuntimeError("SubAgent isolation='worktree' is not implemented in BigCode yet.")

        description = input.description.strip()[:120]
        if input.subagent_type is None:
            definition = AgentDefinition(
                name="fork",
                description="Forked from parent conversation",
                system_prompt=getattr(ctx.agent_session, "system_prompt", ""),
                disallowed_tools=[],
                model=None,
                permission_mode="dontAsk",
                max_turns=50,
                source="fork",
            )
            try:
                initial_messages = build_forked_messages(ctx.agent_session.messages, input.prompt)
            except ForkError as exc:
                raise RuntimeError(str(exc)) from exc
            state = ctx.agent_session.start_background_subagent(
                definition,
                input.prompt,
                description=description,
                model_ref=input.model,
                initial_messages=initial_messages,
            )
            return ToolResult(
                {
                    "status": "async_launched",
                    "agent_id": state.agent_id,
                    "agent_type": definition.name,
                    "description": state.description,
                    "prompt": state.prompt,
                    "output_file": state.output_file,
                }
            )

        definition = _resolve_definition(ctx, input.subagent_type)
        if definition is None:
            available = ", ".join(_available_agents(ctx))
            raise RuntimeError(f"Unknown subAgent type: {input.subagent_type}. Available types: {available}")
        if definition.isolation == "worktree":
            raise RuntimeError("SubAgent isolation='worktree' is not implemented in BigCode yet.")
        if input.background or input.run_in_background or definition.background:
            state = ctx.agent_session.start_background_subagent(definition, input.prompt, description=description, model_ref=input.model)
            return ToolResult(
                {
                    "status": "async_launched",
                    "agent_id": state.agent_id,
                    "agent_type": definition.name,
                    "description": state.description,
                    "prompt": state.prompt,
                    "output_file": state.output_file,
                }
            )
        result = await ctx.agent_session.run_subagent(definition, input.prompt, model_ref=input.model)
        return ToolResult(
            {
                "status": "completed",
                "agent_id": result.agent_id,
                "agent_type": result.agent_type,
                "agent": result.agent_type,
                "content": result.content,
                "result": result.content,
                "total_tool_use_count": result.total_tool_use_count,
                "total_duration_ms": result.total_duration_ms,
                "total_tokens": result.total_tokens,
                "stop_reason": result.stop_reason,
            }
        )


def _resolve_definition(ctx: ToolExecutionContext, subagent_type: str | None) -> AgentDefinition | None:
    if not subagent_type:
        return None
    session = ctx.agent_session
    if session is not None and hasattr(session, "agent_definition_loader"):
        return session.agent_definition_loader.get(subagent_type)
    return builtin_agent_map().get(subagent_type)


def _available_agents(ctx: ToolExecutionContext) -> list[str]:
    session = ctx.agent_session
    if session is not None and hasattr(session, "agent_definition_loader"):
        return [definition.name for definition in session.agent_definition_loader.list_agents()]
    return sorted(builtin_agent_map())
