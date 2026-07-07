from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from bigcode.agent.events import ToolCompleted, TurnCompleted
from bigcode.context.messages import UserMessage

from bigcode.teams.mailbox import Mailbox, MailboxMessage
from bigcode.teams.progress import TeammateProgress, random_verb

if TYPE_CHECKING:
    from bigcode.agent.session import AgentSession

log = logging.getLogger(__name__)

POLL_SECONDS = 0.5


class InProcessTeammateHandle:
    def __init__(
        self,
        agent: AgentSession,
        task: asyncio.Task[str],
        name: str,
        agent_id: str = "",
        team_name: str = "",
        progress: TeammateProgress | None = None,
    ) -> None:
        self.agent = agent
        self.task = task
        self.name = name
        self.agent_id = agent_id
        self.team_name = team_name
        self.progress = progress

    @property
    def done(self) -> bool:
        return self.task.done()

    @property
    def result(self) -> str | None:
        if self.task.done():
            try:
                return self.task.result()
            except (asyncio.CancelledError, Exception):
                return None
        return None

    def cancel(self) -> None:
        if not self.task.done():
            self.task.cancel()


def _message_reminder(messages: list[MailboxMessage]) -> str:
    lines = ["<team-mailbox>"]
    for message in messages:
        lines.append(
            f'from={message.from_agent} type={message.message_type} summary="{message.summary}": {message.content}'
        )
    lines.append("</team-mailbox>")
    return "\n".join(lines)


def spawn_inprocess_teammate(
    agent: AgentSession,
    prompt: str,
    team_name: str,
    teammate_name: str,
    agent_id: str,
    mailbox: Mailbox,
    lead_agent_id: str,
    manager: Any,
) -> InProcessTeammateHandle:
    progress = TeammateProgress(name=teammate_name, team_name=team_name, spinner_verb=random_verb())

    def on_progress(event: Any) -> None:
        if isinstance(event, ToolCompleted):
            progress.record_tool_use(event.tool_name, {})

    async def _run() -> str:
        next_prompt = prompt
        assistant_text = ""
        try:
            while True:
                pending = mailbox.consume(agent_id)
                if pending:
                    reminder = UserMessage(_message_reminder(pending), is_meta=True, origin="team-mailbox")
                    if hasattr(agent, "append_message"):
                        agent.append_message(reminder)
                    else:
                        agent.messages.append(reminder)
                        agent.transcript.append(reminder)
                    if next_prompt.strip():
                        next_prompt = f"{next_prompt}\n\n{pending[-1].content}"
                    else:
                        next_prompt = pending[-1].content
                async for event in agent.run_turn_stream(next_prompt, max_steps=getattr(agent, "team_max_turns", 50)):
                    on_progress(event)
                    if isinstance(event, TurnCompleted):
                        assistant_text = event.assistant_text
                manager.set_member_idle(team_name, teammate_name)
                while True:
                    await asyncio.sleep(POLL_SECONDS)
                    queued = mailbox.consume(agent_id)
                    if not queued:
                        continue
                    shutdown = next((item for item in queued if item.message_type == "shutdown_request"), None)
                    if shutdown is not None:
                        progress.status = "completed"
                        return assistant_text
                    reminder = UserMessage(_message_reminder(queued), is_meta=True, origin="team-mailbox")
                    if hasattr(agent, "append_message"):
                        agent.append_message(reminder)
                    else:
                        agent.messages.append(reminder)
                        agent.transcript.append(reminder)
                    next_prompt = queued[-1].content
                    break
        except asyncio.CancelledError:
            progress.status = "stopped"
            log.info("Teammate %s cancelled", teammate_name)
            raise
        except Exception as exc:
            progress.status = "failed"
            log.error("Teammate %s failed: %s", teammate_name, exc, exc_info=True)
            raise

    task = asyncio.create_task(_run(), name=f"teammate-{team_name}-{teammate_name}")
    return InProcessTeammateHandle(
        agent=agent,
        task=task,
        name=teammate_name,
        agent_id=agent_id,
        team_name=team_name,
        progress=progress,
    )
