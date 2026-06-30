"""Fork-based SubAgent message construction."""
from __future__ import annotations

import copy

from bigcode.context.messages import AssistantMessage, MessageBase, ToolResultBlock, ToolUseBlock, UserMessage, text_from_blocks


FORK_BOILERPLATE_TAG = "<fork_boilerplate>"

FORK_BOILERPLATE = f"""{FORK_BOILERPLATE_TAG}
You are a forked worker process. You are not the main Agent.
Rules:
1. Do not fork or launch other agents.
2. Do not ask the user questions or request confirmation.
3. Use tools directly to inspect, search, edit, and verify within scope.
4. Stay strictly within the delegated task.
5. Keep the final report under 500 words using this format:

Scope: [delegated task]
Result: [completed/partial/failed + short reason]
Key files: [important paths]
Files changed: [changed paths, or None]
Issues: [problems encountered, or None]
</fork_boilerplate>"""


class ForkError(Exception):
    """Raised when fork message construction is not allowed."""


def build_forked_messages(messages: list[MessageBase], task: str) -> list[MessageBase]:
    """Clone parent messages, close pending tool uses, and append fork task."""
    for message in messages:
        if isinstance(message, UserMessage) and FORK_BOILERPLATE_TAG in text_from_blocks(message.content):
            raise ForkError("Cannot fork from a forked agent. Fork nesting is not allowed.")

    forked = copy.deepcopy(messages)
    if forked:
        last = forked[-1]
        if isinstance(last, AssistantMessage):
            pending = [block for block in last.content if isinstance(block, ToolUseBlock)]
            if pending:
                forked.append(
                    UserMessage(
                        [
                            ToolResultBlock(
                                tool_use_id=block.id,
                                content="interrupted",
                                is_error=False,
                            )
                            for block in pending
                        ],
                        is_meta=True,
                        origin="fork",
                    )
                )
    forked.append(UserMessage(f"{FORK_BOILERPLATE}\n\nTask:\n{task}", is_meta=False, origin="user"))
    return forked
