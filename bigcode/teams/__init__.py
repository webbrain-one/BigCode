from bigcode.teams.backend_detect import BackendDetectionError, detect_backend
from bigcode.teams.coordinator import get_coordinator_system_prompt, get_coordinator_user_context
from bigcode.teams.mailbox import Mailbox, MailboxMessage, create_message
from bigcode.teams.manager import TeamError, TeamManager
from bigcode.teams.models import AgentTeam, BackendType, TeammateInfo, resolve_team_dir, resolve_team_root, unique_team_name
from bigcode.teams.progress import TeammateProgress
from bigcode.teams.registry import AgentNameRegistry
from bigcode.teams.shared_task import SharedTask, SharedTaskStore

__all__ = [
    "AgentTeam",
    "AgentNameRegistry",
    "BackendDetectionError",
    "BackendType",
    "Mailbox",
    "MailboxMessage",
    "SharedTask",
    "SharedTaskStore",
    "TeammateInfo",
    "TeammateProgress",
    "TeamError",
    "TeamManager",
    "create_message",
    "detect_backend",
    "get_coordinator_system_prompt",
    "get_coordinator_user_context",
    "resolve_team_dir",
    "resolve_team_root",
    "unique_team_name",
]
