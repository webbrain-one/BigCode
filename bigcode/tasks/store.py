from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

import fcntl

from bigcode.utils.jsonio import to_jsonable, write_json_file


VALID_TASK_STATUSES = {"pending", "in_progress", "completed"}

CLAIM_CLAIMED = "claimed"
CLAIM_NOT_FOUND = "not_found"
CLAIM_ALREADY_CLAIMED = "already_claimed"
CLAIM_ALREADY_RESOLVED = "already_resolved"
CLAIM_BLOCKED = "blocked"
CLAIM_AGENT_BUSY = "agent_busy"

_TASK_LIST_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass
class Task:
    id: str
    subject: str
    description: str = ""
    active_form: str = ""
    owner: str | None = None
    status: str = "pending"
    blocks: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = str(self.id)
        self.subject = str(self.subject).strip()
        self.description = str(self.description or "")
        self.active_form = str(self.active_form or self.subject)
        self.owner = _blank_to_none(self.owner)
        if self.status not in VALID_TASK_STATUSES:
            self.status = "pending"
        self.blocks = _string_list(self.blocks)
        self.blocked_by = _string_list(self.blocked_by)
        self.metadata = dict(self.metadata or {}) if isinstance(self.metadata, dict) else {}

    @property
    def title(self) -> str:
        return self.subject

    @property
    def assignee(self) -> str:
        return self.owner or ""

    def to_dict(self, *, include_compat: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if include_compat:
            data["title"] = self.subject
            data["assignee"] = self.owner or ""
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Task":
        subject = data.get("subject")
        if subject is None:
            subject = data.get("title", "")
        owner = data.get("owner")
        if owner is None:
            owner = data.get("assignee")
        status = str(data.get("status") or "pending")
        if status == "blocked":
            status = "pending"
        metadata = data.get("metadata")
        return cls(
            id=str(data.get("id") or ""),
            subject=str(subject or ""),
            description=str(data.get("description") or ""),
            active_form=str(data.get("active_form") or subject or ""),
            owner=_blank_to_none(owner),
            status=status,
            blocks=_string_list(data.get("blocks")),
            blocked_by=_string_list(data.get("blocked_by")),
            metadata=dict(metadata) if isinstance(metadata, dict) else {},
        )


@dataclass(frozen=True)
class TaskClaimResult:
    claimed: bool
    reason: str
    task: Task | None = None
    blocked_by: list[str] = field(default_factory=list)
    owner: str | None = None


class TaskStore:
    def __init__(self, project_state_dir: str | Path) -> None:
        self.project_state_dir = Path(project_state_dir)

    def ensure_tasks_dir(self, task_list_id: str) -> Path:
        path = _task_list_dir(self.project_state_dir, task_list_id)
        path.mkdir(parents=True, exist_ok=True)
        for filename in (".lock", ".highwatermark"):
            target = path / filename
            if not target.exists():
                try:
                    target.touch()
                except OSError:
                    pass
        return path

    def reset_task_list(self, task_list_id: str) -> None:
        with self._locked(task_list_id) as tasks_dir:
            highwater = self._read_highwatermark(tasks_dir)
            for task_path in tasks_dir.glob("*.json"):
                _safe_unlink(task_path)
            self._write_highwatermark(tasks_dir, highwater)

    def create_task(self, task_list_id: str, data: Any) -> Task:
        raw = _to_mapping(data)
        subject = _first_present(raw, data, "subject", "title")
        if not str(subject or "").strip():
            raise ValueError("subject must not be empty")
        with self._locked(task_list_id) as tasks_dir:
            task_id = str(self._read_highwatermark(tasks_dir) + 1)
            owner = _first_present(raw, data, "owner", "assignee")
            task = Task(
                id=task_id,
                subject=str(subject).strip(),
                description=str(_first_present(raw, data, "description") or ""),
                active_form=str(_first_present(raw, data, "active_form") or subject),
                owner=_blank_to_none(owner),
                status="pending",
                blocks=_string_list(_first_present(raw, data, "blocks")),
                blocked_by=_string_list(_first_present(raw, data, "blocked_by")),
                metadata=_dict_or_empty(_first_present(raw, data, "metadata")),
            )
            self._write_task(tasks_dir, task)
            self._write_highwatermark(tasks_dir, int(task_id))
            return task

    def get_task(self, task_list_id: str, task_id: str) -> Task | None:
        with self._locked(task_list_id) as tasks_dir:
            return self._read_task(tasks_dir, task_id)

    def list_tasks(
        self,
        task_list_id: str,
        *,
        status: str | None = None,
        owner: str | None = None,
    ) -> list[Task]:
        with self._locked(task_list_id) as tasks_dir:
            tasks = self._read_all_tasks(tasks_dir)
        if status:
            tasks = [task for task in tasks if task.status == status]
        if owner is not None:
            owner_value = _blank_to_none(owner)
            tasks = [task for task in tasks if task.owner == owner_value]
        return tasks

    def update_task(self, task_list_id: str, task_id: str, updates: Any) -> Task | None:
        raw = _to_mapping(updates)
        with self._locked(task_list_id) as tasks_dir:
            task = self._read_task(tasks_dir, task_id)
            if task is None:
                return None

            subject = _first_present(raw, updates, "subject", "title")
            if subject is not None:
                task.subject = str(subject).strip()
                if not task.subject:
                    raise ValueError("subject must not be empty")

            if _has_any(raw, updates, "description"):
                task.description = str(_first_present(raw, updates, "description") or "")
            if _has_any(raw, updates, "active_form"):
                task.active_form = str(_first_present(raw, updates, "active_form") or task.subject)

            if _has_any(raw, updates, "owner", "assignee"):
                task.owner = _blank_to_none(_first_present(raw, updates, "owner", "assignee"))

            status = _first_present(raw, updates, "status")
            if status is not None:
                status = str(status)
                if status == "deleted":
                    self._delete_task_locked(tasks_dir, task_id)
                    return task
                if status not in VALID_TASK_STATUSES:
                    raise ValueError(f"status must be one of: {', '.join(sorted(VALID_TASK_STATUSES))}")
                task.status = status

            if _has_any(raw, updates, "metadata"):
                metadata_updates = _dict_or_empty(_first_present(raw, updates, "metadata"))
                for key, value in metadata_updates.items():
                    if value is None:
                        task.metadata.pop(key, None)
                    else:
                        task.metadata[key] = value

            if _has_any(raw, updates, "blocks"):
                task.blocks = _string_list(_first_present(raw, updates, "blocks"))
            if _has_any(raw, updates, "blocked_by"):
                task.blocked_by = _string_list(_first_present(raw, updates, "blocked_by"))

            add_blocks = _string_list(_first_present(raw, updates, "add_blocks", "addBlocks"))
            add_blocked_by = _string_list(_first_present(raw, updates, "add_blocked_by", "addBlockedBy"))

            related_updates: dict[str, Task] = {}
            for target_id in add_blocks:
                _append_unique(task.blocks, target_id)
                target = related_updates.get(target_id) or self._read_task(tasks_dir, target_id)
                if target is not None:
                    _append_unique(target.blocked_by, task.id)
                    related_updates[target.id] = target

            for blocker_id in add_blocked_by:
                _append_unique(task.blocked_by, blocker_id)
                blocker = related_updates.get(blocker_id) or self._read_task(tasks_dir, blocker_id)
                if blocker is not None:
                    _append_unique(blocker.blocks, task.id)
                    related_updates[blocker.id] = blocker

            self._write_task(tasks_dir, task)
            for related in related_updates.values():
                if related.id != task.id:
                    self._write_task(tasks_dir, related)
            return task

    def delete_task(self, task_list_id: str, task_id: str) -> bool:
        with self._locked(task_list_id) as tasks_dir:
            task = self._read_task(tasks_dir, task_id)
            if task is None:
                return False
            return self._delete_task_locked(tasks_dir, task_id)

    def _delete_task_locked(self, tasks_dir: Path, task_id: str) -> bool:
        highwater = self._read_highwatermark(tasks_dir)
        try:
            path = _task_path(tasks_dir, task_id)
        except ValueError:
            return False
        if not path.exists():
            return False

        _safe_unlink(path)
        for related in self._read_all_tasks(tasks_dir):
            changed = False
            if task_id in related.blocks:
                related.blocks = [value for value in related.blocks if value != task_id]
                changed = True
            if task_id in related.blocked_by:
                related.blocked_by = [value for value in related.blocked_by if value != task_id]
                changed = True
            if changed:
                self._write_task(tasks_dir, related)
        self._write_highwatermark(tasks_dir, highwater)
        return True

    def block_task(self, task_list_id: str, from_task_id: str, to_task_id: str) -> tuple[Task, Task]:
        with self._locked(task_list_id) as tasks_dir:
            source = self._read_task(tasks_dir, from_task_id)
            target = self._read_task(tasks_dir, to_task_id)
            if source is None:
                raise KeyError(f"Task '{from_task_id}' not found")
            if target is None:
                raise KeyError(f"Task '{to_task_id}' not found")
            _append_unique(source.blocks, target.id)
            _append_unique(target.blocked_by, source.id)
            self._write_task(tasks_dir, source)
            self._write_task(tasks_dir, target)
            return source, target

    def claim_task(
        self,
        task_list_id: str,
        task_id: str,
        claimant: str,
        *,
        check_agent_busy: bool = False,
    ) -> TaskClaimResult:
        claimant = str(claimant or "").strip()
        if not claimant:
            raise ValueError("claimant must not be empty")
        with self._locked(task_list_id) as tasks_dir:
            task = self._read_task(tasks_dir, task_id)
            if task is None:
                return TaskClaimResult(False, CLAIM_NOT_FOUND)
            if task.status == "completed":
                return TaskClaimResult(False, CLAIM_ALREADY_RESOLVED, task=task)
            if task.owner and task.owner != claimant:
                return TaskClaimResult(False, CLAIM_ALREADY_CLAIMED, task=task, owner=task.owner)

            all_tasks = {item.id: item for item in self._read_all_tasks(tasks_dir)}
            unresolved = [
                blocker_id
                for blocker_id in task.blocked_by
                if (blocker := all_tasks.get(blocker_id)) is not None and blocker.status != "completed"
            ]
            if unresolved:
                return TaskClaimResult(False, CLAIM_BLOCKED, task=task, blocked_by=unresolved)

            if check_agent_busy:
                busy = next(
                    (
                        item
                        for item in all_tasks.values()
                        if item.id != task.id and item.owner == claimant and item.status != "completed"
                    ),
                    None,
                )
                if busy is not None:
                    return TaskClaimResult(False, CLAIM_AGENT_BUSY, task=task, owner=claimant)

            task.owner = claimant
            self._write_task(tasks_dir, task)
            return TaskClaimResult(True, CLAIM_CLAIMED, task=task, owner=claimant)

    def unassign_owner_tasks(self, task_list_id: str, owner_names: list[str], reason: str = "") -> list[Task]:
        owners = {_blank_to_none(owner) for owner in owner_names}
        owners.discard(None)
        if not owners:
            return []
        changed: list[Task] = []
        with self._locked(task_list_id) as tasks_dir:
            for task in self._read_all_tasks(tasks_dir):
                if task.owner not in owners or task.status == "completed":
                    continue
                task.owner = None
                task.status = "pending"
                if reason:
                    task.metadata = {**task.metadata, "unassigned_reason": reason}
                self._write_task(tasks_dir, task)
                changed.append(task)
        return changed

    # Compatibility methods for older tests/callers.
    def create(self, task_list_id: str, data: Any) -> str:
        return self.create_task(task_list_id, data).id

    def get(self, task_list_id: str, task_id: str) -> Task | None:
        return self.get_task(task_list_id, task_id)

    def list(self, task_list_id: str, status: str | None = None, owner: str | None = None) -> list[Task]:
        return self.list_tasks(task_list_id, status=status, owner=owner)

    def update(self, task_list_id: str, task_id: str, updates: Any) -> Task | None:
        return self.update_task(task_list_id, task_id, updates)

    def claim(self, task_list_id: str, task_id: str, claimant: str, check_busy: bool = False) -> TaskClaimResult:
        return self.claim_task(task_list_id, task_id, claimant, check_agent_busy=check_busy)

    @contextmanager
    def _locked(self, task_list_id: str) -> Iterator[Path]:
        tasks_dir = self.ensure_tasks_dir(task_list_id)
        lock_path = tasks_dir / ".lock"
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield tasks_dir
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_highwatermark(self, tasks_dir: Path) -> int:
        highwater_path = tasks_dir / ".highwatermark"
        try:
            highwater = int((highwater_path.read_text(encoding="utf-8") or "0").strip() or "0")
        except (OSError, ValueError):
            highwater = 0
        for task_path in tasks_dir.glob("*.json"):
            if task_path.stem.isdigit():
                highwater = max(highwater, int(task_path.stem))
        return highwater

    def _write_highwatermark(self, tasks_dir: Path, value: int) -> None:
        (tasks_dir / ".highwatermark").write_text(str(max(0, int(value))), encoding="utf-8")

    def _read_all_tasks(self, tasks_dir: Path) -> list[Task]:
        tasks: list[Task] = []
        for path in tasks_dir.glob("*.json"):
            task = self._read_task_file(path)
            if task is not None:
                tasks.append(task)
        tasks.sort(key=lambda item: _task_sort_key(item.id))
        return tasks

    def _read_task(self, tasks_dir: Path, task_id: str) -> Task | None:
        try:
            path = _task_path(tasks_dir, task_id)
        except ValueError:
            return None
        return self._read_task_file(path)

    def _read_task_file(self, path: Path) -> Task | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        task = Task.from_dict(data)
        if not task.id:
            task.id = path.stem
        return task

    def _write_task(self, tasks_dir: Path, task: Task) -> None:
        write_json_file(_task_path(tasks_dir, task.id), task.to_dict(include_compat=False))


def get_task_list_id(session: Any) -> str:
    value = getattr(session, "task_list_id", None)
    if value:
        return str(value)
    env_task_list_id = os.environ.get("BIGCODE_TASK_LIST_ID", "").strip()
    if env_task_list_id:
        return env_task_list_id
    config = getattr(session, "config", None)
    value = getattr(config, "task_default_list_id", None)
    if value:
        return str(value)
    return str(getattr(session, "session_id", "default") or "default")


def sanitize_task_list_id(task_list_id: str) -> str:
    value = _TASK_LIST_ID_RE.sub("-", str(task_list_id or "").strip()).strip("-")
    if value in {"", ".", ".."}:
        return "default"
    return value[:128]


def ensure_tasks_dir(project_state_dir: str | Path, task_list_id: str) -> Path:
    return TaskStore(project_state_dir).ensure_tasks_dir(task_list_id)


def reset_task_list(project_state_dir: str | Path, task_list_id: str) -> None:
    TaskStore(project_state_dir).reset_task_list(task_list_id)


def create_task(project_state_dir: str | Path, task_list_id: str, data: Any) -> Task:
    return TaskStore(project_state_dir).create_task(task_list_id, data)


def get_task(project_state_dir: str | Path, task_list_id: str, task_id: str) -> Task | None:
    return TaskStore(project_state_dir).get_task(task_list_id, task_id)


def list_tasks(project_state_dir: str | Path, task_list_id: str, *, status: str | None = None, owner: str | None = None) -> list[Task]:
    return TaskStore(project_state_dir).list_tasks(task_list_id, status=status, owner=owner)


def update_task(project_state_dir: str | Path, task_list_id: str, task_id: str, updates: Any) -> Task | None:
    return TaskStore(project_state_dir).update_task(task_list_id, task_id, updates)


def delete_task(project_state_dir: str | Path, task_list_id: str, task_id: str) -> bool:
    return TaskStore(project_state_dir).delete_task(task_list_id, task_id)


def block_task(project_state_dir: str | Path, task_list_id: str, from_task_id: str, to_task_id: str) -> tuple[Task, Task]:
    return TaskStore(project_state_dir).block_task(task_list_id, from_task_id, to_task_id)


def claim_task(
    project_state_dir: str | Path,
    task_list_id: str,
    task_id: str,
    claimant: str,
    *,
    check_agent_busy: bool = False,
) -> TaskClaimResult:
    return TaskStore(project_state_dir).claim_task(task_list_id, task_id, claimant, check_agent_busy=check_agent_busy)


def unassign_owner_tasks(
    project_state_dir: str | Path,
    task_list_id: str,
    owner_names: list[str],
    reason: str = "",
) -> list[Task]:
    return TaskStore(project_state_dir).unassign_owner_tasks(task_list_id, owner_names, reason)


def unresolved_blockers(task: Task, tasks: Mapping[str, Task]) -> list[str]:
    return [
        blocker_id
        for blocker_id in task.blocked_by
        if (blocker := tasks.get(blocker_id)) is not None and blocker.status != "completed"
    ]


def task_to_public_dict(task: Task, tasks: Mapping[str, Task] | None = None) -> dict[str, Any]:
    data = task.to_dict()
    if tasks is not None:
        data["unresolved_blocked_by"] = unresolved_blockers(task, tasks)
    return data


def _task_list_dir(project_state_dir: Path, task_list_id: str) -> Path:
    return project_state_dir / "tasks" / sanitize_task_list_id(task_list_id)


def _task_path(tasks_dir: Path, task_id: str) -> Path:
    normalized = str(task_id or "").strip()
    if not normalized or not _TASK_ID_RE.match(normalized):
        raise ValueError(f"invalid task id: {task_id!r}")
    return tasks_dir / f"{normalized}.json"


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError:
        return


def _to_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_unset=True)
    if hasattr(value, "__dict__"):
        return {k: v for k, v in vars(value).items() if not k.startswith("_")}
    return {}


def _fields_set(value: Any) -> set[str]:
    fields = getattr(value, "model_fields_set", None)
    if fields is None:
        fields = getattr(value, "__fields_set__", None)
    return {str(item) for item in fields or set()}


def _has_any(raw: Mapping[str, Any], source: Any, *names: str) -> bool:
    if any(name in raw for name in names):
        return True
    fields = _fields_set(source)
    return any(name in fields for name in names)


def _first_present(raw: Mapping[str, Any], source: Any, *names: str) -> Any:
    for name in names:
        if name in raw:
            return raw[name]
    for name in names:
        if _has_any(raw, source, name):
            return getattr(source, name, None)
    return None


def _blank_to_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = [value]
    elif isinstance(value, list | tuple | set):
        raw_items = list(value)
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _dict_or_empty(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return dict(to_jsonable(value))


def _append_unique(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def _task_sort_key(task_id: str) -> tuple[int, int | str]:
    return (0, int(task_id)) if str(task_id).isdigit() else (1, str(task_id))
