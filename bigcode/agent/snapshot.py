"""保存和读取会话快照缓存。

学习思路：真实 resume 以 transcript JSONL replay 为准；这里的 snapshot 主要服务列表展示和旧数据兼容。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bigcode.utils.jsonio import read_json_file, to_jsonable, write_json_file


SNAPSHOT_VERSION = 2
DEFAULT_MAX_SESSION_AGE_DAYS = 30
SESSION_COUNTER_FILE = "session_counter"


@dataclass
class SessionSnapshot:
    """可持久化的会话快照缓存。

    它保存列表展示所需的摘要状态；真实恢复状态来自 transcript replay。
    """
    session_id: str
    cwd: str
    repo_root: str
    model: str | None
    permission_mode: str
    task_list_id: str
    transcript_path: str
    message_count: int
    read_file_snapshots: list[dict[str, Any]] = field(default_factory=list)
    loaded_skills: list[str] = field(default_factory=list)
    active_skills: dict[str, str] = field(default_factory=dict)
    last_verification: dict[str, Any] | None = None
    system_prompt: str | None = None
    compact_auto_failures: int = 0
    compact_turn_index: int = 0
    tool_budget_seen_ids: list[str] = field(default_factory=list)
    tool_budget_replacements: dict[str, str] = field(default_factory=dict)
    team_name: str | None = None
    teammate_name: str | None = None
    team_role: str | None = None
    plan_state: dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)
    version: int = SNAPSHOT_VERSION


@dataclass(frozen=True)
class SessionListItem:
    """结构化结果数据。

    这种 dataclass 主要用于在模块之间传递信息，比直接使用 dict 更容易看出字段含义。
    """
    session_id: str
    cwd: str
    model: str | None
    message_count: int
    updated_at: float
    transcript_path: str
    snapshot_path: str | None = None


def session_snapshot_path(project_state_dir: Path, session_id: str) -> Path:
    """根据项目状态目录和 session_id 计算快照文件路径。"""
    return project_state_dir / "sessions" / f"{session_id}.json"


def next_session_id(project_state_dir: Path) -> str:
    """Allocate a monotonically increasing human-readable session id."""
    counter_path = project_state_dir / SESSION_COUNTER_FILE
    current = _read_counter(counter_path)
    highest = max(current, _highest_session_number(project_state_dir))
    next_number = highest + 1
    try:
        counter_path.parent.mkdir(parents=True, exist_ok=True)
        counter_path.write_text(str(next_number), encoding="utf-8")
    except OSError:
        pass
    return f"session_{next_number:06d}"


def save_session_snapshot(project_state_dir: Path, snapshot: SessionSnapshot) -> Path:
    """把 SessionSnapshot 写到 sessions/<session_id>.json。"""
    path = session_snapshot_path(project_state_dir, snapshot.session_id)
    data = to_jsonable(snapshot)
    data["updated_at"] = time.time()
    write_json_file(path, data)
    return path


def load_session_snapshot(project_state_dir: Path, session_id: str) -> SessionSnapshot | None:
    """从磁盘或配置中加载数据，并转换成项目内部结构。"""
    data, error = read_json_file(session_snapshot_path(project_state_dir, session_id))
    if error or not data:
        return None
    return _snapshot_from_dict(data)


def list_session_snapshots(project_state_dir: Path) -> list[SessionListItem]:
    """列出可恢复会话，优先读取 snapshot，必要时回退到 transcript。"""
    items: dict[str, SessionListItem] = {}
    sessions_dir = project_state_dir / "sessions"
    if sessions_dir.exists():
        # 新版本会话都会有 snapshot，里面包含 cwd/model/artifact 等摘要。
        for path in sessions_dir.glob("*.json"):
            data, error = read_json_file(path)
            if error or not data:
                continue
            snapshot = _snapshot_from_dict(data)
            if snapshot is None:
                continue
            items[snapshot.session_id] = SessionListItem(
                session_id=snapshot.session_id,
                cwd=snapshot.cwd,
                model=snapshot.model,
                message_count=snapshot.message_count,
                updated_at=snapshot.updated_at,
                transcript_path=snapshot.transcript_path,
                snapshot_path=str(path),
            )

    transcripts_dir = project_state_dir / "transcripts"
    if transcripts_dir.exists():
        # 旧会话或异常情况下可能只有 transcript 没有 snapshot。
        # 这里仍然列出来，让用户可以看到并尝试恢复。
        for path in transcripts_dir.glob("*.jsonl"):
            session_id = path.stem
            if session_id in items:
                continue
            try:
                updated_at = path.stat().st_mtime
            except OSError:
                updated_at = 0.0
            from bigcode.context.transcript import Transcript

            replayed = Transcript(path).replay()
            items[session_id] = SessionListItem(
                session_id=session_id,
                cwd=replayed.state.cwd,
                model=replayed.state.model,
                message_count=len(replayed.messages),
                updated_at=updated_at,
                transcript_path=str(path),
                snapshot_path=None,
            )
    return sorted(items.values(), key=lambda item: item.updated_at, reverse=True)


def cleanup_old_sessions(project_state_dir: Path, *, max_age_days: int = DEFAULT_MAX_SESSION_AGE_DAYS) -> None:
    """Remove inactive session metadata, transcripts, and tool artifacts."""
    cutoff = time.time() - max_age_days * 24 * 60 * 60
    for item in list_session_snapshots(project_state_dir):
        if not item.updated_at or item.updated_at >= cutoff:
            continue
        if item.snapshot_path:
            _unlink_file(Path(item.snapshot_path))
        if item.transcript_path:
            _unlink_file(Path(item.transcript_path))
        _remove_tree(project_state_dir / "tool-results" / item.session_id)


def _unlink_file(path: Path) -> None:
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def _remove_tree(path: Path) -> None:
    if not path.exists():
        return
    try:
        for child in path.iterdir():
            if child.is_dir():
                _remove_tree(child)
            else:
                _unlink_file(child)
        path.rmdir()
    except OSError:
        pass


def _read_counter(path: Path) -> int:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def _highest_session_number(project_state_dir: Path) -> int:
    highest = 0
    for directory, suffix in (
        (project_state_dir / "sessions", ".json"),
        (project_state_dir / "transcripts", ".jsonl"),
    ):
        if not directory.exists():
            continue
        for path in directory.glob(f"session_*{suffix}"):
            number = _session_number(path.name[: -len(suffix)])
            highest = max(highest, number)
    return highest


def _session_number(session_id: str) -> int:
    if not session_id.startswith("session_"):
        return 0
    tail = session_id.removeprefix("session_")
    return int(tail) if tail.isdigit() else 0


def _snapshot_from_dict(data: dict[str, Any]) -> SessionSnapshot | None:
    """把 JSON dict 容错转换为 SessionSnapshot。"""
    try:
        # session_id 是最小必需字段；没有它就无法确定这是谁的快照。
        session_id = str(data["session_id"])
    except Exception:
        return None

    # 下面几个字段历史上可能不存在或类型不对，统一降级为空结构。
    read_file_snapshots = data.get("read_file_snapshots") or []
    if not isinstance(read_file_snapshots, list):
        read_file_snapshots = []
    loaded_skills = data.get("loaded_skills") or []
    if not isinstance(loaded_skills, list):
        loaded_skills = []
    active_skills = data.get("active_skills") or {}
    if not isinstance(active_skills, dict):
        active_skills = {}
    last_verification = data.get("last_verification")
    if not isinstance(last_verification, dict):
        last_verification = None
    plan_state = data.get("plan_state") or {}
    if not isinstance(plan_state, dict):
        plan_state = {}
    return SessionSnapshot(
        session_id=session_id,
        cwd=str(data.get("cwd") or ""),
        repo_root=str(data.get("repo_root") or ""),
        model=str(data["model"]) if data.get("model") else None,
        permission_mode=str(data.get("permission_mode") or "default"),
        task_list_id=str(data.get("task_list_id") or session_id),
        transcript_path=str(data.get("transcript_path") or ""),
        message_count=_int_or_zero(data.get("message_count")),
        read_file_snapshots=[item for item in read_file_snapshots if isinstance(item, dict)],
        loaded_skills=[str(item) for item in loaded_skills if isinstance(item, str)],
        active_skills={str(k): str(v) for k, v in active_skills.items() if isinstance(k, str) and isinstance(v, str)},
        last_verification=last_verification,
        system_prompt=str(data["system_prompt"]) if data.get("system_prompt") else None,
        compact_auto_failures=_int_or_zero(data.get("compact_auto_failures")),
        compact_turn_index=_int_or_zero(data.get("compact_turn_index")),
        tool_budget_seen_ids=[
            str(item) for item in (data.get("tool_budget_seen_ids") or [])
        ],
        tool_budget_replacements={
            str(k): str(v) for k, v in (data.get("tool_budget_replacements") or {}).items()
        },
        team_name=str(data["team_name"]) if data.get("team_name") else None,
        teammate_name=str(data["teammate_name"]) if data.get("teammate_name") else None,
        team_role=str(data["team_role"]) if data.get("team_role") else None,
        plan_state=dict(plan_state),
        updated_at=float(data.get("updated_at") or 0.0),
        version=_int_or_zero(data.get("version")) or SNAPSHOT_VERSION,
    )


def _int_or_zero(value: Any) -> int:
    """把任意值转成 int，失败时返回 0。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
