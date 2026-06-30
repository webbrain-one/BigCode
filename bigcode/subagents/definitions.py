"""SubAgent definition parsing and loading."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
from pathlib import Path
from typing import Any

import yaml


log = logging.getLogger(__name__)

VALID_PERMISSION_MODES = {"default", "acceptEdits", "dontAsk", "plan", ""}
VALID_ISOLATION_MODES = {"", "worktree"}


class AgentDefinitionError(Exception):
    """Raised when an agent definition file is invalid."""


@dataclass(frozen=True)
class AgentDefinition:
    """A definition-based SubAgent configuration."""

    name: str
    description: str
    system_prompt: str
    tools: list[str] | None = None
    disallowed_tools: list[str] = field(default_factory=list)
    model: str | None = None
    permission_mode: str | None = None
    max_turns: int = 50
    background: bool = False
    isolation: str = ""
    file_path: Path | None = None
    source: str = "user"


def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and Markdown body from an agent definition."""
    stripped = raw.lstrip()
    if not stripped.startswith("---"):
        raise AgentDefinitionError("Missing YAML frontmatter (must start with ---).")
    end = stripped.find("---", 3)
    if end == -1:
        raise AgentDefinitionError("Unclosed YAML frontmatter (missing closing ---).")
    yaml_block = stripped[3:end]
    body = stripped[end + 3 :].lstrip("\n")
    try:
        meta = yaml.safe_load(yaml_block)
    except yaml.YAMLError as exc:
        raise AgentDefinitionError(f"Invalid YAML frontmatter: {exc}") from exc
    if not isinstance(meta, dict):
        raise AgentDefinitionError("Frontmatter must be a YAML mapping.")
    return meta, body


def parse_agent_definition(raw: str, *, source: str = "builtin", file_path: Path | None = None) -> AgentDefinition:
    """Parse one Markdown agent definition."""
    meta, body = parse_frontmatter(raw)
    _validate_meta(meta, source=str(file_path or source))
    tools = _optional_string_list(meta.get("tools"), field_name="tools")
    disallowed = _string_list(meta.get("disallowedTools"), field_name="disallowedTools")
    model = str(meta.get("model", "") or "") or None
    permission_mode = str(meta.get("permissionMode", "") or "") or None
    isolation = str(meta.get("isolation", "") or "")
    return AgentDefinition(
        name=str(meta["name"]),
        description=str(meta["description"]),
        system_prompt=body,
        tools=tools,
        disallowed_tools=disallowed,
        model=model,
        permission_mode=permission_mode,
        max_turns=int(meta.get("maxTurns", 50)),
        background=bool(meta.get("background", False)),
        isolation=isolation,
        file_path=file_path,
        source=source,
    )


def parse_agent_file(path: Path, *, source: str) -> AgentDefinition:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AgentDefinitionError(f"Cannot read agent file {path}: {exc}") from exc
    return parse_agent_definition(raw, source=source, file_path=path)


class AgentDefinitionLoader:
    """Load SubAgent definitions from configured disk roots."""

    def __init__(self, roots: list[Path], *, enable_verification: bool = False) -> None:
        self.roots = list(roots)
        self.enable_verification = enable_verification
        self._agents: dict[str, AgentDefinition] = {}

    def load_all(self) -> dict[str, AgentDefinition]:
        seen: dict[str, AgentDefinition] = {}
        for root in self.roots:
            source = _source_for_root(root)
            for definition in self._scan_directory(root, source):
                seen.setdefault(definition.name, definition)
        self._agents = _with_legacy_aliases(seen)
        return dict(self._agents)

    def get(self, name: str) -> AgentDefinition | None:
        if not self._agents:
            self.load_all()
        definition = self._agents.get(name)
        if definition is None:
            return None
        if definition.file_path is not None and definition.file_path.exists():
            try:
                reloaded = parse_agent_file(definition.file_path, source=definition.source)
                self._agents[definition.name] = reloaded
                self._agents[name] = reloaded
                return reloaded
            except AgentDefinitionError as exc:
                log.warning("SubAgent hot reload failed for %s: %s", definition.file_path, exc)
        return definition

    def list_agents(self) -> list[AgentDefinition]:
        if not self._agents:
            self.load_all()
        out: list[AgentDefinition] = []
        seen: set[str] = set()
        for definition in self._agents.values():
            if definition.name in seen:
                continue
            seen.add(definition.name)
            out.append(definition)
        return sorted(out, key=lambda item: item.name.lower())

    def _scan_directory(self, path: Path, source: str) -> list[AgentDefinition]:
        if not path.is_dir():
            return []
        results: list[AgentDefinition] = []
        for entry in sorted(path.iterdir()):
            if not entry.is_file() or entry.suffix.lower() != ".md":
                continue
            try:
                results.append(parse_agent_file(entry, source=source))
            except AgentDefinitionError as exc:
                log.warning("Skipping SubAgent definition %s: %s", entry, exc)
        return results

def get_builtin_agents() -> list[AgentDefinition]:
    """Return default user-level definitions. Kept for compatibility with existing callers."""
    from bigcode.defaults import ensure_default_resources

    home = Path.home() / ".bigcode"
    ensure_default_resources(home)
    return AgentDefinitionLoader([home / "agents"], enable_verification=True).list_agents()


def builtin_agent_map() -> dict[str, AgentDefinition]:
    """Return built-in definitions plus legacy aliases."""
    return _with_legacy_aliases({agent.name: agent for agent in get_builtin_agents()})


def _validate_meta(meta: dict[str, Any], *, source: str) -> None:
    ctx = f" in {source}" if source else ""
    if "name" not in meta or not str(meta.get("name") or "").strip():
        raise AgentDefinitionError(f"Missing required field 'name'{ctx}.")
    if "description" not in meta or not str(meta.get("description") or "").strip():
        raise AgentDefinitionError(f"Missing required field 'description'{ctx}.")
    max_turns = meta.get("maxTurns", 50)
    if not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns <= 0:
        raise AgentDefinitionError(f"Invalid maxTurns {max_turns!r}{ctx}: must be a positive integer.")
    permission_mode = str(meta.get("permissionMode", "") or "")
    if permission_mode not in VALID_PERMISSION_MODES:
        raise AgentDefinitionError(
            f"Invalid permissionMode {permission_mode!r}{ctx}: must be one of default, acceptEdits, dontAsk, plan."
        )
    isolation = str(meta.get("isolation", "") or "")
    if isolation not in VALID_ISOLATION_MODES:
        raise AgentDefinitionError(f"Invalid isolation {isolation!r}{ctx}: must be empty or worktree.")
    _optional_string_list(meta.get("tools"), field_name="tools")
    _string_list(meta.get("disallowedTools"), field_name="disallowedTools")


def _optional_string_list(value: Any, *, field_name: str) -> list[str] | None:
    if value is None:
        return None
    return _string_list(value, field_name=field_name)


def _string_list(value: Any, *, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise AgentDefinitionError(f"{field_name} must be a list of strings.")
    return list(value)


def _source_for_root(root: Path) -> str:
    text = str(root.expanduser())
    if text.startswith(str(Path.home() / ".bigcode")):
        return "user"
    return "project"


def _with_legacy_aliases(agents: dict[str, AgentDefinition]) -> dict[str, AgentDefinition]:
    result = dict(agents)
    aliases = {
        "explorer": "Explore",
        "planAgent": "Plan",
    }
    if "code-reviewer" not in result and "Verification" in result:
        result["code-reviewer"] = replace(
            result["Verification"],
            name="code-reviewer",
            description="Read-only reviewer for bugs, regressions, and missing tests.",
            background=False,
        )
    for alias, canonical in aliases.items():
        if alias not in result and canonical in result:
            result[alias] = result[canonical]
    return result
