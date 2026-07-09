from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from bigcode.config.models import ResolvedModel, RuntimeConfig
from bigcode.mcp import McpClientManager
from bigcode.skills import SkillRegistry, load_skills
from bigcode.tools import ToolRegistry, build_default_registry


DiagnosticStatus = Literal["OK", "WARN", "ERROR"]


@dataclass(frozen=True)
class DiagnosticItem:
    status: DiagnosticStatus
    category: str
    name: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class DoctorReport:
    items: list[DiagnosticItem] = field(default_factory=list)
    probe_enabled: bool = True
    active_model_ref: str | None = None

    @property
    def has_errors(self) -> bool:
        return any(item.status == "ERROR" for item in self.items)

    @property
    def has_warnings(self) -> bool:
        return any(item.status == "WARN" for item in self.items)

    @property
    def overall_status(self) -> DiagnosticStatus:
        if self.has_errors:
            return "ERROR"
        if self.has_warnings:
            return "WARN"
        return "OK"

    def add(self, status: DiagnosticStatus, category: str, name: str, message: str, **details: Any) -> None:
        self.items.append(DiagnosticItem(status, category, name, message, details))


async def build_doctor_report(
    config: RuntimeConfig,
    *,
    model_ref: str | None = None,
    probe: bool = True,
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
    registry: ToolRegistry | None = None,
    skill_registry: SkillRegistry | None = None,
    mcp_manager: McpClientManager | None = None,
) -> DoctorReport:
    env = env or os.environ
    active_model_ref = model_ref or config.default_model_ref
    report = DoctorReport(probe_enabled=probe, active_model_ref=active_model_ref)

    _check_config(config, report)
    _check_workspace(config, report)
    _check_sandbox(config, report)
    _check_plugins(config, report)
    active_model = _check_models(config, active_model_ref, report, env)
    _check_tools(report, registry)
    _check_skills(config, report, skill_registry)
    await _check_mcp(config, report, probe=probe, mcp_manager=mcp_manager)
    if not any(item.category == "mcp" and item.status in {"WARN", "ERROR"} for item in report.items):
        await _check_provider_probe(active_model, report, probe=probe, timeout=timeout, env=env)
    elif active_model is not None:
        report.add("WARN", "provider", "probe", "provider probe skipped because MCP diagnostics reported local issues")
    return report


def render_doctor_report(report: DoctorReport) -> str:
    lines = [
        "BigCode doctor",
        f"Status: {report.overall_status}",
        f"Probe: {'enabled' if report.probe_enabled else 'disabled'}",
    ]
    if report.active_model_ref:
        lines.append(f"Active model: {report.active_model_ref}")
    lines.append("")

    grouped: dict[str, list[DiagnosticItem]] = defaultdict(list)
    for item in report.items:
        grouped[item.category].append(item)

    for category in sorted(grouped):
        lines.append(f"{category}:")
        for item in grouped[category]:
            lines.append(f"  [{item.status}] {item.name}: {item.message}")
            for key, value in sorted(item.details.items()):
                rendered = _render_detail(value)
                if rendered:
                    lines.append(f"      {key}: {rendered}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _check_config(config: RuntimeConfig, report: DoctorReport) -> None:
    if config.config_errors:
        for error in config.config_errors:
            report.add("WARN", "config", "configuration", error)
    else:
        report.add("OK", "config", "configuration", "configuration files parsed without warnings")
    report.add(
        "OK",
        "config",
        "config roots",
        f"{len(config.config_roots)} config root(s) considered",
        roots=[str(path) for path in config.config_roots],
    )


def _check_workspace(config: RuntimeConfig, report: DoctorReport) -> None:
    report.add("OK", "workspace", "cwd", str(config.cwd))
    report.add("OK", "workspace", "repo root", str(config.repo_root))
    missing_roots = [str(path) for path in config.workspace_roots if not path.exists()]
    if missing_roots:
        report.add("ERROR", "workspace", "workspace roots", "one or more workspace roots do not exist", roots=missing_roots)
    else:
        report.add("OK", "workspace", "workspace roots", f"{len(config.workspace_roots)} workspace root(s)", roots=[str(path) for path in config.workspace_roots])
    home_status = "OK" if config.bigcode_home.exists() else "WARN"
    home_msg = str(config.bigcode_home) if config.bigcode_home.exists() else f"{config.bigcode_home} does not exist yet"
    report.add(home_status, "workspace", "bigcode home", home_msg)


def _check_sandbox(config: RuntimeConfig, report: DoctorReport) -> None:
    from bigcode.sandbox import check_dependencies, detect_platform

    sc = config.sandbox_config
    if sc is None or not sc.enabled:
        report.add("OK", "sandbox", "status", "sandbox is disabled")
        return

    platform = detect_platform()
    if platform not in ("linux", "wsl"):
        report.add(
            "ERROR" if sc.fail_if_unavailable else "WARN",
            "sandbox",
            "platform",
            f"sandbox.enabled is set but {platform} is not supported (requires Linux or WSL2)",
        )
        return

    report.add("OK", "sandbox", "platform", f"supported platform: {platform}")

    deps = check_dependencies()
    if deps.errors:
        report.add(
            "ERROR" if sc.fail_if_unavailable else "WARN",
            "sandbox",
            "dependencies",
            f"missing: {', '.join(deps.errors)}",
        )
    else:
        report.add("OK", "sandbox", "dependencies", "bwrap is available")

    for warning in deps.warnings:
        report.add("WARN", "sandbox", "dependencies", warning)

    report.add(
        "OK",
        "sandbox",
        "configuration",
        f"autoAllow={sc.auto_allow_bash_if_sandboxed}, "
        f"allowUnsandboxed={sc.allow_unsandboxed_commands}, "
        f"excludedCommands={len(sc.excluded_commands)}",
        filesystem_deny_write_count=len(sc.filesystem.deny_write),
        filesystem_deny_read_count=len(sc.filesystem.deny_read),
        network_allowed_domains=sc.network.allowed_domains,
        network_denied_domains=sc.network.denied_domains,
    )


def _check_models(
    config: RuntimeConfig,
    active_model_ref: str | None,
    report: DoctorReport,
    env: dict[str, str],
) -> ResolvedModel | None:
    if not config.models:
        report.add("ERROR", "provider", "models registry", "no models are configured")
        return None
    report.add("OK", "provider", "models registry", f"{len(config.models)} model(s) configured")
    if not active_model_ref:
        report.add("ERROR", "provider", "active model", "no default model configured; set models.json default_model or pass --model")
        return None
    model = config.models.get(active_model_ref)
    if not model:
        report.add("ERROR", "provider", "active model", f"model {active_model_ref!r} is not present in models registry")
        return None

    report.add(
        "OK",
        "provider",
        "active profile",
        f"{model.protocol} provider {model.provider!r} -> model id {model.model_id!r}",
        base_url=model.base_url,
        api_key_env=model.api_key_env or "(none)",
        capabilities=_capabilities(model),
        context_window=model.context_window,
        max_output_tokens=model.max_output_tokens,
        protocol=model.protocol,
    )
    if model.api_key_env:
        if env.get(model.api_key_env):
            report.add("OK", "provider", "api key", f"environment variable {model.api_key_env} is set")
        elif _has_auth_header(model.default_headers):
            report.add("OK", "provider", "api key", "auth header is provided by provider default_headers", header="configured")
        else:
            report.add("ERROR", "provider", "api key", f"missing environment variable {model.api_key_env}")
    elif _has_auth_header(model.default_headers):
        report.add("OK", "provider", "api key", "auth header is provided by provider default_headers", header="configured")
    else:
        report.add("WARN", "provider", "api key", "no api_key_env or auth header configured; provider must allow unauthenticated requests")
    return model


def _check_tools(report: DoctorReport, registry: ToolRegistry | None) -> None:
    try:
        registry = registry or build_default_registry()
        tools = registry.list_tools()
    except Exception as exc:
        report.add("ERROR", "tools", "registry", f"failed to build default registry: {_format_exception(exc)}")
        return
    categories: dict[str, int] = defaultdict(int)
    for tool in tools:
        categories[str(tool.permission_category)] += 1
    report.add(
        "OK",
        "tools",
        "registry",
        f"{len(tools)} tool(s) registered",
        categories=dict(sorted(categories.items())),
        tools=[tool.name for tool in tools],
    )


def _check_skills(config: RuntimeConfig, report: DoctorReport, skill_registry: SkillRegistry | None) -> None:
    registry = skill_registry or load_skills(config.skill_roots, plugin_skills=config.plugin_skills)
    existing_roots = [str(path) for path in config.skill_roots if path.exists()]
    missing_roots = [str(path) for path in config.skill_roots if not path.exists()]
    report.add("OK", "skills", "roots", f"{len(existing_roots)} existing root(s), {len(missing_roots)} missing root(s)", existing=existing_roots, missing=missing_roots)
    counts = registry.status_counts()
    status: DiagnosticStatus = "WARN" if counts["failed"] else "OK"
    report.add(
        status,
        "skills",
        "registry",
        f"{counts['enabled']} enabled, {counts['disabled']} disabled, {counts['failed']} failed",
        skills=[skill.name for skill in registry.list()],
        counts=counts,
    )
    for item in registry.reports:
        if item.status == "disabled":
            report.add("WARN", "skills", item.name, item.reason or "skill disabled", source=item.source, path=item.path, plugin=item.plugin_name or "")
        elif item.status == "failed":
            report.add("WARN", "skills", item.name, item.reason or "skill failed to load", source=item.source, path=item.path, plugin=item.plugin_name or "")


def _check_plugins(config: RuntimeConfig, report: DoctorReport) -> None:
    existing_roots = [str(path) for path in config.plugin_roots if path.exists()]
    missing_roots = [str(path) for path in config.plugin_roots if not path.exists()]
    reports = config.plugin_reports
    enabled = [item for item in reports if item.status == "enabled"]
    disabled = [item for item in reports if item.status == "disabled"]
    failed = [item for item in reports if item.status == "failed"]
    overridden = [item for item in reports if item.status == "overridden"]
    status: DiagnosticStatus = "ERROR" if failed else ("WARN" if disabled or overridden else "OK")
    report.add(
        status,
        "plugin",
        "registry",
        f"{len(enabled)} enabled, {len(disabled)} disabled, {len(failed)} failed, {len(overridden)} overridden",
        existing=existing_roots,
        missing=missing_roots,
    )
    for item in reports:
        if item.status == "enabled":
            report.add(
                "OK",
                "plugin",
                item.name,
                f"{item.skills} skill(s), {item.agents} agent(s), {item.hooks} hook(s), {item.mcp_servers} MCP server(s)",
                source=item.source,
                path=item.path,
                warnings=item.reason,
            )
        elif item.status == "failed":
            report.add("ERROR", "plugin", item.name, item.reason or "plugin failed to load", source=item.source, path=item.path)
        elif item.status == "disabled":
            report.add("WARN", "plugin", item.name, item.reason or "plugin disabled", source=item.source, path=item.path)
        elif item.status == "overridden":
            report.add("WARN", "plugin", item.name, item.reason or "plugin overridden", source=item.source, path=item.path)


async def _check_mcp(
    config: RuntimeConfig,
    report: DoctorReport,
    *,
    probe: bool,
    mcp_manager: McpClientManager | None,
) -> None:
    manager = mcp_manager or McpClientManager(config.mcp_servers, enabled=config.mcp_enabled)
    if not config.mcp_enabled:
        report.add("OK", "mcp", "status", "MCP is disabled")
        return
    enabled_servers = [server for server in config.mcp_servers.values() if server.enabled]
    disabled_servers = [server.name for server in config.mcp_servers.values() if not server.enabled]
    report.add("OK", "mcp", "configuration", f"{len(enabled_servers)} enabled server(s), {len(disabled_servers)} disabled server(s)", disabled=disabled_servers)
    if not enabled_servers:
        return
    if not manager.fastmcp_available:
        report.add("WARN", "mcp", "fastmcp", "FastMCP is not installed; MCP tools will report dependency errors")
        return
    report.add("OK", "mcp", "fastmcp", "FastMCP is importable")
    if not probe:
        report.add("WARN", "mcp", "probe", "MCP discovery probe disabled")
        return
    for server in enabled_servers:
        try:
            capabilities = await manager.discover(server.name)
        except Exception as exc:
            report.add("ERROR", "mcp", server.name, f"discovery failed: {_format_exception(exc)}")
            continue
        status: DiagnosticStatus = "OK" if capabilities else "WARN"
        report.add(status, "mcp", server.name, f"{len(capabilities)} capability item(s) discovered")


async def _check_provider_probe(
    model: ResolvedModel | None,
    report: DoctorReport,
    *,
    probe: bool,
    timeout: float,
    env: dict[str, str],
) -> None:
    if not model:
        report.add("WARN", "provider", "probe", "provider probe skipped because active model is not resolved")
        return
    if not probe:
        report.add("WARN", "provider", "probe", "provider probe disabled")
        return
    if model.api_key_env and not env.get(model.api_key_env) and not _has_auth_header(model.default_headers):
        report.add("WARN", "provider", "probe", "provider probe skipped because API key is missing")
        return
    try:
        await probe_provider(model, timeout=timeout, env=env)
    except Exception as exc:
        report.add("ERROR", "provider", "probe", f"provider request failed: {_format_exception(exc)}")
        return
    report.add("OK", "provider", "probe", f"provider accepted a minimal {model.protocol} request")


async def probe_provider(model: ResolvedModel, *, timeout: float = 10.0, env: dict[str, str] | None = None) -> dict[str, Any]:
    env = env or os.environ
    api_key = env.get(model.api_key_env or "")
    headers = dict(model.default_headers)
    if model.protocol == "anthropic":
        headers.setdefault("anthropic-version", "2023-06-01")
        if api_key:
            headers["x-api-key"] = api_key
    elif model.protocol == "openai":
        if api_key and not _has_auth_header(headers):
            headers["authorization"] = f"Bearer {api_key}"
    else:
        raise RuntimeError(f"unsupported protocol {model.protocol!r}")
    headers.update(model.default_headers)
    if model.api_key_env and not api_key and not _has_auth_header(headers):
        raise RuntimeError(f"missing API key environment variable {model.api_key_env}")

    if model.protocol == "openai":
        url = f"{model.base_url.rstrip('/')}/responses"
        payload = {"model": model.model_id, "input": "ping", "max_output_tokens": 1}
    else:
        url = f"{model.base_url.rstrip('/')}/messages"
        payload = {
            "model": model.model_id,
            "system": "BigCode doctor probe.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "ping"}]}],
            "max_tokens": 1,
        }
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("provider response was not valid JSON") from exc
    return data if isinstance(data, dict) else {"response": data}


def _capabilities(model: ResolvedModel) -> list[str]:
    caps = []
    if model.capabilities.supports_images:
        caps.append("images")
    if model.capabilities.supports_tools:
        caps.append("tools")
    if model.capabilities.supports_parallel_tool_calls:
        caps.append("parallel_tools")
    if model.capabilities.supports_thinking:
        caps.append("thinking")
    return caps or ["text"]


def _has_auth_header(headers: dict[str, str]) -> bool:
    lowered = {key.lower() for key in headers}
    return bool(lowered.intersection({"x-api-key", "authorization", "api-key"}))


def _format_exception(exc: Exception) -> str:
    return str(exc).strip() or exc.__class__.__name__


def _render_detail(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        if not value:
            return "{}"
        return ", ".join(f"{key}={val}" for key, val in value.items())
    if isinstance(value, (list, tuple, set)):
        values = [str(item) for item in value]
        if len(values) > 12:
            values = [*values[:12], f"... +{len(value) - 12} more"]
        return ", ".join(values) if values else "[]"
    return str(value)
