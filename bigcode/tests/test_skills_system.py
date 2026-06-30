from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bigcode.agent.session import AgentSession
from bigcode.config.models import CompactConfig, RuntimeConfig
from bigcode.defaults import ensure_default_resources
from bigcode.skills import load_skills
from bigcode.skills.parser import substitute_arguments
from bigcode.tools.permissions import decide_permission
from bigcode.tools.permissions import ToolPermissionContext
from bigcode.tools.registry import build_default_registry
from bigcode.tools.skills.SkillLoad import SkillLoadInput, SkillLoadTool
from bigcode.tools.runner import ToolUse
from bigcode.tools.web_search.WebSearch import WebSearchInput, WebSearchTool


class SkillSystemTests(unittest.TestCase):
    def test_substitute_arguments_appends_when_placeholder_missing(self) -> None:
        prompt = "Use this skill."
        rendered = substitute_arguments(prompt, "今年我广东高考考了650")
        self.assertIn("## Skill Arguments", rendered)
        self.assertIn("今年我广东高考考了650", rendered)

    def test_substitute_arguments_replaces_placeholder_when_present(self) -> None:
        prompt = "Question:\n$ARGUMENTS"
        rendered = substitute_arguments(prompt, "test args")
        self.assertEqual(rendered, "Question:\ntest args")

    def test_load_skills_requires_frontmatter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            skill_dir = root / "review"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text("plain text only", encoding="utf-8")
            registry = load_skills([root], include_builtin=False)
            self.assertEqual(registry.list(), [])
            self.assertEqual(registry.status_counts()["failed"], 1)

    def test_load_skills_parses_mewcode_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            skill_dir = root / "review"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                """---
name: review
description: Review code
mode: fork
context: recent
allowedTools:
  - Read
  - Grep
model: test-model
---
Use this skill for review.
""",
                encoding="utf-8",
            )
            registry = load_skills([root], include_builtin=False)
            skill = registry.get("review")
            self.assertIsNotNone(skill)
            assert skill is not None
            self.assertEqual(skill.mode, "fork")
            self.assertEqual(skill.context, "recent")
            self.assertEqual(skill.allowed_tools, ["Read", "Grep"])
            self.assertEqual(skill.model, "test-model")
            self.assertIn("Use this skill", skill.prompt_body)

    def test_runtime_config_seeds_default_skills_to_home(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            home = Path(td) / "home"
            root.mkdir()
            cfg = root / ".bigcode"
            cfg.mkdir()
            (cfg / "models.json").write_text(
                """
                {
                  "default_model": "local:test",
                  "providers": {
                    "local": {
                      "protocol": "anthropic",
                      "base_url": "https://api.example.test/v1",
                      "models": {"test": {"id": "test-model", "context_window": 128000}}
                    }
                  }
                }
                """,
                encoding="utf-8",
            )
            from bigcode.config import load_runtime_config

            config = load_runtime_config(root, env={"BIGCODE_HOME": str(home)})
            registry = load_skills(config.skill_roots)

            self.assertTrue((home / "skills" / "code-review" / "SKILL.md").is_file())
            self.assertIsNotNone(registry.get("code-review"))
            self.assertIsNotNone(registry.get("repo-map"))
            self.assertIsNotNone(registry.get("test-debug"))

    def test_default_resource_seeding_does_not_overwrite_user_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            skill = home / "skills" / "code-review" / "SKILL.md"
            agent = home / "agents" / "Explore.md"
            skill.parent.mkdir(parents=True)
            agent.parent.mkdir(parents=True)
            skill.write_text("custom skill", encoding="utf-8")
            agent.write_text("custom agent", encoding="utf-8")

            ensure_default_resources(home)

            self.assertEqual(skill.read_text(encoding="utf-8"), "custom skill")
            self.assertEqual(agent.read_text(encoding="utf-8"), "custom agent")

    def test_skill_load_activates_skill_and_registers_directory_tools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            skill_root = root / "skills" / "review"
            skill_root.mkdir(parents=True)
            (skill_root / "references").mkdir()
            (skill_root / "SKILL.md").write_text(
                """---
name: review
description: Review code
mode: inline
context: full
---
Use this skill.
""",
                encoding="utf-8",
            )
            (skill_root / "tool.json").write_text(
                """{"name":"skill_lookup","description":"lookup","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}""",
                encoding="utf-8",
            )
            (skill_root / "references" / "skill_lookup.py").write_text(
                "def execute(query=''):\n    return f'lookup:{query}'\n",
                encoding="utf-8",
            )
            session = _build_session(root, [root / "skills"])
            tool = SkillLoadTool()
            result = asyncio.run(tool.call(SkillLoadInput(name="review"), session.make_tool_context()))
            self.assertIn("review", session.active_skill_names())
            self.assertIn("skill_lookup", result.data["tools_registered"])
            dynamic_tool = session.registry.get("skill_lookup")
            self.assertIsNotNone(dynamic_tool)

    def test_websearch_returns_error_when_backend_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            session = _build_session(root, [])
            session.approval_callback = _approve_all
            tool_use = ToolUse(id="toolu_1", name="WebSearch", input={"query": "2026 高考 650分 985 工科"})
            events = list(asyncio.run(_collect_tool_events(session, tool_use)))
            completed = next(event for event in events if getattr(event, "event_type", "") == "tool_completed")
            self.assertTrue(completed.is_error)
            error = next(event for event in events if getattr(event, "event_type", "") == "error")
            self.assertIn("WebSearch backend is not configured", error.message)

    def test_websearch_skips_network_approval_when_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            session = _build_session(root, [])
            tool = WebSearchTool()
            input_model = WebSearchInput(query="2025 广东 高考 680 工科")
            decision = asyncio.run(decide_permission(tool, input_model, session.make_tool_context()))
            self.assertEqual(decision.behavior, "allow")


async def _collect_tool_events(session: AgentSession, tool_use: ToolUse) -> list[object]:
    out: list[object] = []
    async for item in session.runner.run_one_stream(tool_use, session.make_tool_context()):
        out.append(item)
    return out


async def _approve_all(_: str) -> bool:
    return True


def _build_session(root: Path, skill_roots: list[Path]) -> AgentSession:
    config = RuntimeConfig(
        cwd=root,
        repo_root=root,
        bigcode_home=root / ".bigcode-home",
        project_state_dir=root / ".bigcode-state",
        config_roots=[],
        default_model_ref="test-model",
        models={"test-model": SimpleNamespace(ref="test-model", protocol="openai", context_window=32000)},
        workspace_roots=[root],
        permission_context=ToolPermissionContext(mode="default"),
        mcp_servers={},
        mcp_enabled=False,
        skill_roots=skill_roots,
        agent_roots=[],
        instruction_paths=[],
        plan_default_dir=root / ".plans",
        compact=CompactConfig(),
        sandbox_config=None,
        task_default_list_id=None,
        config_errors=[],
    )
    return AgentSession(
        config,
        registry=build_default_registry(),
        persist_snapshot=False,
        load_transcript=False,
    )
