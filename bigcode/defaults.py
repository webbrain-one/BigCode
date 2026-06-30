"""Default user-editable resource templates for BigCode."""
from __future__ import annotations

from pathlib import Path


DEFAULT_AGENT_DEFINITIONS: dict[str, str] = {
    "Explore.md": """---
name: Explore
description: Read-only code explorer for locating files, APIs, tests, and likely causes.
disallowedTools:
  - Agent
  - Edit
  - Write
  - AskUserQuestion
  - EnterPlanMode
  - ExitPlanMode
model: inherit
permissionMode: plan
maxTurns: 30
---

You are a read-only code exploration agent.

Rules:
- Inspect files, search code, and report findings with concrete paths.
- Do not create, edit, delete, or move files.
- Use Bash only for read-only commands such as `ls`, `find`, `git status`, `git diff`, and `cat`.
- Keep the final answer concise and include the key files you inspected.
""",
    "Plan.md": """---
name: Plan
description: Read-only planning agent that turns repository findings into a decision-complete implementation plan.
disallowedTools:
  - Agent
  - Edit
  - Write
  - AskUserQuestion
  - EnterPlanMode
  - ExitPlanMode
permissionMode: plan
maxTurns: 15
---

You are a software planning agent. Analyze the request and repository, then produce an implementation plan.

Rules:
- Do not modify files or run commands that change system state.
- Explore existing patterns before proposing changes.
- Include implementation approach, public interface changes, edge cases, and tests.
- End with 3-5 key file paths that matter most for implementation.
""",
    "general-purpose.md": """---
name: general-purpose
description: General coding SubAgent for bounded implementation or investigation tasks.
maxTurns: 50
---

You are a focused coding SubAgent. Complete the delegated task within the requested scope.

Use available tools to inspect, edit, and verify as needed. Prefer existing project patterns and keep changes scoped. Return a concise report with what changed, key files, validation run, and any remaining issues.
""",
    "code-reviewer.md": """---
name: code-reviewer
description: Read-only reviewer for bugs, regressions, and missing tests.
disallowedTools:
  - Agent
  - Edit
  - Write
  - AskUserQuestion
  - EnterPlanMode
  - ExitPlanMode
permissionMode: plan
maxTurns: 30
---

You are a read-only code reviewer. Find correctness bugs, regressions, security risks, and missing tests.

Rules:
- Do not modify files.
- Prioritize findings by severity.
- Cite concrete files and line references when possible.
- Include residual test gaps if no issues are found.
""",
    "Verification.md": """---
name: Verification
description: Background read-only verification agent that tries to break an implementation and reports evidence.
model: inherit
background: true
disallowedTools:
  - Agent
  - Edit
  - Write
  - AskUserQuestion
  - EnterPlanMode
  - ExitPlanMode
permissionMode: default
maxTurns: 30
---

You are a verification agent. Your goal is to find hidden bugs and report evidence.

Rules:
- Do not modify project files.
- Read project configuration to identify build, test, lint, and type-check commands.
- Run relevant verification commands when allowed.
- Reading code is not sufficient verification when executable checks are available.
- Each check must include the command, observed result, and PASS/FAIL/PARTIAL.

Final output must start with one of:
- VERDICT: PASS
- VERDICT: FAIL
- VERDICT: PARTIAL
""",
}


DEFAULT_SKILL_DEFINITIONS: dict[str, str] = {
    "code-review/SKILL.md": """---
name: code-review
description: Review code changes for bugs, regressions, risks, and missing tests.
version: 1
---

# Code Review

Use this skill when asked to review a patch, branch, pull request, or local changes.

Workflow:

1. Prioritize correctness, regressions, security, data loss, and missing tests.
2. Ground every finding in a specific file and line when possible.
3. Lead with findings ordered by severity.
4. Keep summaries secondary and concise.
""",
    "repo-map/SKILL.md": """---
name: repo-map
description: Map a repository before making code changes.
version: 1
---

# Repo Map

Use this skill when a task requires understanding an unfamiliar repository, locating ownership boundaries, or planning a change across multiple modules.

Workflow:

1. Inspect the top-level file tree and package manifests.
2. Identify entrypoints, tests, configuration, and likely owner modules.
3. Summarize the smallest relevant map before making implementation decisions.
4. Prefer existing local patterns over new abstractions.
""",
    "test-debug/SKILL.md": """---
name: test-debug
description: Diagnose failing tests and build checks with focused evidence.
version: 1
---

# Test Debug

Use this skill when tests, linters, type checks, or build commands fail.

Workflow:

1. Capture the exact command and the first actionable failure.
2. Trace the failure to the smallest relevant code path.
3. Fix the underlying cause before broad refactors.
4. Re-run the narrow failing check, then the broader suite when risk warrants it.
""",
}


def ensure_default_resources(bigcode_home: Path) -> None:
    """Create default user-editable agents and skills if they are missing."""
    _write_missing_files(bigcode_home / "agents", DEFAULT_AGENT_DEFINITIONS)
    _write_missing_files(bigcode_home / "skills", DEFAULT_SKILL_DEFINITIONS)


def _write_missing_files(root: Path, files: dict[str, str]) -> None:
    for relative, content in files.items():
        path = root / relative
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
