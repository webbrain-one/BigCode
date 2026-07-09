from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResolvedPath:
    requested: Path
    resolved: Path
    exists: bool
    parent_resolved: Path
    inside_workspace: bool
    workspace_root: Path | None
    is_symlink_escape: bool


def resolve_path(requested: str | Path, cwd: Path, workspace_roots: list[Path], *, must_exist: bool = False) -> ResolvedPath:
    req = Path(requested)
    candidate = req if req.is_absolute() else cwd / req
    if candidate.exists():
        resolved = candidate.resolve(strict=True)
        parent_resolved = resolved.parent
        exists = True
    else:
        if must_exist:
            raise FileNotFoundError(str(candidate))
        parent_resolved = candidate.parent.resolve(strict=True)
        resolved = parent_resolved / candidate.name
        exists = False
    root = workspace_root_for(resolved, workspace_roots)
    lexical_root = workspace_root_for(candidate.resolve(strict=False), workspace_roots)
    return ResolvedPath(
        requested=req,
        resolved=resolved,
        exists=exists,
        parent_resolved=parent_resolved,
        inside_workspace=root is not None,
        workspace_root=root,
        is_symlink_escape=lexical_root is not None and root is None,
    )


def workspace_root_for(path: Path, roots: list[Path]) -> Path | None:
    for root in roots:
        try:
            path.relative_to(root)
            return root
        except ValueError:
            continue
    return None
