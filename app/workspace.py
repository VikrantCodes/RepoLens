"""Managed workspace for cloned GitHub repositories.

Repositories are stored on disk under a configurable root (``REPOLENS_DATA_DIR``,
default ``<project>/data``) instead of the OS temp directory, so clones
survive a restart and can be mounted into Docker as a volume.

The workspace owns the lifecycle of every clone:

* shallow clones (``--depth 1``) to keep disk usage small
* deterministic per-repository directories, so re-cloning the same URL
  replaces the previous copy instead of accumulating duplicates
* explicit cleanup when the user clears a repository
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import git

USER_DATA_DIR = Path.home() / ".repolens"


def default_data_root() -> Path:
    """Where the managed workspace lives.

    In a source checkout that is ``<project>/data``. When RepoLens is
    installed as a package there is no project directory, so the workspace
    goes under the user's home - site-packages is not a sensible place to
    keep cloned repositories, and is often read-only.
    """
    project = Path(__file__).resolve().parents[1]
    if (project / "pyproject.toml").exists():
        return project / "data"
    return USER_DATA_DIR / "data"


def data_root() -> Path:
    """Return the managed data root, honouring ``REPOLENS_DATA_DIR``."""
    configured = os.environ.get("REPOLENS_DATA_DIR", "").strip()
    root = Path(configured).expanduser() if configured else default_data_root()
    root.mkdir(parents=True, exist_ok=True)
    return root


def repos_root() -> Path:
    """Return the directory that holds cloned repositories."""
    root = data_root() / "repos"
    root.mkdir(parents=True, exist_ok=True)
    return root


def vector_store_root() -> Path:
    """Return the directory that holds persisted vector indexes."""
    root = data_root() / "vectorstore"
    root.mkdir(parents=True, exist_ok=True)
    return root


def normalize_repo_url(url: str) -> str:
    """Normalize a GitHub URL so the same repository maps to one directory."""
    trimmed = url.strip().rstrip("/")
    if trimmed.endswith(".git"):
        trimmed = trimmed[: -len(".git")]
    return trimmed


def repo_slug(url: str) -> str:
    """Return a filesystem-safe directory name for a repository URL."""
    normalized = normalize_repo_url(url)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    tail = normalized.rsplit("/", 1)[-1] or "repo"
    safe_tail = re.sub(r"[^A-Za-z0-9._-]+", "-", tail).strip("-.") or "repo"
    return f"{safe_tail}-{digest}"


@dataclass(frozen=True)
class CloneResult:
    """Outcome of a clone operation."""

    path: Path
    slug: str
    replaced: bool


def _write_metadata(path: Path, url: str, branch: str | None) -> None:
    """Record where a clone came from, so it can be restored later."""
    metadata = {"url": url, "branch": branch or "", "cloned_at": datetime.now(UTC).isoformat()}
    (path / ".repolens.json").write_text(json.dumps(metadata, indent=2))


def read_metadata(path: Path | str) -> dict:
    """Read the recorded metadata of a clone, if any."""
    metadata_file = Path(path) / ".repolens.json"
    if not metadata_file.exists():
        return {}
    try:
        return json.loads(metadata_file.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def clone_repository(url: str, depth: int = 1, branch: str | None = None) -> CloneResult:
    """Clone a repository into the managed workspace.

    An existing clone for the same URL is removed first so repeated clones of
    the same repository do not accumulate duplicate working trees.
    """
    target = repos_root() / repo_slug(url)
    replaced = target.exists()
    if replaced:
        shutil.rmtree(target, ignore_errors=True)

    clone_kwargs = {
        "depth": depth,
        "no_single_branch": True,
        "single_branch": bool(branch),
    }
    git.Repo.clone_from(url, str(target), **clone_kwargs)

    if branch:
        repo = git.Repo(str(target))
        repo.git.checkout(branch)

    _write_metadata(target, url, branch)
    return CloneResult(path=target, slug=target.name, replaced=replaced)


def remove_repository(url: str) -> bool:
    """Delete the managed clone for a URL. Returns True when a clone was removed."""
    target = repos_root() / repo_slug(url)
    if not target.exists():
        return False
    shutil.rmtree(target, ignore_errors=True)
    return True


def list_repositories() -> list[dict]:
    """List every managed clone with its size on disk."""
    entries = []
    for child in sorted(repos_root().iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        size = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
        entries.append({"name": child.name, "path": str(child), "size_bytes": size})
    return entries


def storage_report() -> dict:
    """Summarize how much disk the managed workspace is using."""
    repos = list_repositories()
    return {
        "data_root": str(data_root()),
        "repos_root": str(repos_root()),
        "vector_store_root": str(vector_store_root()),
        "repository_count": len(repos),
        "repositories": repos,
        "total_repo_bytes": sum(entry["size_bytes"] for entry in repos),
    }
