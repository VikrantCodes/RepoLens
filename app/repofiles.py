"""Read-only browsing of the cloned repository.

Everything the indexer reads is also readable here, so the user can see the
exact code a retrieved passage came from without leaving the app.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from pathlib import Path

MAX_VIEW_BYTES = 400_000
BINARY_SNIFF_BYTES = 8_192

IMAGE_EXTENSIONS = frozenset({".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"})
SVG_EXTENSIONS = frozenset({".svg"})

TEXT_EXTENSIONS = frozenset(
    {
        ".css",
        ".go",
        ".h",
        ".html",
        ".java",
        ".js",
        ".json",
        ".jsx",
        ".kt",
        ".md",
        ".php",
        ".py",
        ".rb",
        ".rs",
        ".sh",
        ".sql",
        ".swift",
        ".toml",
        ".ts",
        ".tsx",
        ".txt",
        ".xml",
        ".yaml",
        ".yml",
    }
)


@dataclass
class RepoFile:
    """One file in the cloned repository."""

    path: str
    size: int
    is_indexed: bool
    chunk_count: int = 0
    language: str = ""
    lines: int = 0
    preview: str = ""
    matches: list[tuple[int, str]] = field(default_factory=list)
    kind: str = "text"

    @property
    def is_image(self) -> bool:
        """True for raster images, which are previewed rather than read."""
        return self.kind == "image"

    @property
    def is_binary(self) -> bool:
        """True for files that are neither text nor an image."""
        return self.kind == "binary"


LANGUAGE_BY_EXTENSION = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown",
    ".css": "css",
    ".html": "html",
    ".sh": "bash",
    ".sql": "sql",
    ".xml": "xml",
    ".txt": "text",
}


def _is_binary(path: Path) -> bool:
    """Sniff for binary content rather than trusting the extension."""
    try:
        with path.open("rb") as handle:
            chunk = handle.read(BINARY_SNIFF_BYTES)
    except OSError:
        return True
    if b"\x00" in chunk:
        return True
    try:
        chunk.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def _count_lines(path: Path) -> int:
    try:
        with path.open("rb") as handle:
            return sum(1 for _ in handle)
    except OSError:
        return 0


def _matches_in(path: Path, needle: str, limit: int = 8) -> list[tuple[int, str]]:
    """Return (line number, line) pairs that contain the needle."""
    if not needle:
        return []
    try:
        pattern = re.compile(re.escape(needle), re.IGNORECASE)
    except re.error:
        return []
    found: list[tuple[int, str]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for number, line in enumerate(handle, start=1):
                if pattern.search(line):
                    found.append((number, line.rstrip("\n")[:240]))
                    if len(found) >= limit:
                        break
    except OSError:
        return []
    return found


def classify(path: Path) -> str:
    """Return "image", "text" or "binary" for a file."""
    extension = path.suffix.lower()
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in SVG_EXTENSIONS:
        return "text"
    if extension in TEXT_EXTENSIONS and not _is_binary(path):
        return "text"
    return "binary"


def collect_files(root: Path | str, indexed: dict[str, int] | None = None) -> list[RepoFile]:
    """List every readable file in the clone.

    ``indexed`` maps a repository-relative path to the number of chunks that
    were embedded from it, so the browser can show which files are searchable.
    """
    root_path = Path(root)
    indexed = indexed or {}
    files: list[RepoFile] = []
    if not root_path.exists():
        return files

    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root_path).as_posix()
        if relative.startswith(".git/"):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        extension = path.suffix.lower()
        kind = classify(path)
        readable = kind == "text"
        files.append(
            RepoFile(
                path=relative,
                size=size,
                is_indexed=relative in indexed,
                chunk_count=indexed.get(relative, 0),
                language=LANGUAGE_BY_EXTENSION.get(extension, "") if readable else "",
                lines=_count_lines(path) if readable else 0,
                kind=kind,
            )
        )
    return files


def read_bytes(root: Path | str, relative: str, max_bytes: int = MAX_VIEW_BYTES) -> bytes:
    """Read a file as bytes, for previewing an image."""
    try:
        raw = (Path(root) / relative).read_bytes()
    except OSError:
        return b""
    return raw[:max_bytes]


def read_file(root: Path | str, relative: str, max_bytes: int = MAX_VIEW_BYTES) -> tuple[str, bool]:
    """Read a file for display. Returns the text and whether it was truncated."""
    path = Path(root) / relative
    try:
        raw = path.read_bytes()
    except OSError:
        return "", False
    truncated = len(raw) > max_bytes
    raw = raw[:max_bytes]
    text = raw.decode("utf-8", errors="replace")
    if truncated:
        text += "\n\n... [truncated]"
    return text, truncated


def search(root: Path | str, needle: str, limit: int = 40) -> list[RepoFile]:
    """Grep the clone for a string and return the matching files."""
    root_path = Path(root)
    results: list[RepoFile] = []
    if not needle.strip() or not root_path.exists():
        return results

    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root_path).as_posix()
        if relative.startswith(".git/"):
            continue
        extension = path.suffix.lower()
        if extension not in TEXT_EXTENSIONS or _is_binary(path):
            continue
        matches = _matches_in(path, needle)
        if matches:
            results.append(
                RepoFile(
                    path=relative,
                    size=path.stat().st_size,
                    is_indexed=False,
                    language=LANGUAGE_BY_EXTENSION.get(extension, ""),
                    lines=_count_lines(path),
                    matches=matches,
                )
            )
        if len(results) >= limit:
            break
    return results


def filter_by_glob(files: list[RepoFile], pattern: str) -> list[RepoFile]:
    """Filter files with a glob pattern such as ``*.py`` or ``src/**``."""
    if not pattern.strip():
        return files
    cleaned = pattern.strip()
    return [
        item for item in files if fnmatch.fnmatch(item.path, cleaned) or fnmatch.fnmatch(Path(item.path).name, cleaned)
    ]


def build_tree(files: list[RepoFile]) -> dict:
    """Build a nested directory tree from a flat file list."""
    tree: dict = {}
    for item in files:
        parts = item.path.split("/")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                break
        else:
            node.setdefault("__files__", []).append(item)
    return tree


def flatten_tree(tree: dict, depth: int = 0) -> list[tuple[int, str, RepoFile | None]]:
    """Flatten a tree into (depth, label, file) rows, directories first."""
    rows: list[tuple[int, str, RepoFile | None]] = []
    directories = sorted(key for key in tree if key != "__files__")
    entries = sorted(tree.get("__files__", []), key=lambda item: item.path)

    for name in directories:
        rows.append((depth, f"📁 {name}", None))
        rows.extend(flatten_tree(tree[name], depth + 1))

    for item in entries:
        icon = {"image": "🖼️", "binary": "⬛"}.get(item.kind, "📄")
        rows.append((depth, f"{icon} {item.path.rsplit('/', 1)[-1]}", item))
    return rows


def render_tree(tree: dict, prefix: str = "") -> str:
    """Render a directory tree as HTML."""
    lines: list[str] = []
    directories = sorted(key for key in tree if key != "__files__")
    entries = sorted(tree.get("__files__", []), key=lambda item: item.path)

    for name in directories:
        lines.append(f'<div class="rl-tree__dir">{prefix}📁 {name}/</div>')
        lines.append(render_tree(tree[name], prefix + "  "))

    for item in entries:
        badge = f'<span class="rl-tree__badge">{item.chunk_count}</span>' if item.chunk_count else ""
        lines.append(f'<div class="rl-tree__file">{prefix}📄 {item.path}{badge}</div>')

    return "".join(lines)
