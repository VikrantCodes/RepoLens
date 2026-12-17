"""Query and answer history.

A Streamlit rerun replaces the whole page, so an answer rendered inside an
``if`` block disappears as soon as the user touches another widget. This
module keeps every question and answer in a list that survives reruns, and on
disk, so the transcript is always there and can be recalled from the sidebar.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

try:
    from workspace import data_root
except ImportError:  # pragma: no cover - direct execution from the app folder
    from app.workspace import data_root


@dataclass
class Passage:
    """A retrieved chunk that backed an answer."""

    source: str
    file: str
    distance: float
    text: str


@dataclass
class Exchange:
    """One question and the answer it produced."""

    id: str
    question: str
    answer: str
    model: str
    provider: str
    created_at: str
    duration_seconds: float = 0.0
    passages: list[Passage] = field(default_factory=list)
    reasoning: str = ""
    error: str = ""

    @property
    def timestamp(self) -> str:
        """A short, human readable time."""
        try:
            moment = datetime.fromisoformat(self.created_at)
        except ValueError:
            return self.created_at
        return moment.astimezone().strftime("%H:%M")


def history_path() -> Path:
    """Where the transcript is written."""
    path = data_root() / "history.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load() -> list[Exchange]:
    """Read the stored transcript, newest last."""
    path = history_path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    exchanges: list[Exchange] = []
    for item in raw if isinstance(raw, list) else []:
        try:
            exchanges.append(
                Exchange(
                    id=item["id"],
                    question=item["question"],
                    answer=item.get("answer", ""),
                    model=item.get("model", ""),
                    provider=item.get("provider", ""),
                    created_at=item.get("created_at", ""),
                    duration_seconds=item.get("duration_seconds", 0.0),
                    reasoning=item.get("reasoning", ""),
                    error=item.get("error", ""),
                    passages=[
                        Passage(
                            source=p.get("source", ""),
                            file=p.get("file", ""),
                            distance=p.get("distance", 0.0),
                            text=p.get("text", ""),
                        )
                        for p in item.get("passages", [])
                    ],
                )
            )
        except (KeyError, TypeError):
            continue
    return exchanges


def save(exchanges: list[Exchange]) -> None:
    """Write the transcript to disk, keeping the newest 200 entries."""
    path = history_path()
    payload = [asdict(item) for item in exchanges[-200:]]
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        tmp.replace(path)
    except OSError:
        pass


def add(
    question: str,
    answer: str,
    model: str = "",
    provider: str = "",
    passages: list[Passage] | None = None,
    reasoning: str = "",
    error: str = "",
    duration_seconds: float = 0.0,
) -> Exchange:
    """Append an exchange to the transcript and persist it."""
    exchanges = load()
    exchange = Exchange(
        id=uuid.uuid4().hex[:12],
        question=question,
        answer=answer,
        model=model,
        provider=provider,
        created_at=datetime.now(UTC).isoformat(),
        duration_seconds=duration_seconds,
        passages=passages or [],
        reasoning=reasoning,
        error=error,
    )
    exchanges.append(exchange)
    save(exchanges)
    return exchange


def remove(exchange_id: str) -> None:
    """Delete one exchange from the transcript."""
    exchanges = [item for item in load() if item.id != exchange_id]
    save(exchanges)


def clear() -> None:
    """Empty the transcript."""
    save([])
