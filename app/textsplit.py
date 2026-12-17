"""Recursive character text splitter.

Splits source files into overlapping chunks that fit an embedding model's
context window. The separators are tried in order, so the split respects
natural boundaries (paragraphs, then lines, then words) before falling back
to a hard character cut.
"""

from __future__ import annotations

DEFAULT_SEPARATORS = ("\n\n", "\n", " ", "")


class RecursiveCharacterTextSplitter:
    """Split text into overlapping chunks of at most ``chunk_size`` characters."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: list[str] | None = None,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(separators) if separators else list(DEFAULT_SEPARATORS)

    def split_text(self, text: str) -> list[str]:
        """Return the chunks for ``text``."""
        if not text:
            return []
        chunks: list[str] = []
        for separator in self.separators:
            if separator == "":
                break
            if separator not in text:
                continue
            for piece in text.split(separator):
                if len(piece) <= self.chunk_size:
                    chunks.append(piece)
                else:
                    chunks.extend(self._hard_split(piece))
            if chunks:
                return self._merge(chunks, separator)
        return self._hard_split(text)

    def _hard_split(self, text: str) -> list[str]:
        """Cut text that has no usable separator into fixed-size windows."""
        step = self.chunk_size - self.chunk_overlap
        return [text[i : i + self.chunk_size] for i in range(0, len(text), step) if text[i : i + self.chunk_size]]

    def _merge(self, pieces: list[str], separator: str) -> list[str]:
        """Merge small pieces into chunks, keeping the configured overlap."""
        merged: list[str] = []
        current: list[str] = []
        size = 0
        for piece in pieces:
            addition = len(piece) + (len(separator) if current else 0)
            if current and size + addition > self.chunk_size:
                merged.append(separator.join(current))
                # Carry the tail of the previous chunk forward as overlap.
                overlap: list[str] = []
                overlap_size = 0
                for previous in reversed(current):
                    if overlap_size + len(previous) > self.chunk_overlap:
                        break
                    overlap.insert(0, previous)
                    overlap_size += len(previous) + len(separator)
                current = overlap
                size = overlap_size
            current.append(piece)
            size += addition
        if current:
            merged.append(separator.join(current))
        return merged
