"""Vector store for RepoLens.

The primary backend is a persistent Chroma collection (cosine space). Chroma is
only usable with a compatible pydantic/LiteLLM combination - see
``app/requirements.txt`` - and an older Chroma release installed on a newer
Python can fail at import time or when a collection is created.

So the store is opened through :func:`open_vector_store`, which tries Chroma
first and falls back to a small on-disk numpy cosine index when Chroma cannot
be used. Both backends expose the same interface, so the app never breaks:
the UI reports which backend is active.
"""

from __future__ import annotations

import contextlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

COLLECTION_NAME = "repo_explainer"


class VectorStoreUnavailableError(RuntimeError):
    """Raised when no vector store backend could be opened."""


class ChromaVectorStore:
    """Persistent Chroma collection, cosine space."""

    backend = "chromadb"

    def __init__(self, path: Path | str, collection_name: str = COLLECTION_NAME):
        import chromadb
        from chromadb.config import Settings
        from chromadb.utils import embedding_functions

        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

        settings = Settings(anonymized_telemetry=False, allow_reset=True)
        self.client = chromadb.PersistentClient(path=str(self.path), settings=settings)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=_external_embedding_function(embedding_functions),
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        existing = self.collection.get(include=[])
        if existing["ids"]:
            self.collection.delete(ids=existing["ids"])

    def add(
        self,
        embeddings: list[list[float]],
        documents: list[str],
        ids: list[str],
        metadatas: list[dict],
    ) -> None:
        if not documents:
            return
        self.collection.add(
            embeddings=embeddings,
            documents=documents,
            ids=ids,
            metadatas=metadatas,
        )

    def query(self, query_embeddings: list[list[float]], n_results: int = 5) -> dict:
        if self.count == 0:
            return _empty_result()
        return self.collection.query(
            query_embeddings=query_embeddings,
            n_results=min(n_results, self.count),
            include=["documents", "metadatas", "distances"],
        )

    def delete_repository(self) -> None:
        with contextlib.suppress(Exception):
            self.client.delete_collection(COLLECTION_NAME)
        shutil.rmtree(self.path, ignore_errors=True)


class NumpyVectorStore:
    """Fallback cosine index persisted next to the Chroma directory.

    Used only when Chroma cannot run. It stores the vectors, documents and
    metadata in one ``.npz`` file and answers queries with a matrix
    multiplication - the same top-k cosine search Chroma performs, small scale.
    """

    backend = "numpy-fallback"

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.index_file = self.path / "numpy_index.npz"
        self.meta_file = self.path / "numpy_index.json"
        self._vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._documents: list[str] = []
        self._metadatas: list[dict] = []
        self._ids: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self.index_file.exists() or not self.meta_file.exists():
            return
        try:
            data = np.load(self.index_file, allow_pickle=False)
            self._vectors = data["vectors"]
            meta = json.loads(self.meta_file.read_text())
            self._documents = meta["documents"]
            self._metadatas = meta["metadatas"]
            self._ids = meta["ids"]
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            self._vectors = np.zeros((0, 0), dtype=np.float32)
            self._documents = []
            self._metadatas = []
            self._ids = []

    def _save(self) -> None:
        np.savez(self.index_file, vectors=self._vectors)
        self.meta_file.write_text(
            json.dumps(
                {"documents": self._documents, "metadatas": self._metadatas, "ids": self._ids},
                ensure_ascii=False,
            )
        )

    @property
    def count(self) -> int:
        return len(self._ids)

    def reset(self) -> None:
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._documents = []
        self._metadatas = []
        self._ids = []
        self.index_file.unlink(missing_ok=True)
        self.meta_file.unlink(missing_ok=True)

    def add(
        self,
        embeddings: list[list[float]],
        documents: list[str],
        ids: list[str],
        metadatas: list[dict],
    ) -> None:
        if not documents:
            return
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if self._vectors.size == 0:
            self._vectors = vectors
        else:
            self._vectors = np.vstack([self._vectors, vectors])
        self._documents.extend(documents)
        self._metadatas.extend(metadatas)
        self._ids.extend(ids)
        self._save()

    def query(self, query_embeddings: list[list[float]], n_results: int = 5) -> dict:
        if self.count == 0:
            return _empty_result()
        query = np.asarray(query_embeddings, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        # Both sides are L2-normalised, so the dot product is the cosine.
        scores = query @ self._vectors.T
        take = min(n_results, self.count)
        best = np.argsort(scores[0])[::-1][:take]
        return {
            "documents": [[self._documents[i] for i in best]],
            "metadatas": [[self._metadatas[i] for i in best]],
            "ids": [[self._ids[i] for i in best]],
            "distances": [[float(1.0 - scores[0][i]) for i in best]],
        }

    def delete_repository(self) -> None:
        self.reset()
        shutil.rmtree(self.path, ignore_errors=True)


def _external_embedding_function(embedding_functions: Any) -> Any:
    """Marks the collection as externally embedded.

    RepoLens encodes every chunk and every query with the same
    SentenceTransformer, so Chroma must never substitute its own embedder -
    a mismatch on one side silently ruins the similarity search.
    """

    class ExternalEmbeddingFunction(embedding_functions.EmbeddingFunction):
        def __call__(self, input: Any) -> Any:  # noqa: A002 - matches Chroma's protocol signature
            raise RuntimeError("RepoLens supplies its own embeddings")

        @staticmethod
        def name() -> str:
            return "repolens-external"

        def get_config(self) -> dict:
            return {}

        @classmethod
        def build_from_config(cls, config: dict) -> ExternalEmbeddingFunction:
            return cls()

    return ExternalEmbeddingFunction()


def _empty_result() -> dict:
    return {"documents": [[]], "metadatas": [[]], "ids": [[]], "distances": [[]]}


def open_vector_store(path: Path | str) -> ChromaVectorStore | NumpyVectorStore:
    """Open the best available vector store backend.

    Returns a Chroma store when Chroma works, otherwise the numpy fallback.
    Raises :class:`VectorStoreUnavailableError` when neither can be opened.
    """
    try:
        return ChromaVectorStore(path)
    except Exception as chroma_error:  # noqa: BLE001 - any Chroma failure falls back
        try:
            return NumpyVectorStore(path)
        except Exception as fallback_error:  # noqa: BLE001
            raise VectorStoreUnavailableError(
                f"Chroma failed: {chroma_error}. Fallback failed: {fallback_error}"
            ) from fallback_error
