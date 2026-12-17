"""The shared sentence embedding model.

The model is a process-wide singleton behind a lock, and the state lives in
this module rather than in ``streamlit_app.py`` for a reason: Streamlit
re-executes the script file on every rerun, so module-level globals *in the
script* are re-created each time. A lock or a cache declared there would be a
different object on every rerun and would not protect anything.

What this prevents:

* every browser session loading its own copy of the model, wasting memory;
* two threads loading the checkpoint at once. A click while the model is still
  loading queues a rerun, which starts a second load in parallel. Two
  concurrent loads corrupt torch's device state and fail with *"Cannot copy
  out of meta tensor"*.

The checkpoint is loaded eagerly (``low_cpu_mem_usage=False``). The default
low-memory path initialises the weights on the meta device and materialises
them afterwards, which is the code path that raises that error.
"""

from __future__ import annotations

import threading

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_MODEL_LOCK = threading.Lock()
_MODEL_SINGLETON: dict[str, object] = {}


def load_embedding_model(model_name: str = _MODEL_NAME):
    """Return the shared SentenceTransformer, loading it once if needed."""
    with _MODEL_LOCK:
        if model_name not in _MODEL_SINGLETON:
            from sentence_transformers import SentenceTransformer

            _MODEL_SINGLETON[model_name] = SentenceTransformer(
                model_name,
                model_kwargs={"low_cpu_mem_usage": False},
            )
        return _MODEL_SINGLETON[model_name]


def model_loaded() -> bool:
    """True when the model is already in memory."""
    return _MODEL_NAME in _MODEL_SINGLETON
