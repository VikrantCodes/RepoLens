"""Streamlit UI for RepoLens - the GitHub Repo Explainer.

RAG over a cloned GitHub repository with LiteLLM routing (cloud providers plus
local Ollama / LM Studio servers) and a persistent Chroma vector store.

Three tabs: ask questions, browse the cloned files, inspect the index. Every
question and answer is written to a transcript so nothing is lost when the
page rerenders.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

try:
    from interpreter import ensure_project_interpreter, runtime_summary
except ImportError:  # pragma: no cover - direct execution from the app folder
    from app.interpreter import ensure_project_interpreter, runtime_summary

# Re-exec with the project virtualenv before anything else is imported, so the
# Chroma vector store can start even when the app was launched with a system
# Python that has an incompatible chromadb/pydantic combination.
ensure_project_interpreter()

import requests  # noqa: E402
import streamlit as st  # noqa: E402
from litellm import completion  # noqa: E402

try:
    from embeddings import load_embedding_model
    from history import Passage, history_path
    from history import add as history_add
    from history import clear as history_clear
    from history import load as history_load
    from repofiles import (
        build_tree,
        collect_files,
        filter_by_glob,
        flatten_tree,
        read_bytes,
        read_file,
        search,
    )
    from routing import provider_label, resolve_provider
    from textsplit import RecursiveCharacterTextSplitter
    from theme import apply_theme, brand_header, empty_state, transcript_entry
    from vectorstore import VectorStoreUnavailableError, open_vector_store
    from workspace import (
        clone_repository,
        list_repositories,
        read_metadata,
        remove_repository,
        storage_report,
        vector_store_root,
    )
except ImportError:  # pragma: no cover - direct execution from the app folder
    from app.embeddings import load_embedding_model
    from app.history import Passage, history_path
    from app.history import add as history_add
    from app.history import clear as history_clear
    from app.history import load as history_load
    from app.repofiles import (
        build_tree,
        collect_files,
        filter_by_glob,
        flatten_tree,
        read_bytes,
        read_file,
        search,
    )
    from app.routing import provider_label, resolve_provider
    from app.textsplit import RecursiveCharacterTextSplitter
    from app.theme import apply_theme, brand_header, empty_state, transcript_entry
    from app.vectorstore import VectorStoreUnavailableError, open_vector_store
    from app.workspace import (
        clone_repository,
        list_repositories,
        read_metadata,
        remove_repository,
        storage_report,
        vector_store_root,
    )


INDEXABLE_EXTENSIONS = frozenset(
    {
        ".css",
        ".html",
        ".js",
        ".json",
        ".jsx",
        ".md",
        ".py",
        ".ts",
        ".tsx",
        ".yaml",
        ".yml",
    }
)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5

APP_NAME = "RepoLens"
APP_TAGLINE = "GitHub Repo Explainer"

st.set_page_config(
    page_title=f"{APP_NAME} · {APP_TAGLINE}",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Branded header ---
apply_theme()
brand_header("")

# Session state initialization
if "repo_path" not in st.session_state:
    st.session_state.repo_path = None
if "repo_url" not in st.session_state:
    st.session_state.repo_url = ""
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "documents" not in st.session_state:
    st.session_state.documents = []
if "embeddings_model" not in st.session_state:
    st.session_state.embeddings_model = None
if "repo_loaded" not in st.session_state:
    st.session_state.repo_loaded = False
if "text_splitter" not in st.session_state:
    st.session_state.text_splitter = None
if "available_models" not in st.session_state:
    st.session_state.available_models = {}

# --- GitHub Repo Cloning ---
st.sidebar.header("📥 Repository")
repo_url = st.sidebar.text_input(
    "GitHub repository URL",
    value=st.session_state.repo_url,
    placeholder="https://github.com/username/repo.git",
)
branch = st.sidebar.text_input("Branch (optional)", value="", placeholder="default branch")

col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("Clone Repository", type="primary") and repo_url:
        with st.spinner("Cloning repository into managed workspace..."):
            try:
                result = clone_repository(
                    repo_url,
                    branch=branch.strip() or None,
                )
                st.session_state.repo_path = str(result.path)
                st.session_state.repo_url = repo_url
                st.session_state.repo_loaded = False
                st.session_state.documents = []
                st.session_state.vector_store = None
                message = "Replaced existing clone" if result.replaced else "Cloned"
                st.success(f"✅ {message}: {result.path}")
            except Exception as e:
                st.error(f"Failed to clone repository: {e}")
with col2:
    if st.button("Remove from disk"):
        removed = remove_repository(st.session_state.repo_url or repo_url)
        st.session_state.repo_path = None
        st.session_state.repo_url = ""
        st.session_state.repo_loaded = False
        st.session_state.documents = []
        # Drop the Chroma collection too, so the index never points at a
        # repository that no longer exists on disk.
        st.session_state.vector_store = None
        if removed:
            st.success("✅ Clone and index deleted from disk")
        else:
            st.info("No managed clone to delete")
        st.rerun()

# Restore a clone that is already on disk. A browser session starts with no
# repository loaded, but the managed workspace survives restarts and container
# rebuilds - so the clones are offered instead of asking for the URL again.
if not st.session_state.repo_path:
    saved = list_repositories()
    if saved:
        st.sidebar.subheader("📚 Clones on disk")
        labels = {
            entry["name"]: (
                f"{read_metadata(entry['path']).get('url', entry['name'])}  ({entry['size_bytes'] / 1024:.0f} KB)"
            )
            for entry in saved
        }
        chosen = st.sidebar.selectbox(
            "Saved clone",
            options=list(labels),
            format_func=lambda name: labels[name],
        )
        if st.sidebar.button("Load saved clone"):
            st.session_state.repo_path = next(entry["path"] for entry in saved if entry["name"] == chosen)
            st.session_state.repo_url = read_metadata(st.session_state.repo_path).get("url", "")
            st.session_state.repo_loaded = False
            st.session_state.documents = []
            st.session_state.vector_store = None
            st.rerun()


# --- Text Splitter ---
def get_text_splitter():
    if st.session_state.text_splitter is None:
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
    return st.session_state.text_splitter


def _is_ignored(path: Path) -> bool:
    """Skip files that should not be indexed.

    Dotfiles and dot-directories are skipped: they hold tool state, not code.
    RepoLens writes its own ``.repolens.json`` next to each clone, and
    indexing that would put metadata about the clone into the answers.
    """
    return any(part.startswith(".") for part in path.parts)


# --- Provider Configuration Helpers ---
def fetch_ollama_models(base_url="http://localhost:11434"):
    """Fetch available models from an Ollama server."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        pass
    return []


def fetch_lmstudio_models(base_url="http://localhost:1234/v1"):
    """Fetch available models from an LM Studio server."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/models", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            return [m["id"] for m in data.get("data", [])]
    except Exception:
        pass
    return []


def fetch_models_for(provider_name, preset, base_url):
    """List the models the configured endpoint actually serves.

    ``base_url`` is the endpoint in use, which may differ from the default
    localhost when the app runs in a container against a host model server.
    """
    endpoint = base_url or preset.get("base_url", "")
    if not endpoint:
        return []
    if provider_name == "Ollama (Local)":
        return fetch_ollama_models(endpoint)
    if provider_name == "LM Studio (Local)":
        return fetch_lmstudio_models(endpoint)
    return []


# Provider configurations
PROVIDER_CONFIGS = {
    "Groq (Free)": {
        "type": "cloud",
        "default_model": "groq/llama-3.1-70b-versatile",
        "env_var": "GROQ_API_KEY",
        "description": "Free tier: 6,000 req/min, 6,000 tokens/min",
    },
    "Groq (8b Fast)": {
        "type": "cloud",
        "default_model": "groq/llama-3.1-8b-instant",
        "env_var": "GROQ_API_KEY",
        "description": "Fast & free: 30,000 req/min",
    },
    "NVIDIA NIM": {
        "type": "cloud",
        # LiteLLM's NVIDIA NIM provider is `nvidia_nim`, not `nvidia`.
        "default_model": "nvidia_nim/meta/llama-3.1-70b-instruct",
        "env_var": "NVIDIA_API_KEY",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "description": "NVIDIA NIM hosted models (integrate.api.nvidia.com)",
    },
    "OpenAI": {
        "type": "cloud",
        "default_model": "openai/gpt-4o-mini",
        "env_var": "OPENAI_API_KEY",
        "description": "OpenAI GPT models",
    },
    "Anthropic": {
        "type": "cloud",
        "default_model": "anthropic/claude-3-haiku-20240307",
        "env_var": "ANTHROPIC_API_KEY",
        "description": "Anthropic Claude models",
    },
    "Together AI": {
        "type": "cloud",
        "default_model": "together_ai/meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        "env_var": "TOGETHER_API_KEY",
        "description": "Together AI hosted models",
    },
    "LM Studio (Local)": {
        "type": "local",
        "default_model": "",
        "base_url": "http://localhost:1234/v1",
        "model_prefix": "openai/",
        "description": "Local LM Studio server (OpenAI-compatible API at localhost:1234/v1)",
    },
    "Ollama (Local)": {
        "type": "local",
        "default_model": "",
        "base_url": "http://localhost:11434",
        "model_prefix": "ollama/",
        "description": "Local Ollama server (API at localhost:11434)",
    },
    "Custom": {
        "type": "custom",
        "default_model": "",
        "description": "Enter custom LiteLLM model string",
    },
}


def qualify_model(provider_name, raw_model):
    """Return the LiteLLM model string for a provider's raw model id.

    Local providers report bare model identifiers (e.g. ``qwen2.5:0.5b``).
    LiteLLM requires a provider prefix so it can route the request, and
    cloud providers already carry their own prefix.
    """
    if not raw_model:
        return ""
    preset = PROVIDER_CONFIGS.get(provider_name, {})
    prefix = preset.get("model_prefix", "")
    if not prefix:
        return raw_model
    if raw_model.startswith(prefix):
        return raw_model
    # Some local servers report names that already include a provider-like
    # namespace (e.g. "qwen/qwen3-4b"). Only add the prefix when it is absent.
    return prefix + raw_model


# Initialize session state for LLM config.
#
# The provider, model and endpoint can be pinned from the environment, which is
# how a deployed instance is configured - a client sets REPOLENS_PROVIDER and
# REPOLENS_MODEL once and the UI opens on that provider instead of asking for
# a click. The sidebar can still override either.
ENV_PROVIDER = os.environ.get("REPOLENS_PROVIDER", "").strip()
ENV_MODEL = os.environ.get("REPOLENS_MODEL", "").strip()
ENV_BASE_URL = os.environ.get("REPOLENS_BASE_URL", "").strip()

if "llm_config" not in st.session_state:
    initial_provider = ENV_PROVIDER if ENV_PROVIDER in PROVIDER_CONFIGS else "LM Studio (Local)"
    initial_config = PROVIDER_CONFIGS[initial_provider]
    if ENV_MODEL:
        initial_model = ENV_MODEL
    elif initial_provider == "Custom":
        initial_model = ""
    else:
        initial_model = initial_config.get("default_model", "")
    st.session_state.llm_config = {
        "provider": initial_provider,
        "model": initial_model,
        "api_key": "",
        "temperature": float(os.environ.get("REPOLENS_TEMPERATURE", "0.7")),
        "max_tokens": int(os.environ.get("REPOLENS_MAX_TOKENS", "4096")),
        "base_url": ENV_BASE_URL or initial_config.get("base_url"),
    }

if "available_models" not in st.session_state:
    st.session_state.available_models = {}

# --- Sidebar: LLM Provider Configuration ---
st.sidebar.header("🧠 Model provider")

# Provider selector
provider = st.sidebar.selectbox(
    "Provider",
    options=list(PROVIDER_CONFIGS.keys()),
    index=list(PROVIDER_CONFIGS.keys()).index(st.session_state.llm_config.get("provider", "LM Studio (Local)")),
    help="Select LLM provider. Free options: Groq, NVIDIA NIM, Local (Ollama/LM Studio)",
)

config = PROVIDER_CONFIGS[provider]

# Handle provider change
if provider != st.session_state.llm_config.get("provider"):
    st.session_state.llm_config["provider"] = provider
    st.session_state.llm_config["model"] = config.get("default_model", "")
    st.session_state.llm_config["base_url"] = config.get("base_url")
    st.session_state.llm_config["api_key"] = ""
    st.session_state.llm_config.pop("raw_model", None)
    st.session_state.available_models = {}
    st.rerun()

# Update config in session
st.session_state.llm_config["provider"] = provider

# The endpoint in use. REPOLENS_BASE_URL wins, so a deployment can point at a
# host model server, a LAN box or a remote gateway.
effective_base_url = ENV_BASE_URL or config.get("base_url", "")
if effective_base_url:
    st.session_state.llm_config["base_url"] = effective_base_url
else:
    st.session_state.llm_config.pop("base_url", None)

# Fetch models for local providers
if config["type"] == "local":
    if st.sidebar.button("🔄 Refresh Models"):
        st.session_state.available_models.pop(provider, None)
        st.rerun()
    if provider not in st.session_state.available_models:
        with st.spinner(f"Fetching models from {provider}..."):
            try:
                models = fetch_models_for(provider, config, effective_base_url)
                st.session_state.available_models[provider] = models
            except Exception as e:
                st.sidebar.warning(f"Could not fetch models from {provider}: {e}")
                st.session_state.available_models[provider] = []

# Model selection
st.sidebar.subheader("Choose a model")

available = st.session_state.available_models.get(provider, [])
if available and config["type"] == "local":
    # Dropdown with live-fetched models from the local server
    raw_model = st.session_state.llm_config.get("raw_model", "")
    if not raw_model and ENV_MODEL:
        # A deployment can pin a model that the local server may not advertise
        # (a remote endpoint, or a server that lists models differently).
        raw_model = ENV_MODEL.split("/", 1)[-1] if "/" in ENV_MODEL else ENV_MODEL
    if raw_model not in available:
        raw_model = available[0]
    index = available.index(raw_model)
    selected_model = st.sidebar.selectbox(
        "Available Models",
        options=available,
        index=index,
        help=f"Models available from {provider}",
    )
    st.session_state.llm_config["raw_model"] = selected_model
    st.session_state.llm_config["model"] = qualify_model(provider, selected_model)
    st.sidebar.caption(f"✅ {len(available)} models loaded from {provider}")
    st.sidebar.caption(f"LiteLLM model: `{st.session_state.llm_config['model']}`")
else:
    # Text input for cloud/custom providers
    default_model = st.session_state.llm_config.get("model", config.get("default_model", ""))
    model = st.sidebar.text_input(
        "Model",
        value=default_model,
        help="LiteLLM model string (e.g., groq/llama-3.1-70b-versatile, ollama/qwen2.5:0.5b)",
    )
    st.session_state.llm_config["model"] = model
    if provider in ("Ollama (Local)", "LM Studio (Local)"):
        st.sidebar.caption("⚠️ No models found - start the server and press Refresh")

# Show where LiteLLM will actually send the request, and flag a model string
# it cannot route before a query is sent.
ROUTE = resolve_provider(
    st.session_state.llm_config.get("model", ""),
    api_base=st.session_state.llm_config.get("base_url") or "",
)
if ROUTE.ok:
    st.sidebar.caption(
        f"Routes via LiteLLM → **{provider_label(ROUTE.provider)}**"
        + (f"  ·  `{ROUTE.api_base}`" if ROUTE.api_base else "")
    )
else:
    st.sidebar.error(f"LiteLLM cannot route this model: {ROUTE.error}")

# API Key input for cloud providers
env_var = config.get("env_var", "")
if env_var:
    default_key = os.environ.get(env_var, "")
    api_key = st.sidebar.text_input(
        f"API Key ({env_var})",
        value=st.session_state.llm_config.get("api_key", default_key),
        type="password",
        help=f"Enter {env_var} or set as environment variable",
    )
    st.session_state.llm_config["api_key"] = api_key
    if api_key:
        os.environ[env_var] = api_key
else:
    st.session_state.llm_config["api_key"] = "not-needed"
    st.sidebar.caption("✅ Local provider - no API key required")

# The endpoint was resolved above; surface it so a deployment is visible.
if ENV_BASE_URL:
    st.sidebar.caption(f"Endpoint: {effective_base_url}")

# Temperature and max tokens
st.session_state.llm_config["temperature"] = st.sidebar.slider(
    "Temperature", 0.0, 1.0, st.session_state.llm_config.get("temperature", 0.7), 0.1
)
st.session_state.llm_config["max_tokens"] = st.sidebar.number_input(
    "Max Tokens",
    256,
    8192,
    st.session_state.llm_config.get("max_tokens", 4096),
    256,
    help="Reasoning models (qwen3.5, deepseek-r1) spend tokens on reasoning - "
    "use 4000+ so the final answer is not truncated.",
)

if config.get("description"):
    st.sidebar.caption(config["description"])


# --- Embeddings Model ---
#
# The model is a process-wide singleton behind a lock, and the state lives in
# app/embeddings.py rather than here: Streamlit re-executes the script file
# on every rerun, so module-level globals in the script are re-created each
# time and would not protect a concurrent load.
if st.session_state.embeddings_model is None:
    with st.spinner("Loading embeddings model..."):
        try:
            st.session_state.embeddings_model = load_embedding_model(EMBEDDING_MODEL_NAME)
            st.sidebar.success("✅ Embeddings model loaded")
            # A repository may have been cloned while the model was still
            # loading, in which case the indexing was skipped. Rerun so it
            # happens now.
            if st.session_state.repo_path and not st.session_state.repo_loaded:
                st.rerun()
        except Exception as e:
            st.sidebar.error(f"Embeddings model load failed: {e}")

# --- Ensure the vector store is open ---
if st.session_state.vector_store is None:
    try:
        st.session_state.vector_store = open_vector_store(vector_store_root())
    except VectorStoreUnavailableError as e:
        st.session_state.vector_store = None
        st.error(
            f"No vector store backend is available. Run the app with the project virtualenv: `./run.sh` (details: {e})",
            icon="❌",
        )

VECTOR_STORE = st.session_state.vector_store

# --- Runtime banner ---
RUNTIME = runtime_summary()
USING_FALLBACK = VECTOR_STORE is not None and VECTOR_STORE.backend != "chromadb"

if USING_FALLBACK:
    st.warning(
        f"Running on the **numpy fallback** vector store: the installed ChromaDB "
        f"{RUNTIME['chroma_version']} cannot start on Python {RUNTIME['python']}. "
        "The app still works, but the index is a plain cosine matrix rather than a "
        "Chroma collection.",
        icon="⚠️",
    )
    st.info(
        "To use the real ChromaDB backend, create the project virtualenv and "
        "start the app with it:\n\n"
        "```bash\n"
        "python3.12 -m venv .venv\n"
        ".venv/bin/pip install -r app/requirements.txt\n"
        "./run.sh\n"
        "```",
        icon="💡",
    )

# --- Load & Index Repository (auto-trigger after clone) ---
if (
    st.session_state.repo_path
    and st.session_state.embeddings_model is not None
    and VECTOR_STORE is not None
    and not st.session_state.repo_loaded
):
    with st.spinner("Loading repository files and indexing vector store..."):
        try:
            repo_path = Path(st.session_state.repo_path)
            text_splitter = get_text_splitter()

            documents = []
            for root, dirs, files in os.walk(repo_path):
                if ".git" in dirs:
                    dirs.remove(".git")
                for fname in files:
                    fpath = Path(root) / fname
                    try:
                        if fpath.suffix in INDEXABLE_EXTENSIONS and not _is_ignored(fpath):
                            content = fpath.read_text(encoding="utf-8", errors="replace")
                            chunks = text_splitter.split_text(content)
                            for i, chunk in enumerate(chunks):
                                documents.append(
                                    {
                                        "text": chunk,
                                        "metadata": {
                                            "source": str(fpath.relative_to(repo_path)),
                                            "segment": i,
                                            "file": fpath.name,
                                        },
                                    }
                                )
                    except Exception:
                        continue

            if documents:
                texts = [doc["text"] for doc in documents]
                embeddings = st.session_state.embeddings_model.encode(texts, normalize_embeddings=True).tolist()

                ids = [f"{doc['metadata']['source']}::{doc['metadata']['segment']}" for doc in documents]
                VECTOR_STORE.reset()
                VECTOR_STORE.add(
                    embeddings=embeddings,
                    documents=[doc["text"] for doc in documents],
                    ids=ids,
                    metadatas=[doc["metadata"] for doc in documents],
                )

                st.session_state.documents = documents
                st.session_state.repo_loaded = True
                st.sidebar.success(f"✅ Indexed {len(documents)} chunks into {VECTOR_STORE.backend}")
            else:
                st.sidebar.warning("No indexable files found")
        except Exception as e:
            st.sidebar.error(f"Failed to index: {e}")


def _use_question(text: str) -> None:
    """Put a question in the box.

    This runs as an ``on_click`` callback, which Streamlit invokes before the
    next rerun creates the text input. Assigning to a widget-backed session
    state key after the widget exists is not allowed.
    """
    st.session_state.query_input = text


# ---------------------------------------------------------------------- #
# Sidebar: recent questions
# ---------------------------------------------------------------------- #
recent = history_load()
if recent:
    st.sidebar.header("🕘 Recent questions")
    for exchange in reversed(recent[-8:]):
        label = exchange.question.replace("\n", " ")
        if len(label) > 52:
            label = f"{label[:52]}…"
        if st.sidebar.button(
            f"{exchange.timestamp} · {label}",
            key=f"recall-{exchange.id}",
            help=exchange.question,
            on_click=_use_question,
            args=(exchange.question,),
        ):
            pass
    if st.sidebar.button("🗑 Clear transcript"):
        history_clear()
        st.rerun()

st.sidebar.markdown(
    '<div class="rl-sidebar-note">Answers are saved to <code>data/history.json</code> and survive restarts.</div>',
    unsafe_allow_html=True,
)


# ====================================================================== #
# Main area
# ====================================================================== #


SUGGESTIONS = [
    "What does this project do?",
    "How is the code structured?",
    "What are the main classes and functions?",
    "How is configuration handled?",
    "What dependencies does it use?",
    "How does it handle errors?",
]

chat_tab, files_tab, index_tab = st.tabs(["💬 Ask", "📂 Files", "🧬 Index"])

# ---------------------------------------------------------------------- #
# Tab 1 - Ask
# ---------------------------------------------------------------------- #
with chat_tab:
    transcript = history_load()

    # A status strip so it is obvious what is being asked about, and how much
    # of it is actually searchable.
    if st.session_state.repo_path:
        status = st.columns(4)
        status[0].metric("Repository", (st.session_state.repo_url or "clone").rsplit("/", 1)[-1])
        status[1].metric("Chunks indexed", len(st.session_state.documents))
        status[2].metric("Model", st.session_state.llm_config.get("model", "-").split("/")[-1])
        status[3].metric("Questions asked", len(transcript))
        st.markdown("")

    if not transcript:
        empty_state(
            "No questions yet",
            "Ask something about the repository below. Every question and answer is "
            "kept, so you can come back to any of them later.",
        )

    for exchange in transcript:
        transcript_entry(
            question=exchange.question,
            answer=exchange.answer,
            question_meta=[
                ("model", exchange.model.split("/")[-1] if exchange.model else "-"),
                ("asked", exchange.timestamp),
            ],
            answer_meta=[
                ("source", f"{len(exchange.passages)} passages"),
                ("took", f"{exchange.duration_seconds:.1f}s"),
            ],
            error=exchange.error,
            key=f"rl-{exchange.id}",
        )
        if not exchange.error:
            with st.expander("🔍 Retrieved context"):
                if exchange.passages:
                    for passage in exchange.passages:
                        st.caption(f"`{passage.source}`  ·  distance {passage.distance:.3f}")
                        st.write(passage.text[:500] + ("..." if len(passage.text) > 500 else ""))
                else:
                    st.caption("No passages were recorded for this answer.")
        if exchange.reasoning:
            with st.expander("🧠 Model reasoning"):
                st.text(exchange.reasoning)

    if transcript:
        st.divider()

    st.markdown("##### Ask a question")
    query = st.text_input(
        "Question",
        placeholder="e.g. What does this project do and how is it structured?",
        label_visibility="collapsed",
        key="query_input",
    )

    if not st.session_state.repo_loaded:
        st.info("Clone a repository in the sidebar to start asking questions.")
    else:
        suggestion_row = st.columns(len(SUGGESTIONS))
        for column, suggestion in zip(suggestion_row, SUGGESTIONS, strict=False):
            if column.button(
                suggestion,
                key=f"suggestion-{suggestion}",
                help="Use this question",
                on_click=_use_question,
                args=(suggestion,),
            ):
                pass

        if st.button("Ask question", type="primary", icon="🔎"):
            question = (query or "").strip()
            if not question:
                st.warning("Type a question first.")
            elif VECTOR_STORE is None:
                st.error("No vector store is available - see the error above.")
            else:
                with st.spinner("Retrieving passages and writing an answer..."):
                    started = time.time()
                    try:
                        query_embedding = st.session_state.embeddings_model.encode(
                            [question], normalize_embeddings=True
                        ).tolist()
                        results = VECTOR_STORE.query(
                            query_embeddings=query_embedding,
                            n_results=TOP_K,
                        )
                        retrieved_docs = results.get("documents", [[]])[0]
                        retrieved_metadatas = results.get("metadatas", [[[]]])[0]
                        retrieved_distances = results.get("distances", [[]])[0] or [0.0] * len(retrieved_docs)

                        context = "\n\n".join(
                            [
                                f"[{meta.get('source', meta.get('file', 'unknown'))}] {doc}"
                                for doc, meta in zip(retrieved_docs, retrieved_metadatas, strict=False)
                            ]
                        )

                        llm_cfg = st.session_state.llm_config
                        completion_kwargs = {
                            "model": llm_cfg.get("model", "groq/llama-3.1-70b-versatile"),
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a helpful assistant that explains GitHub "
                                        "repositories. Answer from the provided context, "
                                        "cite the file names you used, and be concise."
                                    ),
                                },
                                {
                                    "role": "user",
                                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                                },
                            ],
                            "max_tokens": llm_cfg.get("max_tokens", 4096),
                            "temperature": llm_cfg.get("temperature", 0.7),
                        }
                        if llm_cfg.get("base_url"):
                            completion_kwargs["api_base"] = llm_cfg["base_url"]
                            completion_kwargs["api_key"] = llm_cfg.get("api_key", "not-needed")

                        response = completion(**completion_kwargs)
                        message = response.choices[0].message
                        answer = (message.content or "").strip()
                        reasoning = (getattr(message, "reasoning_content", None) or "").strip()

                        if not answer and reasoning:
                            answer = reasoning
                            st.warning(
                                "The model returned only reasoning output. Increase Max Tokens for a complete answer.",
                                icon="⚠️",
                            )
                        if not answer:
                            answer = (
                                "The model returned an empty response. Increase Max Tokens or select a different model."
                            )

                        passages = [
                            Passage(
                                source=meta.get("source", meta.get("file", "unknown")),
                                file=meta.get("file", "unknown"),
                                distance=float(distance),
                                text=doc,
                            )
                            for doc, meta, distance in zip(
                                retrieved_docs,
                                retrieved_metadatas,
                                retrieved_distances,
                                strict=False,
                            )
                        ]

                        history_add(
                            question=question,
                            answer=answer,
                            model=llm_cfg.get("model", ""),
                            provider=llm_cfg.get("provider", ""),
                            passages=passages,
                            reasoning=reasoning if message.content else "",
                            duration_seconds=time.time() - started,
                        )
                        # The transcript was read before the query ran, so it
                        # does not contain this exchange yet. Rerun to pick it
                        # up and show the answer straight away.
                        st.rerun()
                    except Exception as e:
                        history_add(
                            question=question,
                            answer="",
                            model=st.session_state.llm_config.get("model", ""),
                            provider=st.session_state.llm_config.get("provider", ""),
                            error=f"Query failed: {e}",
                            duration_seconds=time.time() - started,
                        )
                        st.rerun()

# ---------------------------------------------------------------------- #
# Tab 2 - Files
# ---------------------------------------------------------------------- #
with files_tab:
    repo_path = Path(st.session_state.repo_path) if st.session_state.repo_path else None
    if not repo_path:
        empty_state(
            "No repository loaded",
            "Clone a repository in the sidebar and its files will appear here, ready to browse and search.",
        )
    else:
        indexed_counts: dict[str, int] = {}
        for document in st.session_state.documents:
            source = document.get("metadata", {}).get("source", "")
            if source:
                indexed_counts[source] = indexed_counts.get(source, 0) + 1

        files = collect_files(repo_path, indexed_counts)
        indexed_total = sum(indexed_counts.values())

        stat_cols = st.columns(4)
        stat_cols[0].metric("Files", len(files))
        stat_cols[1].metric("Indexed files", len(indexed_counts))
        stat_cols[2].metric("Chunks", indexed_total)
        stat_cols[3].metric("Size on disk", f"{storage_report()['total_repo_bytes'] / 1024:.0f} KB")

        browse_col, search_col = st.columns([2, 3], gap="large")

        with browse_col:
            st.markdown("##### Browse")
            pattern = st.text_input(
                "Filter",
                placeholder="*.py or src/",
                label_visibility="collapsed",
                key="file_filter",
            )
            visible = filter_by_glob(files, pattern)
            tree = build_tree(visible)

            with st.container(height=520, border=True):
                for depth, label, item in flatten_tree(tree):
                    if item is None:
                        st.markdown(
                            f'<div class="rl-tree__dir" style="padding-left:{depth * 16}px">{label}/</div>',
                            unsafe_allow_html=True,
                        )
                        continue
                    indent = "\u00a0" * (depth * 4)
                    suffix = f"  ·  {item.chunk_count} chunks" if item.chunk_count else ""
                    if st.button(
                        f"{indent}📄 {label}{suffix}",
                        key=f"open-{item.path}",
                        help=item.path,
                        width="stretch",
                    ):
                        st.session_state.selected_file = item.path

        with search_col:
            st.markdown("##### Search")
            needle = st.text_input(
                "Search the code",
                placeholder="Search for a string in the repository",
                label_visibility="collapsed",
                key="file_search",
            )
            if needle.strip():
                hits = search(repo_path, needle)
                if not hits:
                    st.caption(f"No matches for \u201c{needle}\u201d.")
                for hit in hits:
                    st.markdown(f"**📄 {hit.path}**")
                    for number, line in hit.matches:
                        st.code(f"{number:>5}  {line}", language="text")
            else:
                st.caption(
                    "Type to grep the whole clone. The badge next to a file in the "
                    "tree shows how many chunks were indexed from it."
                )

            selected = st.session_state.get("selected_file")
            if selected and (Path(repo_path) / selected).exists():
                st.markdown("##### Open file")
                item = next((entry for entry in files if entry.path == selected), None)
                meta_bits = []
                if item:
                    if item.kind == "image":
                        meta_bits.append("image")
                    else:
                        meta_bits.append(f"{item.lines} lines")
                    meta_bits.append(f"{item.size} bytes")
                    if item.chunk_count:
                        meta_bits.append(f"{item.chunk_count} chunks indexed")
                st.caption(f"`{selected}`  ·  " + "  ·  ".join(meta_bits))

                if item and item.is_image:
                    data = read_bytes(repo_path, selected)
                    if data:
                        st.image(data, caption=selected, width="stretch")
                    else:
                        st.warning("The image could not be read.")
                elif item and item.is_binary:
                    st.info("This is a binary file, so there is nothing to show as text. It is not indexed either.")
                else:
                    text, truncated = read_file(repo_path, selected)
                    st.code(text, language=(item.language if item else "") or "text")
                    if truncated:
                        st.caption("The file is larger than the preview limit and was truncated.")

# ---------------------------------------------------------------------- #
# Tab 3 - Index and runtime
# ---------------------------------------------------------------------- #
with index_tab:
    report = storage_report()
    runtime = runtime_summary()

    info_cols = st.columns(4)
    info_cols[0].metric("Vector store", VECTOR_STORE.backend if VECTOR_STORE else "unavailable")
    info_cols[1].metric("Chunks indexed", len(st.session_state.documents))
    info_cols[2].metric("Python", runtime["python"])
    info_cols[3].metric("ChromaDB", runtime["chroma_version"])

    st.markdown("##### On disk")
    st.dataframe(
        [
            {
                "repository": entry["name"],
                "size_kb": round(entry["size_bytes"] / 1024, 1),
                "path": entry["path"],
            }
            for entry in report["repositories"]
        ]
        or [{"repository": "none", "size_kb": 0, "path": "-"}],
        width="stretch",
        hide_index=True,
    )

    st.markdown("##### Paths")
    st.code(
        f"data root      {report['data_root']}\n"
        f"clones         {report['repos_root']}\n"
        f"vector store   {report['vector_store_root']}\n"
        f"transcript     {history_path()}",
        language="text",
    )

    st.markdown("##### Transcript")
    transcript_rows = history_load()
    if not transcript_rows:
        st.caption("No questions asked yet.")
    else:
        st.dataframe(
            [
                {
                    "asked": item.timestamp,
                    "question": item.question[:120],
                    "model": item.model.split("/")[-1] if item.model else "-",
                    "seconds": round(item.duration_seconds, 1),
                }
                for item in transcript_rows
            ],
            width="stretch",
            hide_index=True,
        )
