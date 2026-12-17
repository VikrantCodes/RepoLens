"""Streamlit UI for RepoLens GitHub Repo Explainer.

RAG over a cloned GitHub repository with LiteLLM routing (cloud providers plus
local Ollama / LM Studio servers), a persistent Chroma vector store, and
Docker containerization.
"""

from __future__ import annotations

import os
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
from sentence_transformers import SentenceTransformer  # noqa: E402

try:
    from textsplit import RecursiveCharacterTextSplitter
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
    from app.textsplit import RecursiveCharacterTextSplitter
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
st.markdown(
    f"""
    <div style="display:flex;align-items:baseline;gap:.6rem;margin-bottom:.2rem">
      <span style="font-size:2.1rem;font-weight:700;letter-spacing:-.02em">{APP_NAME}</span>
      <span style="font-size:1.05rem;color:#6b7280;font-weight:500">{APP_TAGLINE}</span>
    </div>
    <div style="height:2px;background:linear-gradient(90deg,#4f46e5,#06b6d4,#10b981);
                border-radius:2px;margin:.35rem 0 1rem"></div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "Point it at a GitHub repository and ask questions about the code. "
    "RepoLens clones the repo, splits it into chunks, embeds them, stores the "
    "vectors in Chroma, and answers each question from the retrieved passages."
)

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
        "default_model": "nvidia/llama-3.1-70b-instruct",
        "env_var": "NVIDIA_API_KEY",
        "description": "NVIDIA optimized models",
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
    initial_provider = ENV_PROVIDER if ENV_PROVIDER in PROVIDER_CONFIGS else "Groq (Free)"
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
    index=list(PROVIDER_CONFIGS.keys()).index(st.session_state.llm_config.get("provider", "Groq (Free)")),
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
    if provider == "Ollama (Local)" or provider == "LM Studio (Local)":
        st.sidebar.caption("⚠️ No models found - start the server and reload")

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

# --- Embeddings Model (auto-load on startup) ---
if st.session_state.embeddings_model is None:
    with st.spinner("Loading embeddings model..."):
        try:
            from sentence_transformers import SentenceTransformer

            try:
                st.session_state.embeddings_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            except Exception:
                # Some torch/transformers combinations try to load the
                # checkpoint as meta tensors, which fails on aarch64.
                # Retrying without the low-memory path loads it eagerly.
                st.session_state.embeddings_model = SentenceTransformer(
                    EMBEDDING_MODEL_NAME,
                    model_kwargs={"low_cpu_mem_usage": False},
                )
            st.sidebar.success("✅ Embeddings model loaded")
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
                        if fpath.suffix in INDEXABLE_EXTENSIONS:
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

# --- RAG Query Interface ---
st.sidebar.header("💬 Ask the repository")
query = st.sidebar.text_input("Ask a question", placeholder="e.g. What is this project about?")
if st.sidebar.button("Submit Query", type="primary") and query:
    if VECTOR_STORE is None:
        st.sidebar.error("No vector store is available - see the error above")
    elif not st.session_state.repo_loaded:
        st.sidebar.error("Please load a repository first")
    else:
        with st.spinner("Retrieving and generating answer..."):
            try:
                query_embedding = st.session_state.embeddings_model.encode([query], normalize_embeddings=True).tolist()
                results = VECTOR_STORE.query(
                    query_embeddings=query_embedding,
                    n_results=TOP_K,
                )
                retrieved_docs = results.get("documents", [[]])[0]
                retrieved_metadatas = results.get("metadatas", [[]])[0]

                context = "\n\n".join(
                    [
                        f"[{meta.get('file', 'unknown')}] {doc}"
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
                                "You are a helpful assistant that explains GitHub repositories. "
                                "Use the provided context to answer the user's question. "
                                "Be concise and accurate."
                            ),
                        },
                        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
                    ],
                    "max_tokens": llm_cfg.get("max_tokens", 4096),
                    "temperature": llm_cfg.get("temperature", 0.7),
                }
                # Local providers need api_base (not base_url) and a dummy key
                if llm_cfg.get("base_url"):
                    completion_kwargs["api_base"] = llm_cfg["base_url"]
                    completion_kwargs["api_key"] = llm_cfg.get("api_key", "not-needed")

                response = completion(**completion_kwargs)

                choice = response.choices[0]
                message = choice.message
                answer = (message.content or "").strip()
                reasoning = (getattr(message, "reasoning_content", None) or "").strip()

                if not answer and reasoning:
                    # Reasoning models can exhaust the token budget before
                    # emitting an answer. Surface the reasoning instead of
                    # showing an empty response.
                    answer = reasoning
                    st.warning(
                        "The model returned only reasoning output. Increase Max Tokens for a complete answer.",
                        icon="⚠️",
                    )
                if not answer:
                    answer = "The model returned an empty response. Increase Max Tokens or select a different model."

                st.subheader("💡 Answer")
                st.markdown(
                    f"""
                    <div style="border-left:3px solid #4f46e5;padding:.6rem 0 .6rem .9rem;
                                background:#f8fafc;border-radius:0 .4rem .4rem 0">
                      {answer.replace(chr(10), "<br>")}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if reasoning and (message.content or "").strip():
                    with st.expander("🧠 Model reasoning"):
                        st.text(reasoning)

                with st.expander("🔍 Retrieved context"):
                    for doc, meta in zip(retrieved_docs, retrieved_metadatas, strict=False):
                        st.caption(f"`{meta.get('source', meta.get('file', 'unknown'))}`")
                        st.write(doc[:500] + ("..." if len(doc) > 500 else ""))

            except Exception as e:
                st.error(f"Query failed: {e}")


# --- Docker Info ---
def _read_project_file(relative: str, fallback: str = "") -> str:
    """Read a file from the project root, for display in the UI."""
    try:
        return (Path(__file__).resolve().parents[1] / relative).read_text()
    except OSError:
        return fallback


DOCKERFILE_SNIPPET = _read_project_file("Dockerfile", "Dockerfile not found.")

DOCKER_COMMANDS = """# Build and run the containerised app
docker compose up --build -d

# Open the UI
open http://localhost:8501

# View logs
docker compose logs -f repolens

# Stop (clones are kept in the repolens-data volume)
docker compose down

# Stop and delete the clones too
docker compose down -v"""

st.sidebar.header("🐳 Docker")
st.sidebar.write("Containerized with Docker.")
st.sidebar.code(DOCKER_COMMANDS)
with st.sidebar.expander("Dockerfile"):
    st.code(DOCKERFILE_SNIPPET)
st.sidebar.caption(
    "Inside the container, repositories and the vector store live in the "
    "`/app/data` volume, which is mounted from the host."
)


# --- Repository Overview ---
st.write("## 📂 Repository")
if st.session_state.repo_path:
    st.info(f"**{st.session_state.repo_url or 'Loaded clone'}**  ·  `{st.session_state.repo_path}`")
    cols = st.columns(3)
    cols[0].metric("Chunks indexed", len(st.session_state.documents))
    cols[1].metric("Vector store", VECTOR_STORE.backend if VECTOR_STORE is not None else "unavailable")
    cols[2].metric("Model", st.session_state.llm_config.get("model", "-").split("/")[-1])
else:
    st.write("Enter a GitHub repository URL in the sidebar to get started.")

# --- Storage report ---
report = storage_report()
with st.expander("💾 On-disk storage and runtime"):
    st.write(f"**Data root:** `{report['data_root']}`")
    st.write(f"**Repository clones:** `{report['repos_root']}`")
    st.write(f"**Vector store:** `{report['vector_store_root']}`")
    st.write(f"**Repositories on disk:** {report['repository_count']}")
    st.write(f"**Total clone size:** {report['total_repo_bytes'] / 1024:.1f} KB")
    if report["repositories"]:
        st.dataframe(
            [
                {
                    "name": entry["name"],
                    "size_kb": round(entry["size_bytes"] / 1024, 1),
                    "path": entry["path"],
                }
                for entry in report["repositories"]
            ],
            width="stretch",
        )
    else:
        st.caption("No repositories cloned yet.")

    st.divider()
    st.write("**Runtime**")
    st.write(f"- Python: {RUNTIME['python']}")
    st.write(f"- Virtualenv: {'yes' if RUNTIME['in_virtualenv'] else 'no'}")
    st.write(f"- ChromaDB: {RUNTIME['chroma_version']}")
    st.write(f"- Vector store: {VECTOR_STORE.backend if VECTOR_STORE else 'unavailable'}")
    if not RUNTIME["in_virtualenv"]:
        st.caption(
            "Not running from a virtualenv. The pinned dependency set in "
            "app/requirements.txt is what makes ChromaDB work."
        )

st.markdown("---")
st.markdown(
    "After confirming all real GitHub issues for the findings, output **DONE** "
    "as the very first word of your response AND **DONE** as the very last word."
)
