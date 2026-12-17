# RepoLens

![CI](https://github.com/VikrantCodes/RepoLens/actions/workflows/ci.yml/badge.svg)

**GitHub Repo Explainer** — point it at a repository and ask questions about the code.

RepoLens clones a GitHub repository, splits every source file into overlapping
chunks, embeds them with SentenceTransformer, stores the vectors in a persistent
Chroma collection, and answers each question from the retrieved passages sent to
an LLM through LiteLLM.

The provider is chosen in the sidebar, so the same app talks to a local LM Studio
or Ollama server, or to a hosted provider such as NVIDIA NIM or Groq. Nothing
leaves the machine unless you choose a hosted provider.

```
clone → chunk → embed → Chroma → retrieve → LiteLLM → answer
```

## Screenshots

### Light

![Light theme - the empty state](docs/screenshots/light/01-empty-state.png)

![Light theme - the repository indexed into Chroma](docs/screenshots/light/02-indexed.png)

![Light theme - provider selection with the models the server actually serves](docs/screenshots/light/04-model.png)

![Light theme - a grounded answer with the passages behind it](docs/screenshots/light/05-answer.png)

![Light theme - browsing the cloned files](docs/screenshots/light/06-files.png)

### Dark

![Dark theme - the empty state](docs/screenshots/dark/01-empty-state.png)

![Dark theme - the repository indexed into Chroma](docs/screenshots/dark/02-indexed.png)

![Dark theme - provider selection with the models the server actually serves](docs/screenshots/dark/04-model.png)

![Dark theme - a grounded answer with the passages behind it](docs/screenshots/dark/05-answer.png)

![Dark theme - browsing the cloned files](docs/screenshots/dark/06-files.png)

*Captured against [`school-maintenance-local`](https://github.com/VikrantCodes/school-maintenance-local)
with LM Studio and `qwen3.5-4b-mlx`. The UI follows the theme Streamlit is
running in - the colours are detected at runtime, so both are first class.*

## Setup

Requires **Python 3.11 or 3.12** (see `.python-version`). The pinned dependency set
keeps pydantic, LiteLLM and ChromaDB mutually compatible - a newer pydantic breaks
ChromaDB 1.5, and a newer LiteLLM needs pydantic 2.11+.

```bash
git clone https://github.com/VikrantCodes/RepoLens
cd RepoLens
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r app/requirements.txt
```

Then start the app:

```bash
./run.sh
```

Open http://localhost:8501.

The first run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB). Everything
after that is local.

#### Checking the runtime

If the app ever falls back to the numpy index, `doctor` says why:

```bash
# from a checkout
PYTHONPATH=app .venv/bin/python -m app.cli doctor

# or install the package and use the console script
pip install .
repolens doctor
```

```
RepoLens doctor
----------------------------------------
Python           3.12.14
Virtualenv       yes
ChromaDB         1.5.9
PersistentClient available
Vector store    chromadb
Index path      .../RepoLens/data/vectorstore
```

It reports the interpreter, the ChromaDB version, whether `PersistentClient`
exists and which backend is active - and prints the fix if Chroma cannot start.

> **Python 3.15 cannot run ChromaDB at all.** ChromaDB depends on `onnxruntime`,
> which has no 3.15 wheel, so `pip install chromadb` fails on 3.15. This is not a
> configuration mistake - it is a missing wheel.
>
> The app therefore restarts itself on the project virtualenv when it detects
> that it was launched with an interpreter that cannot run Chroma. Launch it any
> way you like - `streamlit run app/streamlit_app.py`, `python -m streamlit run ...`
> or `./run.sh` - and it ends up on the interpreter that works:
>
> ```
> RepoLens: switching to the project virtualenv (.venv) so the Chroma vector store can start.
> ```
>
> The server keeps the same port, and the **⚙️ Runtime** panel in the sidebar
> always shows the Python version, the ChromaDB version and the active vector
> store backend. If it says `numpy-fallback`, the virtualenv is missing or
> broken - run `python3.12 -m venv .venv && .venv/bin/pip install -r app/requirements.txt`.

### Model providers

RepoLens talks to one interface, so the inference backend is switched from the
sidebar - no code changes, no restart.

| Provider | Transport | Notes |
|---|---|---|
| `LM Studio (Local)` | LiteLLM → OpenAI-compatible | **The default.** LM Studio runs natively on macOS. |
| `Ollama (Local)` | LiteLLM → Ollama | Fallback. |
| `Groq` | LiteLLM → Groq | Free tier: 6,000 req/min, 6,000 tokens/min. |
| `NVIDIA NIM` | LiteLLM → NVIDIA NIM | Hosted models at `integrate.api.nvidia.com`. |
| `OpenAI`, `Anthropic`, `Together AI` | LiteLLM | Hosted providers. |
| `Custom` | LiteLLM | Any LiteLLM model string. |

**Everything goes through LiteLLM.** The local servers are not special-cased
with a raw HTTP call - LM Studio is reached through LiteLLM's `openai` provider
and Ollama through its `ollama` provider. The sidebar shows the resolved route
for the current model, so there is never any doubt where a request goes:

```
LiteLLM model: openai/qwen3.5-4b-mlx
Routes via LiteLLM → OpenAI-compatible · http://localhost:1234/v1
```

A model string LiteLLM cannot route is flagged in the sidebar before a query
is sent, rather than failing after the fact.

**LM Studio (the default):**

```bash
# 1. Start LM Studio and load a model
lms load qwen3.5-4b-mlx

# 2. Start the local server (or use the Developer tab)
lms server start          # -> http://localhost:1234/v1
```

Then pick **LM Studio (Local)** in the sidebar. The app reads
`http://localhost:1234/v1/models` and lists every model the server actually
serves, so the dropdown cannot drift from reality. **No API key is needed** - a
dummy one is sent because the OpenAI wire format requires a header.

`qwen3.5-4b-mlx` is a *reasoning* model: it spends part of its token budget on
a "Thinking Process" block before answering. The Max Tokens default is
therefore **4096**, not 1000. If the model still returns only reasoning, RepoLens
shows that reasoning and warns that the budget was exhausted - it never shows a
blank answer.

**Ollama (fallback):**

```bash
ollama serve && ollama pull lfm3:1.7b
```

Pick **Ollama (Local)** in the sidebar. The app reads `http://localhost:11434/api/tags`
and lists the installed models. No API key is needed.

**Hosted providers:**

Pick **Groq**, **NVIDIA NIM** or another LiteLLM provider and paste the API key.
The key is written to the matching environment variable (`GROQ_API_KEY`,
`NVIDIA_API_KEY`, ...) for the current process and is never written to disk.
If the variable is already set, the field starts pre-filled.

> **Why two local transports?** LM Studio speaks the OpenAI wire format and is
> driven through LiteLLM's `openai/` provider. Ollama is driven through LiteLLM's
> `ollama/` provider. Both need the model id to carry its provider prefix -
> LiteLLM refuses a bare `qwen2.5:0.5b` with *"LLM Provider NOT provided"*.
> RepoLens adds the prefix automatically and shows the routed string in the
> sidebar, so it is always visible which model is actually called.

> **Reasoning models.** `qwen3.5-4b-mlx` is a hybrid reasoning model: left alone
> it spends its whole token budget on a "Thinking Process" block and returns an
> empty answer. The Max Tokens default is therefore **4096**, not 1000. If the
> model still returns only reasoning, RepoLens shows that reasoning and warns
> that the token budget was exhausted - it never shows a blank answer.

## The interface

Three tabs, and nothing in the way.

### 💬 Ask

Ask a question and the answer lands in a transcript that stays on the page.
Every exchange is kept - the question, the answer, the passages behind it and
the model that produced it - so nothing has to be copied out by hand.

Answers are rendered as markdown, so the tables, lists and headings a model
writes come out formatted rather than as raw `**` and `|`.

The transcript is written to `data/history.json`, which means it survives a
restart, a rebuild or a new browser session. The sidebar lists the last few
questions; click one to put it back in the box.

Question chips suggest a starting point once a repository is loaded.

### 📂 Files

The clone is a real working tree, so the files are readable in the app:

- a **tree** of every file, with a badge showing how many chunks each indexed
  file contributed
- a **filter** for narrowing the tree (`*.py`, `src/`)
- **grep** across the whole clone, with the matching lines shown inline
- a **file viewer** - click any file to read it with syntax highlighting, and
  see its size, line count and chunk count
- **images are previewed** rather than dumped as bytes, and binary files say
  so instead of printing mojibake

The point is to check an answer against the code it came from without leaving
the page.

### 🧬 Index

What is on disk, where it is, and what the runtime looks like: the vector store
backend, the chunk count, the Python and ChromaDB versions, the managed paths
and the full transcript.

### Light and dark

Streamlit computes its theme on the server and does not expose it as CSS
variables, so a stylesheet that hardcodes colours breaks the moment the theme
changes. RepoLens detects the effective theme at runtime - reading the computed
background of the document and watching for changes - and every surface has a
light and a dark definition. Both look deliberate.

## How it works

```
GitHub URL ──▶ shallow clone ──▶ walk the tree ──▶ chunk (1000/200)
                                                      │
                            SentenceTransformer ─────┤
                            (all-MiniLM-L6-v2)       │
                                                      ▼
                                          Chroma (cosine space)
                                                      │
question ──▶ same embedder ──▶ top-5 passages ──▶ prompt ──▶ LiteLLM ──▶ answer
                                                      │
                                                      ▼
                                          transcript (data/history.json)
```

| Stage | What happens |
|---|---|
| Clone | `git clone --depth 1` into `data/repos/<name>-<hash>`. A re-clone of the same URL replaces the previous copy instead of accumulating duplicates. |
| Walk | Every `.py`, `.js`, `.ts`, `.md`, `.json`, `.yaml`, `.yml`, `.css` and `.html` file is read, skipping `.git`. |
| Chunk | `RecursiveCharacterTextSplitter` cuts each file into 1000-character chunks with a 200-character overlap, respecting paragraph and line boundaries first. |
| Embed | `all-MiniLM-L6-v2` produces 384-dimensional vectors, L2-normalised. |
| Store | A persistent Chroma collection (`repo_explainer`) in cosine space. The collection is rebuilt whenever a new repository is indexed. If the installed ChromaDB cannot start, the app falls back to an on-disk numpy cosine index and says so in the UI. |
| Retrieve | The question is embedded with the same model and the five nearest chunks are returned. |
| Answer | The passages are labelled with their source file and sent to the configured provider through LiteLLM. |

### Why the index is rebuilt, not appended

A Chroma collection is keyed by document id, so re-indexing the same repository
with the same chunk ids would be a no-op and stale chunks would survive a
re-clone. RepoLens clears the collection before every index, so the index always
matches the clone on disk.

### Storage

Clones, the Chroma index and the transcript live on disk, not in a browser cache:

```
data/
├── repos/           cloned repositories, one directory per URL
├── vectorstore/     the Chroma collection
└── history.json     the question and answer transcript
```

The root is configurable with `REPOLENS_DATA_DIR`. In a checkout it is
`<project>/data`; installed as a package it is `~/.repolens/data`, because
site-packages is not a place to keep cloned repositories. Because the clone is
a real working tree, the indexed code can be opened, grepped and diffed like
any other checkout - and read it in the **Files** tab. **Remove from disk** in
the sidebar deletes the clone, the index and the transcript entries for it.

Clones outlive the browser session and the container. Reopen the app and the
sidebar offers the clones already on disk under **Clones on disk** - pick one
and it is re-indexed, with no URL to retype. Each clone records where it came
from in a `.repolens.json` file next to the checkout.

| Variable | Default | Meaning |
|---|---|---|
| `REPOLENS_DATA_DIR` | `<project>/data`, or `~/.repolens/data` when installed | Where clones, the Chroma index and the transcript are written. |
| `GROQ_API_KEY` | *empty* | Groq key. Read from the environment, entered in the sidebar, or both. |
| `NVIDIA_API_KEY` | *empty* | NVIDIA NIM key. |
| `OPENAI_API_KEY` | *empty* | OpenAI key. |
| `ANTHROPIC_API_KEY` | *empty* | Anthropic key. |
| `TOGETHER_API_KEY` | *empty* | Together AI key. |

## Deployment

RepoLens is a **native Python application**. Everything runs as a local process:
the Streamlit dashboard, the Git clones and the Chroma index.

```bash
./run.sh
```

### Container

The same app also ships as a container, for a machine that should not have the
Python dependencies installed on the host.

```bash
docker compose up --build -d
open http://localhost:8501

docker compose logs -f repolens   # logs
docker compose down                # stop, keep the clones
docker compose down -v             # stop, delete the clones too
```

The image installs a CPU-only torch, runs as a non-root user and declares a
healthcheck. Clones and the index are kept in the `repolens-data` volume, mounted
at `/app/data`, so they survive a rebuild. `host.docker.internal` is wired up, so
the container can reach an LM Studio or Ollama server running on the host.

The image is ~610 MB - CPU-only torch, no CUDA wheels. (`docker images` may
report a larger number: it counts the shared manifest layers at full size.
`docker image inspect repolens:latest --format '{{.Size}}'` is the real figure.)

#### Should you use the container?

Native is the better default; the container is there for the cases native
cannot cover.

| | Native (`./run.sh`) | Container (`docker compose up`) |
|---|---|---|
| **Setup** | A virtualenv and `pip install` | Nothing installed - Docker only |
| **Model server** | `localhost` works as-is | Needs `host.docker.internal`, a LAN address or a remote endpoint |
| **Host GPU** | Uses it directly | Not passed through by default |
| **Clones and index** | `data/` in the project | A named volume, `/app/data` |
| **Isolation** | Shares the host Python | Cannot touch the host filesystem |
| **Rebuild cost** | None | ~3 min for the image |
| **Best for** | Development, a laptop, a local GPU | A server, a client deployment, a clean machine |

**Use the container** when the app runs on someone else's machine, when the
host's Python is not yours to change, or when you want the clone and index to
live in a volume rather than in a checkout.

**Stay native** when you are developing, when the model server is on the same
machine, or when you want the host GPU - a container cannot reach it without
extra configuration.

> **The container is a client of the model server, not the model server.** It
> ships no weights. Point `REPOLENS_BASE_URL` at an LM Studio or Ollama server
> on the host (`http://host.docker.internal:11434`), on the LAN, or at a hosted
> provider. The embedding model *is* bundled - `all-MiniLM-L6-v2` is downloaded
> on first run into the `repolens-huggingface` volume.

#### Configuring a deployed instance

The provider, model and endpoint can be pinned from the environment, so a
deployed instance opens on the right configuration instead of asking for a
click. The sidebar can still override any of it.

```bash
REPOLENS_PROVIDER="LM Studio (Local)" \
REPOLENS_MODEL="openai/qwen3.5-4b-mlx" \
REPOLENS_BASE_URL="http://host.docker.internal:1234/v1" \
docker compose up --build -d
```

| Variable | Meaning |
|----------|---------|
| `REPOLENS_PROVIDER` | `Groq (Free)`, `Groq (8b Fast)`, `NVIDIA NIM`, `OpenAI`, `Anthropic`, `Together AI`, `LM Studio (Local)`, `Ollama (Local)` or `Custom`. |
| `REPOLENS_MODEL` | The LiteLLM model string, e.g. `ollama/lfm3:1.7b` or `groq/llama-3.1-70b-versatile`. |
| `REPOLENS_BASE_URL` | The inference endpoint. Use it to reach a host model server, a LAN box or a remote gateway. |
| `REPOLENS_TEMPERATURE` | Sampling temperature, default `0.7`. |
| `REPOLENS_MAX_TOKENS` | Response budget, default `4096`. |
| `REPOLENS_DATA_DIR` | Where clones and the index live, default `/app/data` in the container. |

`REPOLENS_BASE_URL` also drives the model list: the app asks that endpoint what
it serves, so the dropdown reflects the server you are actually pointed at.

#### What the container was verified to do

The image was built and then driven end to end, in the browser, against the
container:

- clone `school-maintenance-local` into the `/app/data` volume
- chunk 271 pieces and embed them to 384 dimensions
- index them into a real ChromaDB collection (`backend: chromadb`)
- retrieve the top passages for a question
- answer through LiteLLM against LM Studio on the host (`qwen3.5-4b-mlx`,
  1945 characters)
- restore the clone in a second browser session from the volume

## Architecture

```
app/
├── streamlit_app.py   the UI: clone, index, retrieve, answer, browse
├── theme.py           the design system and runtime theme detection
├── history.py         the question and answer transcript
├── repofiles.py       browsing and grepping the cloned files
├── routing.py         resolves a model string to its LiteLLM provider
├── interpreter.py     switches to the project virtualenv when needed
├── vectorstore.py     Chroma collection with a numpy fallback, cosine space
├── workspace.py       clone lifecycle and on-disk storage
├── textsplit.py       recursive character text splitter
├── cli.py             `repolens` entry point and `repolens doctor`
└── requirements.txt   pinned dependencies
run.sh                 starts the app on the project virtualenv
```

| Module | Responsibility |
|---|---|
| `streamlit_app.py` | The Streamlit interface and the RAG pipeline that drives it. |
| `theme.py` | Detects the effective theme at runtime and supplies the light and dark stylesheet. |
| `history.py` | Writes and reads the question and answer transcript. |
| `repofiles.py` | Lists, filters, greps and reads the cloned files, and classifies images and binaries. |
| `routing.py` | Resolves a model string to the LiteLLM provider that will serve it. |
| `interpreter.py` | Detects an interpreter that cannot run ChromaDB and restarts the app on the project virtualenv, keeping the port. |
| `vectorstore.py` | Opens the persistent Chroma client; falls back to a numpy cosine index when Chroma cannot start. |
| `workspace.py` | Clones repositories into the managed workspace and reports disk usage. |
| `textsplit.py` | Splits source files into overlapping chunks. |
| `cli.py` | `repolens` starts the app; `repolens doctor` explains a degraded runtime. |

## Stack

Python 3.11/3.12, Streamlit, LiteLLM, ChromaDB, SentenceTransformer, PyTorch,
GitPython, requests.

### Dependency pins and why they exist

| Pin | Reason |
|-----|--------|
| `pydantic>=2.0,<2.11` | LiteLLM 1.63 and ChromaDB 1.5 are modelled against pydantic 2.10; newer LiteLLM uses `typing_extensions.ReadOnly`, which pydantic 2.10 cannot model. |
| `litellm>=1.60,<1.64` | Keeps the provider surface stable across the pinned pydantic version. |
| `chromadb>=1.0,<1.6` | The on-disk index format is version specific. 1.0 is the oldest release with the embedding-function protocol the app relies on. |
| `torch>=2.4,<2.16` | torch 2.16 loads SentenceTransformer checkpoints as meta tensors on aarch64 and fails with *"Cannot copy out of meta tensor"*. |
| `streamlit>=1.68,<2` | `st.iframe`, which the theme detector uses, arrived in 1.68. Older releases fall back to the deprecated components API and print a warning. |

Python itself is pinned too, and not by preference: ChromaDB needs `onnxruntime`,
which has no wheel for Python 3.13 or newer - so 3.11/3.12 are the newest
interpreters ChromaDB can be installed on.

The vector index is only a cache of the clone on disk. If the Chroma directory
was written by an incompatible version, the collection is rebuilt rather than
failing.

## Honest caveats

- **Small local models give weaker answers.** `qwen2.5:0.5b` is a toy next to
  `qwen3.5-4b-mlx`. The retrieval is the same either way, so a better model
  changes only the writing, not the evidence.
- **The answer can be wrong.** It is generated by an LLM from the retrieved
  passages. The retrieved context is always shown underneath the answer so the
  claim can be checked against the source file.
- **Only text files are indexed.** Images, notebooks, binaries and compiled
  artefacts are skipped.
- **The embedding model is fixed.** `all-MiniLM-L6-v2` runs on CPU and is good
  enough for code; a code-specific embedder would retrieve better, but would
  mean a second model download.
- **API keys are held in the process environment.** They are never written to
  disk, but they live in the Streamlit process for as long as it runs.
- **The container cannot use the host GPU** without extra configuration, so a
  containerised instance relies on a CPU embedding model and an external
  inference server.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Copyright 2026 VikrantCodes.
