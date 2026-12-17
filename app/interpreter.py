"""Interpreter guard.

RepoLens only works correctly on the project virtualenv. The pinned
pydantic / LiteLLM / ChromaDB combination in ``app/requirements.txt`` is what
makes the Chroma vector store start, and ChromaDB itself cannot be installed
on Python 3.15 at all - its ``onnxruntime`` dependency has no 3.15 wheel.

So when the app is started with a system Python that cannot run Chroma, it
re-executes itself with the project virtualenv's interpreter. ``os.execv``
replaces the current process, so the PID, the terminal and the process
supervisor all stay unchanged - this looks like the original command simply ran
with the right interpreter.

The server settings are carried across explicitly, because Streamlit rewrites
``sys.argv`` and does not export its configuration as environment variables
once the script is running.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from pathlib import Path

REEXEC_FLAG = "REPOLENS_REEXEC"


def project_root() -> Path:
    """The project root (the directory holding ``app/`` and ``.venv/``)."""
    return Path(__file__).resolve().parents[1]


def virtualenv_python() -> Path | None:
    """Path to the project virtualenv's interpreter, if it exists."""
    candidate = project_root() / ".venv" / "bin" / "python"
    return candidate if candidate.exists() else None


def _venv_has_working_chromadb(python_path: Path) -> bool:
    """Check whether the virtualenv's Chroma can open a persistent client."""
    probe = (
        "import chromadb, tempfile; "
        "chromadb.PersistentClient(path=tempfile.mkdtemp(prefix='repolens_probe_')); "
        "print('ok')"
    )
    try:
        result = subprocess.run(
            [str(python_path), "-c", probe],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and "ok" in result.stdout


def _current_script_path() -> Path | None:
    """The script Streamlit is running, if we are inside a Streamlit run."""
    if not sys.argv:
        return None
    candidate = Path(sys.argv[0])
    if candidate.suffix != ".py" or not candidate.exists():
        return None
    return candidate.resolve()


def _server_settings() -> list[str]:
    """Recover the server options Streamlit was started with."""
    settings: list[str] = []
    try:
        import streamlit as st

        port = st.get_option("server.port")
        address = st.get_option("server.address")
        headless = st.get_option("server.headless")
        if port:
            settings += ["--server.port", str(port)]
        if address:
            settings += ["--server.address", str(address)]
        if headless is not None:
            settings += ["--server.headless", "true" if headless else "false"]
    except Exception:  # noqa: BLE001 - the guard must never break startup
        pass
    return settings


def _listening_socket_fds() -> list[int]:
    """Find the file descriptors of this process's listening TCP sockets."""
    fds: list[int] = []
    try:
        result = subprocess.run(
            ["lsof", "-p", str(os.getpid()), "-a", "-iTCP", "-sTCP:LISTEN", "-F", "f"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return fds
    for line in result.stdout.splitlines():
        if line.startswith("f"):
            digits = line[1:].strip()
            if digits.isdigit():
                fds.append(int(digits))
    return fds


def _release_listening_socket() -> None:
    """Release the server's listening socket before the interpreter swap.

    Streamlit's server socket is not close-on-exec, so the replacement process
    would inherit it and find the port still taken. Only the listening socket
    is closed - closing every descriptor would break libuv's internal pipes.
    """
    for fd in _listening_socket_fds():
        with contextlib.suppress(OSError):
            os.close(fd)


def ensure_project_interpreter() -> None:
    """Re-exec with the project virtualenv when the current one cannot run Chroma.

    Does nothing when the app already runs on the virtualenv, when no
    virtualenv exists, when the virtualenv's Chroma is broken too, or when the
    app was not started through Streamlit.
    """
    if os.environ.get(REEXEC_FLAG):
        # Already re-executed once; do not loop.
        return

    venv_python = virtualenv_python()
    if venv_python is None:
        return

    script = _current_script_path()
    if script is None:
        return

    try:
        current = Path(sys.executable).resolve()
        target = venv_python.resolve()
    except OSError:
        return
    if current == target:
        return

    if not _venv_has_working_chromadb(venv_python):
        return

    env = dict(os.environ)
    env[REEXEC_FLAG] = "1"
    env["VIRTUAL_ENV"] = str(venv_python.parent.parent)
    env["PATH"] = f"{venv_python.parent}:{env.get('PATH', '')}"

    argv = [
        str(venv_python),
        "-m",
        "streamlit",
        "run",
        str(script),
        *_server_settings(),
    ]
    print(
        "RepoLens: switching to the project virtualenv (.venv) so the Chroma vector store can start.",
        flush=True,
    )
    _release_listening_socket()
    with contextlib.suppress(OSError):
        # If the exec fails, carry on with the current interpreter rather than
        # refusing to start.
        os.execv(str(venv_python), argv)


def runtime_summary() -> dict:
    """Describe the interpreter and vector store currently in use."""
    try:
        import chromadb

        chroma_version = chromadb.__version__
        has_persistent_client = hasattr(chromadb, "PersistentClient")
    except Exception:  # noqa: BLE001
        chroma_version = "unavailable"
        has_persistent_client = False
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "in_virtualenv": Path(sys.prefix) != Path(sys.base_prefix),
        "chroma_version": chroma_version,
        "has_persistent_client": has_persistent_client,
    }
