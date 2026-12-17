"""Command line entry point for RepoLens.

``repolens`` starts the Streamlit app on the project virtualenv, and
``repolens doctor`` reports whether the current environment can run the Chroma
vector store - the quickest way to find out why an instance fell back to the
numpy index.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

try:
    from app.interpreter import runtime_summary, virtualenv_python
    from app.vectorstore import open_vector_store
    from app.workspace import vector_store_root
except ImportError:  # pragma: no cover - running from the app folder
    from interpreter import runtime_summary, virtualenv_python
    from vectorstore import open_vector_store
    from workspace import vector_store_root

APP_FILE = Path(__file__).with_name("streamlit_app.py")


def _run_doctor() -> int:
    """Report the runtime, the vector store backend and the provider setup."""
    runtime = runtime_summary()
    print("RepoLens doctor")
    print("-" * 40)
    print(f"Python           {runtime['python']}")
    print(f"Executable       {runtime['executable']}")
    print(f"Virtualenv       {'yes' if runtime['in_virtualenv'] else 'no'}")
    print(f"ChromaDB         {runtime['chroma_version']}")
    persistent = "available" if runtime["has_persistent_client"] else "MISSING"
    print(f"PersistentClient {persistent}")

    try:
        store = open_vector_store(vector_store_root())
        print(f"Vector store    {store.backend}")
        print(f"Index path      {vector_store_root()}")
        if store.backend != "chromadb":
            print()
            print("The numpy fallback is in use. ChromaDB cannot start on this")
            print("interpreter - create the project virtualenv and retry:")
            print("  python3.12 -m venv .venv")
            print("  .venv/bin/pip install -r app/requirements.txt")
            return 1
    except Exception as exc:  # noqa: BLE001
        print(f"Vector store    unavailable - {exc}")
        return 1

    venv_python = virtualenv_python()
    print(f"Project venv    {venv_python if venv_python else 'not created'}")
    return 0


def _run_app(port: int, headless: bool) -> int:
    """Start the Streamlit app."""
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_FILE),
        f"--server.port={port}",
        f"--server.headless={'true' if headless else 'false'}",
    ]
    print(f"Starting RepoLens on http://localhost:{port}")
    return subprocess.run(command, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="repolens", description="RepoLens - GitHub Repo Explainer")
    subparsers = parser.add_subparsers(dest="command")

    serve = subparsers.add_parser("serve", help="start the web app (default)")
    serve.add_argument("--port", type=int, default=8501)
    serve.add_argument("--headless", action="store_true")

    subparsers.add_parser("doctor", help="check the runtime and vector store backend")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _run_doctor()
    if args.command == "serve":
        return _run_app(args.port, args.headless)
    return _run_app(8501, False)


if __name__ == "__main__":
    sys.exit(main())
