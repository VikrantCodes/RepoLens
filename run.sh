#!/usr/bin/env bash
# Start RepoLens.
#
# The pinned dependencies in app/requirements.txt are what make ChromaDB,
# pydantic and LiteLLM work together. If the project virtualenv exists it is
# used directly; otherwise the app is started with the current interpreter and
# will re-exec itself into the virtualenv if one is created later.
#
# Override the port with PORT=8502 ./run.sh
set -euo pipefail

cd "$(dirname "$0")"

VENV=".venv"
PORT="${PORT:-8501}"

if [ ! -x "$VENV/bin/python" ]; then
    echo "No virtualenv found at $VENV."
    echo "Create it with:"
    echo "  python3.12 -m venv $VENV"
    echo "  $VENV/bin/pip install -r app/requirements.txt"
    exit 1
fi

PYTHON="$VENV/bin/python"

echo "Using $("$PYTHON" --version) from $VENV"

# Report what is holding the port instead of letting Streamlit fail with a
# bare "Port 8501 is not available".
if command -v lsof >/dev/null 2>&1; then
    HOLDERS="$(lsof -ti:"$PORT" 2>/dev/null || true)"
    if [ -n "$HOLDERS" ]; then
        echo ""
        echo "Port $PORT is already in use by:"
        for pid in $HOLDERS; do
            echo "  PID $pid: $(ps -p "$pid" -o command= 2>/dev/null | head -c 120 || echo 'unknown')"
        done
        echo ""
        echo "Stop it, or start on another port:"
        echo "  PORT=8502 ./run.sh"
        exit 1
    fi
fi

exec "$PYTHON" -m streamlit run app/streamlit_app.py \
    --server.port="$PORT" \
    --server.headless="${STREAMLIT_HEADLESS:-false}" \
    "$@"
