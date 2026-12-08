#!/usr/bin/env bash
# Starts the API (port 8000) in the background and the Streamlit UI (port 8501).
# On first run it creates .venv and installs requirements.txt into it; later runs just activate it.
set -e
cd "$(dirname "$0")"

if [ ! -f .venv/bin/activate ]; then
    echo ">>> .venv not found, creating it"
    SYS_PY=$(command -v python3 || command -v python) || { echo "Python not found" >&2; exit 1; }
    "$SYS_PY" -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
else
    source .venv/bin/activate
fi
PY=python   # the venv's python, after activation

# skip Streamlit's first-run e-mail prompt (it blocks start-up otherwise)
mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"

"$PY" -m uvicorn app.api:app --port 8000 &
API_PID=$!
trap "kill $API_PID" EXIT
sleep 15
echo ">>> Open http://localhost:8501"
"$PY" -m streamlit run app/streamlit_app.py --server.port 8501
