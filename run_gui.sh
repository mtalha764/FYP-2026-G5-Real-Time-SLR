#!/usr/bin/env bash
# Start the Sign Language Recognition GUI (macOS / Linux).  bash run_gui.sh  [--demo]
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv && . .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt || exit 1
else
  . .venv/bin/activate
fi
python gui_app.py "$@"
