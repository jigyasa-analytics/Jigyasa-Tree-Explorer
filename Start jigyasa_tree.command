#!/bin/bash
# Starts the jigyasa_tree app. Double-click this file (Mac) or run it (Linux).
# The first start sets everything up (needs the internet, a few minutes).
cd "$(dirname "$0")" || exit 1
PY=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python is not installed. Install Python 3.10 or newer from https://www.python.org/downloads/"
  read -r -p "Press Enter to close."
  exit 1
fi
"$PY" launch.py || read -r -p "Press Enter to close."
