#!/bin/sh
# SPDX-License-Identifier: MIT
# Tundra setup wizard for Linux: looks at this computer, offers the models that fit, downloads the
# weights (with the image file), writes the profile and starts the server.
#
#   ./start.sh            ask a few questions (Enter takes the recommended answer)
#   ./start.sh --plan     only show the computer and the offers
#   ./start.sh --yes      take the recommended offer without questions
#
# Every option of configs/wizard.py works here too. Needs Python 3.10 or newer, nothing else.
# The .venv folder from the install steps is used when it is there.
cd "$(dirname "$0")" || exit 1
ok_py() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }
PY=""
for candidate in .venv/bin/python terminal/.venv/bin/python python3 python3.13 python3.12 python3.11 python3.10 python; do
  if command -v "$candidate" >/dev/null 2>&1 && ok_py "$candidate"; then
    PY="$candidate"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer was not found." >&2
  echo "On Ubuntu or Debian: sudo apt install python3    On Fedora: sudo dnf install python3" >&2
  exit 1
fi
exec "$PY" configs/wizard.py "$@"
