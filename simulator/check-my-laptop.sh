#!/usr/bin/env bash
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$HERE"
source "$HERE/tools/pick_python.sh"
exec "$PY" tools/check_install.py
