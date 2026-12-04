#!/usr/bin/env bash
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$HERE"
source "$HERE/tools/pick_python.sh"
exec "$PY" start_simulator.py --workspace "$WORK" "${SIM_PORT_ARGS[@]}" "$@"
