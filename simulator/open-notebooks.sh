#!/usr/bin/env bash
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$HERE"
source "$HERE/tools/pick_python.sh"
EXTRA=()
if is_remote; then
  EXTRA+=(--no-browser)
  echo
  echo "Remote session: open JupyterLab from your own computer with an SSH tunnel."
  echo "  1. On your computer run:   ssh -N -L $JUPYTER_PORT:localhost:$JUPYTER_PORT $(ssh_target)"
  echo "  2. Open the http://localhost:$JUPYTER_PORT/lab?token=... link printed below."
  if [ ${#JUPYTER_PORT_ARGS[@]} -eq 0 ]; then
    echo "     (if Jupyter picks another port such as $((JUPYTER_PORT + 1)), use that number in both places)"
  fi
  echo
fi
exec "$PY" -m jupyterlab --notebook-dir="$WORK" "${JUPYTER_PORT_ARGS[@]}" "${EXTRA[@]}" "$@"
