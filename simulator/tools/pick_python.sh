# Sourced by the launch scripts (expects $HERE): picks the Python, the workspace and the ports for this user.
#   .venv/        native environment made by ./setup-arm64.sh (DGX Spark, Jetson, other ARM64 Linux)
#   python/       the bundled portable Python (x86-64 only)
export TORCH_HOME="$HERE/cache/torch" PYTHONNOUSERSITE=1
if [ -x "$HERE/.venv/bin/python" ]; then
  PY="$HERE/.venv/bin/python"
elif [ "$(uname -m)" = "x86_64" ]; then
  PY="$HERE/python/bin/python3"
else
  echo "The bundled Python is for x86-64 only; this machine is $(uname -m)." >&2
  echo "Run ./setup-arm64.sh once to install a native environment, then try again." >&2
  exit 1
fi

ME="$(id -un)"

# Workspace (images, models, notebooks): the folder's own notebooks/ when it is writable (a personal copy);
# on a shared read-only install (/home/share/jetracer-sim), a private copy in ~/jetracer/notebooks.
if [ -w "$HERE/notebooks" ]; then
  WORK="$HERE/notebooks"
else
  WORK="$HOME/jetracer/notebooks"
  if [ ! -d "$WORK" ]; then
    mkdir -p "$WORK"
    cp -n "$HERE"/notebooks/*.ipynb "$HERE"/notebooks/*.py "$WORK"/ 2>/dev/null
    echo "Made your workspace: $WORK"
  fi
fi

# Ports: every final-project group has its own, so 6 groups can run at once on the shared machine.
#   finalproject-groupNN -> simulator 8700+NN, JupyterLab 8800+NN;  anyone else: 8765 / 8888 or the next free one
SIM_PORT_ARGS=()
JUPYTER_PORT=8888
JUPYTER_PORT_ARGS=()
if [[ "$ME" =~ ^finalproject-group0*([0-9]+)$ ]]; then
  N="${BASH_REMATCH[1]}"
  SIM_PORT_ARGS=(--port $((8700 + N)) --exact-port)
  JUPYTER_PORT=$((8800 + N))
  JUPYTER_PORT_ARGS=(--port "$JUPYTER_PORT" --ServerApp.port_retries=0)
fi

# true over SSH or without a desktop: browsers can't be opened here
is_remote() {
  [ -n "${SSH_CONNECTION:-}${SSH_TTY:-}" ] || [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]
}
ssh_target() {
  local server
  server="$(echo "${SSH_CONNECTION:-}" | awk '{print $3}')"
  echo "$ME@${server:-<this-machine>}"
}
