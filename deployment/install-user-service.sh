#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"

BIND="${JUPYTER_SERVICES_BIND:-100.105.57.2}"
PORT="${JUPYTER_SERVICES_PORT:-8890}"
ROOT="${JUPYTER_SERVICES_ROOT:-$HOME/jupyter-workspace}"
VENV_DIR="$HOME/.venvs/jupyter-services"
CONFIG_DIR="$HOME/.config/jupyter-services"
ENV_FILE="$CONFIG_DIR/environment"
USER_UNIT_DIR="$HOME/.config/systemd/user"
UNIT_NAME="jupyter-services.service"
UNIT_SOURCE="$REPO_DIR/deployment/systemd/$UNIT_NAME"
UNIT_DEST="$USER_UNIT_DIR/$UNIT_NAME"

command -v python3 >/dev/null 2>&1 || {
    printf '%s\n' "python3 is required" >&2
    exit 1
}
command -v systemctl >/dev/null 2>&1 || {
    printf '%s\n' "systemctl is required" >&2
    exit 1
}

install -d -m 0700 "$HOME/.venvs" "$CONFIG_DIR" "$USER_UNIT_DIR" "$ROOT"

python3 - "$ENV_FILE" "$BIND" "$PORT" "$ROOT" <<'PY'
import ipaddress
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile

env_path = Path(sys.argv[1])
bind = sys.argv[2].strip()
port_text = sys.argv[3].strip()
root = Path(sys.argv[4]).expanduser()

try:
    address = ipaddress.ip_address(bind)
except ValueError as exc:
    raise SystemExit("JUPYTER_SERVICES_BIND must be an IPv4 address") from exc
if not isinstance(address, ipaddress.IPv4Address):
    raise SystemExit("JUPYTER_SERVICES_BIND must be an IPv4 address")
if address not in ipaddress.ip_network("100.64.0.0/10"):
    raise SystemExit("JUPYTER_SERVICES_BIND must be a Tailscale IPv4 address")

try:
    port = int(port_text)
except ValueError as exc:
    raise SystemExit("JUPYTER_SERVICES_PORT must be an integer") from exc
if not 1 <= port <= 65535:
    raise SystemExit("JUPYTER_SERVICES_PORT must be between 1 and 65535")
if not root.is_absolute():
    raise SystemExit("JUPYTER_SERVICES_ROOT must be an absolute path")
if any(character in str(root) for character in "\r\n\0"):
    raise SystemExit("JUPYTER_SERVICES_ROOT contains an invalid character")

token = None
if env_path.exists():
    if env_path.is_symlink():
        raise SystemExit(f"Refusing to replace symlink: {env_path}")
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("JUPYTER_SERVICES_TOKEN="):
            continue
        candidate = line.partition("=")[2].strip()
        if candidate.startswith('"') and candidate.endswith('"'):
            candidate = candidate[1:-1]
        if candidate:
            token = candidate
        break

if token is None:
    token = secrets.token_urlsafe(48)
elif re.fullmatch(r"[A-Za-z0-9_-]{32,}", token) is None:
    raise SystemExit("Existing JUPYTER_SERVICES_TOKEN is not a valid URL-safe token")

def quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

contents = "\n".join(
    (
        f"JUPYTER_SERVICES_BIND={address}",
        f"JUPYTER_SERVICES_PORT={port}",
        f"JUPYTER_SERVICES_ROOT={quote(str(root))}",
        f"JUPYTER_SERVICES_TOKEN={token}",
        "",
    )
)

descriptor, temporary_name = tempfile.mkstemp(
    dir=env_path.parent,
    prefix="environment.",
)
try:
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
        temporary_file.write(contents)
        temporary_file.flush()
        os.fsync(temporary_file.fileno())
    os.replace(temporary_name, env_path)
    os.chmod(env_path, 0o600)
except BaseException:
    try:
        os.unlink(temporary_name)
    except FileNotFoundError:
        pass
    raise
PY

if [[ ! -x "$VENV_DIR/bin/python" ]] \
    || ! "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1; then
    if python3 -m virtualenv --version >/dev/null 2>&1; then
        # JetPack images may omit python3-venv while providing user virtualenv.
        python3 -m virtualenv --clear "$VENV_DIR"
    elif ! python3 -m venv "$VENV_DIR"; then
        printf '%s\n' \
            "A working python3-venv or virtualenv installation is required" >&2
        exit 1
    fi
fi

"$VENV_DIR/bin/python" -m pip install --upgrade "$REPO_DIR[notebook]"
install -m 0644 "$UNIT_SOURCE" "$UNIT_DEST"

systemctl --user daemon-reload
systemctl --user enable "$UNIT_NAME"
if systemctl --user is-active --quiet "$UNIT_NAME"; then
    systemctl --user restart "$UNIT_NAME"
else
    systemctl --user start "$UNIT_NAME"
fi

printf 'JupyterLab user service installed at http://%s:%s/lab\n' "$BIND" "$PORT"
printf 'Read the token from %s; it was not printed.\n' "$ENV_FILE"
