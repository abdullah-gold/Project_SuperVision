#!/usr/bin/env bash
# Install/refresh the Super Vision AI systemd *user* service on this PC.
# The service runs the local HTTPS/WSS backend with SUPERVISION_HOST=0.0.0.0,
# reads secrets only from the untracked .env (mode 600), and logs to
# /mnt/supervision-ai/logs/local_server.log. Never prints the token.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNIT_SRC="$REPO_ROOT/deployment/supervision-ai.service"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT_DST="$UNIT_DIR/supervision-ai.service"
SERVICE="supervision-ai.service"
LOG_FILE="/mnt/supervision-ai/logs/local_server.log"

if [[ ! -f "$UNIT_SRC" ]]; then
  echo "Missing service template: $UNIT_SRC" >&2
  exit 1
fi
if [[ ! -x "$REPO_ROOT/.venv/bin/python" ]]; then
  echo "Missing project virtualenv Python: $REPO_ROOT/.venv/bin/python" >&2
  exit 1
fi
if [[ ! -f "$REPO_ROOT/.env" ]]; then
  echo "Missing .env in $REPO_ROOT (copy .env.example and configure it first)" >&2
  exit 1
fi
if ! command -v systemctl >/dev/null 2>&1 || ! systemctl --user show-environment >/dev/null 2>&1; then
  echo "systemd user manager is not available in this session." >&2
  exit 1
fi

mkdir -p "$UNIT_DIR" "$(dirname "$LOG_FILE")"
tmp_unit="$(mktemp)"
trap 'rm -f "$tmp_unit"' EXIT
# Replace the repository placeholder with the absolute path (unit-safe escaping).
escaped_root="$(printf '%s' "$REPO_ROOT" | sed 's/[&|]/\\&/g')"
sed "s|@REPO_ROOT@|$escaped_root|g" "$UNIT_SRC" > "$tmp_unit"
install -m 0644 "$tmp_unit" "$UNIT_DST"

systemctl --user daemon-reload
systemctl --user enable "$SERVICE" >/dev/null
if ! systemctl --user restart "$SERVICE"; then
  echo "Could not start $SERVICE. Is another server still using port 8443?" >&2
  systemctl --user status "$SERVICE" --no-pager -l >&2 || true
  exit 1
fi
for _ in $(seq 1 20); do
  if systemctl --user is-active --quiet "$SERVICE"; then
    break
  fi
  sleep 0.5
done
if ! systemctl --user is-active --quiet "$SERVICE"; then
  echo "$SERVICE did not become active." >&2
  systemctl --user status "$SERVICE" --no-pager -l >&2 || true
  exit 1
fi

echo "Installed and started $SERVICE"
echo "Unit: $UNIT_DST"
echo "Status: systemctl --user status $SERVICE"
echo "Logs:   tail -f $LOG_FILE"
