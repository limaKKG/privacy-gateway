#!/bin/zsh
set -eu
cd "${0:A:h}"
build_version=$(/usr/bin/sed -n 's/^__version__ = "\([^"]*\)"/\1/p' src/privacy_gateway/__init__.py)
for bundle in "$PWD/dist/macos-v$build_version/Local Privacy.app" "$HOME/Applications/Local Privacy.app"; do
  if [[ -d "$bundle" ]]; then
    exec /usr/bin/open "$bundle"
  fi
done

if [[ ! -x .venv/bin/privacy-gateway ]]; then
  print 'Сначала установите зависимости: uv sync --extra model --extra research'
  exit 1
fi
if .venv/bin/privacy-gateway status >/dev/null 2>&1; then
  exec .venv/bin/privacy-gateway ui
fi
.venv/bin/privacy-gateway serve &
gateway_pid=$!
trap 'kill "$gateway_pid" 2>/dev/null || true' EXIT INT TERM
for attempt in {1..40}; do
  if .venv/bin/privacy-gateway status >/dev/null 2>&1; then
    .venv/bin/privacy-gateway ui
    break
  fi
  if ! kill -0 "$gateway_pid" 2>/dev/null; then
    wait "$gateway_pid"
    exit 1
  fi
  sleep 1
done
wait "$gateway_pid"
