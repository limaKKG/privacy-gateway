#!/bin/zsh
set -eu
cd "${0:A:h}"
if (( $# == 0 )); then
  build_version=$(/usr/bin/sed -n 's/^__version__ = "\([^"]*\)"/\1/p' src/privacy_gateway/__init__.py)
  for bundle in "$HOME/Applications/Local Privacy.app" "$PWD/dist/macos-v$build_version/Local Privacy.app" "/Applications/Local Privacy.app"; do
    if [[ -d "$bundle" ]] && [[ "$(/usr/bin/plutil -extract CFBundleShortVersionString raw -o - "$bundle/Contents/Info.plist" 2>/dev/null)" == "$build_version" ]]; then
      exec /usr/bin/open "$bundle"
    fi
  done
elif [[ "$1" != --source ]] || (( $# > 2 )); then
  print 'Для запуска приложения выполните ./start.command'
  print 'Из исходников доступны ./start.command --source start|status|stop|restart'
  exit 2
fi
if [[ ! -x .venv/bin/privacy-gateway ]]; then
  print 'Сначала установите зависимости командой uv sync --frozen --extra model --python 3.12'
  exit 1
fi
exec .venv/bin/python -I -B -m privacy_gateway.desktop --source "${2:-start}"
