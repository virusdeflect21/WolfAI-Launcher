#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname -- "$here")"
cache="${WOLFAI_BACKEND_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/wolfai-launcher-v1}"
mkdir -p -- "$cache"
case "${1:-}" in
 setup)
  for dep in git cmake c++ python3 flock; do command -v "$dep" >/dev/null || { echo "Missing $dep. See README system requirements." >&2; exit 2; }; done
  exec 9>"$cache/setup.lock"; flock 9
  if ! test -x "$cache/engine/build/AutoWolf"; then
    rev=e8dc1e9593b3becce2b87964dede5876ee2d0a2f
    tmp="$(mktemp -d "$cache/build.XXXXXXXX")"; trap 'rm -rf -- "$tmp"' EXIT
    git init -q "$tmp/engine"
    git -C "$tmp/engine" remote add origin https://github.com/ioan-chera/AutoWolf.git
    git -C "$tmp/engine" fetch -q --depth=1 origin "$rev"
    git -C "$tmp/engine" checkout -q --detach FETCH_HEAD
    test "$(git -C "$tmp/engine" rev-parse HEAD)" = "$rev"
    git -C "$tmp/engine" apply "$here/autowolf-interactive.patch" "$here/nav-video.patch"
    cmake -S "$tmp/engine" -B "$tmp/engine/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$tmp/engine/build" --parallel 4
    # Keep the build tree at its original path; SDL shared dependencies are linked there.
    ln -sfn "$tmp/engine" "$cache/engine"
    trap - EXIT
  fi
  if ! test -x "$cache/venv/bin/python"; then python3 -m venv "$cache/venv"; fi
  "$cache/venv/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  "$cache/venv/bin/python" -m pip install numpy safetensors pygame
  "$cache/venv/bin/python" -c 'import numpy, torch, safetensors, pygame'
  (cd "$root/model"; sha256sum -c SHA256SUMS)
  echo 'Backend and bundled model are ready.'
  ;;
 start|benchmark)
  action="$1"; shift
  engine="${WOLFAI_ENGINE:-$cache/engine/build/AutoWolf}"
  py="${WOLFAI_PYTHON:-$cache/venv/bin/python}"
  if [[ ! -x "$engine" || ! -x "$py" ]]; then echo "Install the backend in the launcher first." >&2; exit 2; fi
  exec "$py" -u "$here/runner.py" "$action" --engine "$engine" "$@"
  ;;
 stop)
  shift; exec python3 "$here/runner.py" stop "$@"
  ;;
 *) echo 'Usage: backend.sh setup|start|benchmark|stop' >&2; exit 2 ;;
esac
