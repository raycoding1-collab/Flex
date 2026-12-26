#!/usr/bin/env bash
# Prepares a fresh Ubuntu runner: Blender, its headless libs, and numeric packages in Blender's own Python.
set -euo pipefail
VER=5.1.2; DIR="${BLENDER_DIR:-$HOME/blender}"; PY="$DIR/5.1/python/bin/python3.13"
if [ ! -f "$DIR/.ready" ]; then
  mkdir -p "$DIR"
  curl -fsSL --retry 5 "https://download.blender.org/release/Blender5.1/blender-$VER-linux-x64.tar.xz" | tar xJ -C "$DIR" --strip-components=1
  "$PY" -m pip install -q --disable-pip-version-check numba==0.68.1 scipy scikit-image opencv-python-headless OpenEXR pillow
  touch "$DIR/.ready"
fi
sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1 >/dev/null
"$DIR/blender" --version | head -1
