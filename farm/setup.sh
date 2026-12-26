#!/usr/bin/env bash
# Prepares a fresh Ubuntu runner: Blender + the few shared libs it needs headless.
set -euo pipefail
VER=5.1.2
DIR="${BLENDER_DIR:-$HOME/blender}"
if [ ! -x "$DIR/blender" ]; then
  mkdir -p "$DIR"
  curl -fsSL --retry 5 "https://download.blender.org/release/Blender5.1/blender-$VER-linux-x64.tar.xz" | tar xJ -C "$DIR" --strip-components=1
fi
sudo apt-get update -qq
sudo apt-get install -y -qq --no-install-recommends libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1 >/dev/null
"$DIR/blender" --version | head -1
