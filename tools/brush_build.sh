#!/usr/bin/env bash
# =============================================================================
# brush_build.sh: build Brush 0.3.0 with this repo's random-background patch
# (patches/brush/randbg.patch), user-level, no sudo.
#
#   Source:   ~/Applications/brush-randbg/src   (git clone at the upstream commit)
#   Binary:   ~/Applications/brush-randbg/app/brush_app
#   Record:   ~/Applications/brush-randbg/app/brush_build.json
#             (upstream commit, patch sha256, rustc, the binary's sha256; the splat
#             stage reads it to say which Brush ran)
#
# Usage:
#   bash tools/brush_build.sh
#   BRUSH_PREFIX=~/somewhere/else bash tools/brush_build.sh
#
# Needs: git, a C toolchain (build-essential), Rust from rustup
# (https://rustup.rs, user-level: `sh rustup-init.sh -y --no-modify-path`).
# turntable2mesh finds the binary at the default place without any config. Only with
# BRUSH_PREFIX set does the config need [binaries] brush = ".../app/brush_app".
# The stock Brush release keeps working; the stage records which one ran.
#
# Tested: Ubuntu 26.04.1, rustc 1.100.0, 2026-11-23 (about 2 min on 32 threads).
# Brush is Apache-2.0 (see patches/brush/README.md).
# =============================================================================
set -euo pipefail

COMMIT=3edecbb2fe79d3e2c87eeab85b15e0b1dd10d486   # upstream tag v0.3.0
REPO=https://github.com/ArthurBrussee/brush.git
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PATCH=$HERE/patches/brush/randbg.patch
PREFIX=${BRUSH_PREFIX:-$HOME/Applications/brush-randbg}
CARGO=${CARGO:-$(command -v cargo || echo "$HOME/.cargo/bin/cargo")}
RUSTC=${RUSTC:-$(command -v rustc || echo "$HOME/.cargo/bin/rustc")}

[ -x "$CARGO" ] || { echo "cargo not found: install Rust with rustup first" >&2; exit 1; }
[ -f "$PATCH" ] || { echo "patch not found: $PATCH" >&2; exit 1; }

mkdir -p "$PREFIX"
if [ ! -d "$PREFIX/src/.git" ]; then
  git clone --quiet "$REPO" "$PREFIX/src"
fi
cd "$PREFIX/src"
git fetch --quiet origin "$COMMIT" 2>/dev/null || true
git checkout --quiet --force "$COMMIT"
git clean --quiet -fdx -e target
git apply --whitespace=nowarn "$PATCH"
echo "source: $COMMIT + $(basename "$PATCH")"

PATH=$(dirname "$CARGO"):$PATH "$CARGO" build --profile dist -p brush-app --bin brush_app

mkdir -p "$PREFIX/app"
install -m 755 target/dist/brush_app "$PREFIX/app/brush_app"
BIN_SHA=$(sha256sum "$PREFIX/app/brush_app" | cut -d' ' -f1)
PATCH_SHA=$(sha256sum "$PATCH" | cut -d' ' -f1)
RUSTC_V=$("$RUSTC" --version)
cat > "$PREFIX/app/brush_build.json" <<EOF
{
  "upstream": "$REPO",
  "commit": "$COMMIT",
  "patch": "randbg",
  "patch_sha256": "$PATCH_SHA",
  "rustc": "$RUSTC_V",
  "profile": "dist",
  "binary_sha256": "$BIN_SHA"
}
EOF
echo "built: $PREFIX/app/brush_app"
if [ "$PREFIX/app/brush_app" -ef "$HOME/Applications/brush-randbg/app/brush_app" ]; then
  echo "turntable2mesh finds it here: no config needed (unless [binaries] brush names another)"
else
  echo "set in the config: [binaries] brush = \"$PREFIX/app/brush_app\""
fi
