#!/usr/bin/env bash
# =============================================================================
# colmap_install.sh: build COLMAP 4.1 from source without CUDA, with ONNX
# (ALIKED / LightGlue), for an AMD workstation on Ubuntu 26.04.
#
#   Installs to:  ~/Applications/colmap      (binary: ~/Applications/colmap/bin/colmap)
#   Source/build: ~/Applications/src/colmap
#   Launcher:     ~/bin/colmap
#
# Usage (in your own terminal; asks for sudo once, for apt only):
#   bash tools/colmap_install.sh
#   COLMAP_VERSION=4.2.1 bash tools/colmap_install.sh     # other tag (default 4.1.1)
#
# Tested: Ubuntu 26.04.1, COLMAP 4.1.1, 2026-11-07 (feature_extractor -h lists ALIKED).
# Other systems: the script says so and asks before doing anything.
#
# Notes:
# - CUDA is off. Dense MVS (patch_match_stereo) needs CUDA and won't work;
#   the app never routes work to it.
# - ONNX: COLMAP 4.1 defaults to ONNX_ENABLED=ON + FETCH_ONNX=ON, which downloads
#   the CPU onnxruntime 1.24.4 release tarball at configure time, pinned by SHA256
#   in cmake/FindDependencies.cmake. We pass both flags explicitly and fail if
#   the configure log doesn't show onnxruntime. Needs network during configure.
# - ALIKED/LightGlue .onnx weights are downloaded by COLMAP on first use. That
#   needs DOWNLOAD_ENABLED, which COLMAP silently switches OFF if curl or
#   OpenSSL dev files are missing, so both are required below and checked.
# - Package names checked with apt-cache policy on Ubuntu 26.04.1 (2026-11-07).
#   Dropped vs. COLMAP's install docs: libboost-system-dev (gone on 26.04;
#   Boost.System is an optional, header-only component) and libqt6opengl6-dev
#   (now provided by qt6-base-dev). libmkl-full-dev is not used (AMD CPU):
#   OpenBLAS is the BLAS.
# =============================================================================
set -euo pipefail

TESTED_OS="Ubuntu 26.04"
TESTED_COLMAP="4.1.1"
COLMAP_VERSION="${COLMAP_VERSION:-4.1.1}"

# --- OS check: package names and workarounds below were verified on Ubuntu 26.04 only.
. "${OS_RELEASE:-/etc/os-release}"  # overridable for testing
if [ "${ID:-}" != "ubuntu" ] || [ "${VERSION_ID:-}" != "26.04" ]; then
    echo "This script was tested on ${TESTED_OS} with COLMAP ${TESTED_COLMAP}."
    echo "This system: ${PRETTY_NAME:-unknown}."
    echo "Package names may differ (apt-cache policy <pkg> to check); the build may fail."
    read -r -p "Continue anyway? [y/N] " reply
    case "$reply" in
        [yY]|[yY][eE][sS]) ;;
        *) echo "Stopped."; exit 1 ;;
    esac
fi
if [ "$COLMAP_VERSION" != "$TESTED_COLMAP" ]; then
    echo "Note: building COLMAP ${COLMAP_VERSION}; tested with ${TESTED_COLMAP}."
fi
SRC_DIR="$HOME/Applications/src"
INSTALL_DIR="$HOME/Applications/colmap"
LAUNCHER="$HOME/bin/colmap"
JOBS="$(nproc)"

REQUIRED_PKGS=(
    git cmake ninja-build build-essential
    libboost-program-options-dev libboost-graph-dev
    libeigen3-dev
    libopenimageio-dev openimageio-tools
    libmetis-dev
    libgoogle-glog-dev libgtest-dev libgmock-dev
    libsqlite3-dev
    libglew-dev
    qt6-base-dev libqt6openglwidgets6 qt6-svg-dev
    libcgal-dev
    libceres-dev libsuitesparse-dev libopenblas-dev
    libcurl4-openssl-dev libssl-dev
)
# Nice to have; the build works without them.
OPTIONAL_PKGS=(ccache)

# Only what isn't installed yet goes to apt, so sudo is asked for only when something is missing.
missing() { for p in "$@"; do dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || echo "$p"; done; }

echo "=== [1/6] apt dependencies (required) ==="
MISSING_REQ=($(missing "${REQUIRED_PKGS[@]}"))
if [ ${#MISSING_REQ[@]} -gt 0 ]; then
    echo "installing: ${MISSING_REQ[*]}"
    sudo apt-get update
    sudo apt-get install -y "${MISSING_REQ[@]}"
else
    echo "all installed"
fi

echo "=== [1/6] apt dependencies (optional) ==="
for p in $(missing "${OPTIONAL_PKGS[@]}"); do
    sudo apt-get install -y "$p" || echo "WARN: optional package $p not installed"
done

# Ubuntu's OpenImageIO CMake config requires the OpenCV include dir to exist
# even though COLMAP uses no OpenCV features (workaround from COLMAP's docs).
[ -d /usr/include/opencv4 ] || sudo mkdir -p /usr/include/opencv4

echo "=== [2/6] fetch COLMAP ${COLMAP_VERSION} ==="
mkdir -p "$SRC_DIR"
if [ -d "$SRC_DIR/colmap/.git" ]; then
    git -C "$SRC_DIR/colmap" fetch --depth 1 origin "refs/tags/${COLMAP_VERSION}:refs/tags/${COLMAP_VERSION}"
    git -C "$SRC_DIR/colmap" checkout --detach "${COLMAP_VERSION}"
else
    git clone --depth 1 --branch "${COLMAP_VERSION}" https://github.com/colmap/colmap.git "$SRC_DIR/colmap"
fi
cd "$SRC_DIR/colmap"
echo "commit: $(git rev-parse HEAD)"

echo "=== [3/6] configure (CUDA off, ONNX on) ==="
rm -rf build
mkdir build && cd build
cmake .. -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCUDA_ENABLED=OFF \
    -DONNX_ENABLED=ON \
    -DFETCH_ONNX=ON \
    -DDOWNLOAD_ENABLED=ON \
    -DGUI_ENABLED=ON \
    -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" 2>&1 | tee configure.log

# "if available" options can switch themselves off; fail now rather than after 30 min.
grep -q "Configuring onnxruntime" configure.log \
    || { echo "ERROR: onnxruntime was not configured (see build/configure.log)"; exit 1; }
grep -q "^ONNX_ENABLED:BOOL=ON" CMakeCache.txt \
    || { echo "ERROR: ONNX_ENABLED is not ON in CMakeCache.txt"; exit 1; }
# COLMAP turns downloads off with a plain set(), so the cache still says ON; check the log.
grep -q "Enabling download support" configure.log \
    || { echo "ERROR: download support disabled (curl/OpenSSL not found?)"; exit 1; }

echo "=== [4/6] build (-j${JOBS}); expect 15-40 min ==="
ninja -j"$JOBS"
ninja install

echo "=== [5/6] launcher: ${LAUNCHER} ==="
mkdir -p "$(dirname "$LAUNCHER")"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
# COLMAP launcher: built from source ${COLMAP_VERSION}, no CUDA, ONNX on
exec "$INSTALL_DIR/bin/colmap" "\$@"
EOF
chmod +x "$LAUNCHER"

echo "=== [6/6] verify ==="
"$LAUNCHER" help | head -3
if "$LAUNCHER" feature_extractor -h 2>&1 | grep -qi aliked; then
    echo "OK: feature_extractor lists ALIKED options"
else
    echo "ERROR: feature_extractor -h does not mention ALIKED"; exit 1
fi
echo
echo "Done. If 'colmap' isn't found, add ~/bin to PATH:  export PATH=\"\$HOME/bin:\$PATH\""
