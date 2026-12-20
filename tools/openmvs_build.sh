#!/usr/bin/env bash
# Build OpenMVS for turntable2mesh (docs/INSTALL.md 3b): CPU only, no CUDA, no viewer.
#
#   Source:  ~/Applications/openMVS/src     (upstream v2.4.0 plus the local commits below)
#   Install: ~/Applications/openMVS/install (programs in install/bin/OpenMVS, where
#            turntable2mesh looks when [binaries] openmvs_dir is unset)
#
# On top of upstream v2.4.0, as commits (the archival master lists them):
#   1. revert of upstream b9f03be (its image sampler makes seam levelling write black textures);
#   2. patches/openmvs/ubuntu-26.04-build.patch: three build edits for Ubuntu 26.04's libraries;
#   3. patches/openmvs/fusion-memory.patch: densify no longer crashes in fusion on large sets;
#   4. patches/openmvs/on-demand-images.patch: TextureMesh at full resolution in far less RAM
#      (OPENMVS_ON_DEMAND=0 leaves it out).
# OpenMVS and these patches are AGPL-3.0 (patches/openmvs/README.md). Re-running rebuilds from scratch.
#
# Usage: bash tools/openmvs_build.sh   (asks for sudo only if build packages are missing)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${OPENMVS_PREFIX:-$HOME/Applications/openMVS}"
ON_DEMAND="${OPENMVS_ON_DEMAND:-1}"
JOBS="${JOBS:-$(nproc)}"
REVERT=b9f03bedd697de4c491bf3f6d8975f0e2dd2b3c4

PKGS=(git cmake ninja-build g++ libeigen3-dev libboost-iostreams-dev libboost-program-options-dev
      libboost-serialization-dev libopencv-dev libcgal-dev libnanoflann-dev libgmp-dev libmpfr-dev
      libpng-dev libtiff-dev libjpeg-dev zlib1g-dev)
MISSING=()
for p in "${PKGS[@]}"; do
    dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || MISSING+=("$p")
done
if [ ${#MISSING[@]} -gt 0 ]; then
    echo "=== installing build packages: ${MISSING[*]} ==="
    sudo apt-get update && sudo apt-get install -y "${MISSING[@]}"
fi

mkdir -p "$PREFIX" && cd "$PREFIX"
echo "=== sources ==="
[ -d src/.git ] || git clone https://github.com/cdcseacave/openMVS.git src   # full clone: the revert needs history
[ -d vcglib/.git ] || git clone --branch 2025.07 --depth 1 https://github.com/cnr-isti-vclab/vcglib.git vcglib

cd src
G=(git -c user.name=turntable2mesh -c user.email=build@localhost)
"${G[@]}" checkout -q -f -B turntable2mesh v2.4.0
"${G[@]}" revert --no-commit "$REVERT" || true          # two viewer files conflict: keep v2.4.0's
git checkout HEAD -- apps/Viewer/UI.cpp apps/Viewer/Window.cpp
"${G[@]}" commit -q -am "Revert \"viewer: improve file type associations\" (sampler; turntable2mesh)"
git apply "$REPO/patches/openmvs/ubuntu-26.04-build.patch"
"${G[@]}" commit -q -am "build: Ubuntu 26.04 edits (turntable2mesh patch)"
git apply "$REPO/patches/openmvs/fusion-memory.patch"
"${G[@]}" commit -q -am "MVS/Common: depth-map fusion under memory pressure (turntable2mesh patch)"
if [ "$ON_DEMAND" = 1 ]; then
    git apply "$REPO/patches/openmvs/on-demand-images.patch"
    "${G[@]}" commit -q -am "TextureMesh: --on-demand-images (turntable2mesh patch)"
fi
git log --oneline -5

echo "=== build ($JOBS jobs) ==="
cd "$PREFIX" && rm -rf build && mkdir build && cd build
env -u VCPKG_ROOT cmake ../src -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DVCG_ROOT="$PREFIX/vcglib" -DOpenMVS_USE_CUDA=OFF -DOpenMVS_USE_PYTHON=OFF \
    -DOpenMVS_USE_BREAKPAD=OFF -DOpenMVS_BUILD_VIEWER=OFF -DOpenMVS_ENABLE_TESTS=OFF \
    -DCMAKE_INSTALL_PREFIX="$PREFIX/install" > "$PREFIX/cmake.log"
ninja -j "$JOBS" > "$PREFIX/ninja.log" && ninja install > "$PREFIX/install.log"
# (read the help into a variable: piping into grep -m1 would end the program early, and
# pipefail would turn that SIGPIPE into a failure)
HELP="$("$PREFIX/install/bin/OpenMVS/DensifyPointCloud" --help 2>&1 || true)"
grep -m1 "OpenMVS" <<<"$HELP"
echo "OpenMVS installed in $PREFIX/install/bin/OpenMVS"
