#!/usr/bin/env bash
# Fetch, patch and build Pangolin and ORB-SLAM3 at pinned commits.
#   scripts/setup_dependencies.sh [target folder, default third_party/]
# JOBS sets the number of parallel compile jobs (default 3; ORB-SLAM3 needs over 1 GB
# of free RAM per job).
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "${1:-$root/third_party}"
dest=$(cd "${1:-$root/third_party}" && pwd)
jobs=${JOBS:-3}

ORB_URL=https://github.com/UZ-SLAMLab/ORB_SLAM3.git
ORB_COMMIT=4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4
# v0.6 is the last release that needs GLEW only, which Ubuntu 22.04 provides
PANGOLIN_URL=https://github.com/stevenlovegrove/Pangolin.git
PANGOLIN_COMMIT=dd801d244db3a8e27b7fe8020cd751404aa818fd

die() { echo "error: $*" >&2; exit 1; }

missing=()
for pkg in git cmake g++ libopencv-dev libeigen3-dev libboost-serialization-dev \
           libssl-dev libglew-dev libgl1-mesa-dev; do
  dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q 'ok installed' || missing+=("$pkg")
done
((${#missing[@]} == 0)) || die "missing packages, install with: sudo apt install ${missing[*]}"

# fetch <folder> <url> <commit>
fetch() {
  local dir=$dest/$1
  if [[ ! -d $dir/.git ]]; then
    mkdir -p "$dir"
    git -C "$dir" init -q
    git -C "$dir" remote add origin "$2"
  fi
  if [[ $(git -C "$dir" rev-parse -q --verify HEAD || true) != "$3" ]]; then
    echo "== fetching $1 at $3"
    git -C "$dir" fetch -q --depth 1 origin "$3"
    git -C "$dir" checkout -q --detach "$3"
  fi
}

# Apply a patch once. Never discards edits: an unexpected tree is an error.
apply_patch() {
  local dir=$dest/$1 patch=$root/patches/$2
  if git -C "$dir" diff --quiet; then
    echo "== applying $2"
    git -C "$dir" apply "$patch"
  elif ! git -C "$dir" diff | cmp -s - "$patch"; then
    die "$dir differs from the pinned commit plus $2. Save your changes, delete that folder and run again."
  fi
}

fetch Pangolin "$PANGOLIN_URL" "$PANGOLIN_COMMIT"
fetch ORB_SLAM3 "$ORB_URL" "$ORB_COMMIT"
apply_patch ORB_SLAM3 orbslam3-headless.patch

echo "== building Pangolin"
cmake -S "$dest/Pangolin" -B "$dest/Pangolin/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$dest/install" -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON \
  -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_TOOLS=OFF \
  -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PANGOLIN_FFMPEG=OFF
cmake --build "$dest/Pangolin/build" -j "$jobs"
cmake --install "$dest/Pangolin/build" >/dev/null

echo "== building ORB-SLAM3"
orb=$dest/ORB_SLAM3
cmake -S "$orb/Thirdparty/DBoW2" -B "$orb/Thirdparty/DBoW2/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$orb/Thirdparty/DBoW2/build" -j "$jobs"
cmake -S "$orb" -B "$orb/build" -DCMAKE_BUILD_TYPE=Release \
  -DPangolin_DIR="$dest/install/lib/cmake/Pangolin" -DORB_SLAM3_BUILD_EXAMPLES=OFF
cmake --build "$orb/build" -j "$jobs"

[[ -f $orb/Vocabulary/ORBvoc.txt ]] || tar -xf "$orb/Vocabulary/ORBvoc.txt.tar.gz" -C "$orb/Vocabulary"
echo "== done: $dest"
