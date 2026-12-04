#!/bin/bash
# Installs the code of the paper. One command, safe to run twice:
#     bash scripts/install.sh
# 1. Gets holosoma at the pinned commit of its main line (the submodule thirdparty/holosoma).
#    A copy without the submodule entry (for example a downloaded archive) fetches that commit directly from HOLOSOMA_URL.
# 2. Copies the files of overlay/holosoma over it.
# 3. Installs the Python packages of the paper's runs, holosoma and our package forget_me_not into .venv (Linux, NVIDIA GPUs, uv).
# 4. Applies patches/mujoco_warp-3.12.0-stable-affine.patch to every installed copy of MuJoCo Warp.
# 5. Checks that every overlay file equals its copy in thirdparty/holosoma by hash and that MuJoCo Warp holds the patch.
# The exit code is 0 only when the check passes.
# SKIP_PACKAGES=1 leaves step 3 out and works with the active Python environment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOLOSOMA="$ROOT/thirdparty/holosoma"
OVERLAY="$ROOT/overlay/holosoma"
MUJOCO_WARP_PATCH="$ROOT/patches/mujoco_warp-3.12.0-stable-affine.patch"
HOLOSOMA_URL="https://github.com/amazon-far/holosoma.git"
HOLOSOMA_COMMIT="bccd4d7451640a2800ddc77e469d911a84f91994"

fail() {
  echo "install failed: $1" >&2
  exit 1
}

echo "1/5 holosoma at commit ${HOLOSOMA_COMMIT:0:9}"
if [ ! -e "$HOLOSOMA/.git" ]; then
  if git -C "$ROOT" ls-files --stage -- thirdparty/holosoma 2> /dev/null | grep -q "^160000 "; then
    git -C "$ROOT" submodule update --init thirdparty/holosoma
  else
    # This copy holds no submodule entry, so the pinned commit is fetched directly.
    [ -z "$(ls -A "$HOLOSOMA" 2> /dev/null)" ] || fail "thirdparty/holosoma is not empty and holds no git checkout"
    mkdir -p "$ROOT/thirdparty"
    fetched="$(mktemp -d "$ROOT/thirdparty/holosoma_fetch.XXXXXX")"
    git init -q "$fetched"
    git -C "$fetched" remote add origin "$HOLOSOMA_URL"
    git -C "$fetched" fetch -q --depth 1 origin "$HOLOSOMA_COMMIT" || fail "commit $HOLOSOMA_COMMIT could not be fetched from $HOLOSOMA_URL"
    git -C "$fetched" checkout -q --detach FETCH_HEAD
    [ ! -d "$HOLOSOMA" ] || rmdir "$HOLOSOMA"
    mv "$fetched" "$HOLOSOMA"
  fi
fi
[ -e "$HOLOSOMA/.git" ] || fail "thirdparty/holosoma holds no checkout"
[ "$(git -C "$HOLOSOMA" rev-parse HEAD)" = "$HOLOSOMA_COMMIT" ] || fail "thirdparty/holosoma is not at commit $HOLOSOMA_COMMIT"

echo "2/5 overlay"
cp -R "$OVERLAY/." "$HOLOSOMA/"

if [ "${SKIP_PACKAGES:-0}" = "1" ]; then
  echo "3/5 Python packages: skipped (SKIP_PACKAGES=1)"
else
  echo "3/5 Python packages in .venv"
  command -v uv > /dev/null || fail "uv is not installed (https://docs.astral.sh/uv/)"
  [ -d "$ROOT/.venv" ] || uv venv --python 3.11 "$ROOT/.venv"
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
  uv pip install "torch==2.11.0"
  uv pip install "mujoco==3.12.0" "mujoco-warp[cuda]==3.12.0" "warp-lang==1.16.0" mujoco-python-viewer
  uv pip install -e "$HOLOSOMA/src/holosoma[jax-cuda]"
  uv pip install -e "$ROOT"
  uv pip install "mujoco-mjx==3.12.0" "mujoco==3.12.0" "jax==0.7.2"
  uv pip install "tensordict==0.14.1"
fi

echo "4/5 MuJoCo Warp patch"
command -v python > /dev/null || fail "no python in the active environment"
# MuJoCo MJX carries its own copy of MuJoCo Warp, and the JAX environment steps through that copy.
find_mujoco_warp() {
  python - <<'PY'
import importlib.util
import os

folders = []
spec = importlib.util.find_spec("mujoco_warp")
if spec is not None and spec.submodule_search_locations:
    folders.append(list(spec.submodule_search_locations)[0])
spec = importlib.util.find_spec("mujoco")
if spec is not None and spec.submodule_search_locations:
    folders.append(os.path.join(list(spec.submodule_search_locations)[0], "mjx", "third_party", "mujoco_warp"))
print("\n".join(folder for folder in folders if os.path.isfile(os.path.join(folder, "_src", "collision_gjk.py"))))
PY
}
holds_patch() {
  patch --dry-run -R -f -s -p1 -d "$1" < "$MUJOCO_WARP_PATCH" > /dev/null 2>&1
}
mujoco_warp_folders="$(find_mujoco_warp)"
[ -n "$mujoco_warp_folders" ] || fail "MuJoCo Warp is not installed in the active Python environment"
while IFS= read -r folder; do
  if holds_patch "$folder"; then
    echo "  already patched: $folder"
  else
    patch --dry-run -f -s -p1 -d "$folder" < "$MUJOCO_WARP_PATCH" > /dev/null 2>&1 || fail "the patch does not fit $folder"
    patch -f -s -p1 -d "$folder" < "$MUJOCO_WARP_PATCH"
    echo "  patched: $folder"
  fi
done <<< "$mujoco_warp_folders"

echo "5/5 check"
hash_tool="sha256sum"
command -v sha256sum > /dev/null || hash_tool="shasum -a 256"
overlay_files="$(cd "$OVERLAY" && find . -type f | LC_ALL=C sort)"
overlay_hashes="$(cd "$OVERLAY" && echo "$overlay_files" | tr '\n' '\0' | xargs -0 $hash_tool)"
holosoma_hashes="$(cd "$HOLOSOMA" && echo "$overlay_files" | tr '\n' '\0' | xargs -0 $hash_tool 2>&1 || true)"
[ "$overlay_hashes" = "$holosoma_hashes" ] || fail "an overlay file differs from its copy in thirdparty/holosoma"
while IFS= read -r folder; do
  holds_patch "$folder" || fail "MuJoCo Warp in $folder does not hold the patch"
done <<< "$mujoco_warp_folders"
overlay_count="$(echo "$overlay_files" | wc -l | tr -d ' ')"
patched_count="$(echo "$mujoco_warp_folders" | wc -l | tr -d ' ')"
echo "install check passed: $overlay_count overlay files equal by hash, $patched_count copies of MuJoCo Warp patched"
