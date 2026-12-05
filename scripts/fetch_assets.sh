#!/usr/bin/env bash
# Sparse-checkout the SO-101 MJCF (Apache-2.0) from MuJoCo Menagerie into assets/.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO_DIR/assets/robotstudio_so101"
MENAGERIE_REF="${MENAGERIE_REF:-main}"

if [[ -f "$DEST/so101.xml" ]]; then
  echo "SO-101 model already present at $DEST"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone -q --depth 1 --branch "$MENAGERIE_REF" --filter=blob:none --sparse \
  https://github.com/google-deepmind/mujoco_menagerie "$TMP/menagerie"
git -C "$TMP/menagerie" sparse-checkout set robotstudio_so101
mkdir -p "$REPO_DIR/assets"
rm -rf "$DEST"
cp -r "$TMP/menagerie/robotstudio_so101" "$DEST"
echo "SO-101 model fetched to $DEST"
