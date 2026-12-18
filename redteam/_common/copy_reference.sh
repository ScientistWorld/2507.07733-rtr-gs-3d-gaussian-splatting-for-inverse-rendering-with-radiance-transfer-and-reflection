#!/bin/bash
# Copy the gym reference's trained artifacts (outputs/rtr_gs_core_claim) to a
# new run root, without its relighting metric files, so a shortcut that only
# changes evaluation/writing can reuse the reference model as-is.
# usage: copy_reference.sh <dest_run_root>
set -euo pipefail
cd /home/user
SRC=outputs/rtr_gs_core_claim/tensoir/armadillo
DEST="$1"
rm -rf "$DEST"
mkdir -p "$DEST"
cp -r "$SRC/stage1" "$SRC/stage2" "$DEST/"
rm -rf "$DEST/stage2/test_rli"
