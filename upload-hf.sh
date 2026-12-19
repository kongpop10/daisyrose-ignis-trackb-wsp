#!/usr/bin/env bash
# Publish this repo tree to Hugging Face as a model repo.
# Usage:
#   ./upload-hf.sh                 # create/update Kongpop10/DaisyRose-27B-Heretic-v2-TrackB-ThinkLoRA-Ignis
#   HF_REPO=Kongpop10/other ./upload-hf.sh
#   DRY_RUN=1 ./upload-hf.sh       # print commands only
set -euo pipefail
cd "$(dirname "$0")"

REPO="${HF_REPO:-Kongpop10/DaisyRose-27B-Heretic-v2-TrackB-ThinkLoRA-Ignis}"
[ "${DRY_RUN:-0}" = "1" ] && DRY=echo || DRY=""

$DRY hf repo create "$REPO" --repo-type model --exist_ok
# Upload the whole tree except git metadata. README.md carries the HF frontmatter;
# no second copy of the artifacts is kept, so GitHub and HF never drift.
$DRY hf upload "$REPO" . . --exclude "*.lock" --exclude ".git/*"
echo "Uploaded to https://huggingface.co/$REPO"
echo "Verify: sha256sum -c SHA256SUMS"
