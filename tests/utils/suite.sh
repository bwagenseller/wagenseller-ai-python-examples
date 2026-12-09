#!/usr/bin/env bash
#
# utils: the stand-alone utility scripts (scripts/utils/).
# The directory encryption check needs the 'cryptography' package, so it runs in media_python.

source "$(dirname "$0")/../testlib/suite_lib.sh"
cd "$(dirname "$0")" || exit 1

MEDIA_PY="$(need_python media_python)"
if [ -z "$MEDIA_PY" ]; then
    skip "directory encryption" "media_python is not set or not executable"
    finish
fi

run "directory encryption: round trip, symlinks never followed, refusals change nothing" \
    env PYTHONPATH="$SRC" "$MEDIA_PY" check_dir_encryption.py

finish
