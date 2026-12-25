#!/usr/bin/env sh
# Audit pinned dependencies (CI + `make audit`). Fails on any vulnerability not in .pip-audit-ignore.
set -eu
PIP_AUDIT="${PIP_AUDIT:-pip-audit}"
IGNORES=$(grep -v '^#' .pip-audit-ignore | awk 'NF {printf "--ignore-vuln %s ", $1}')
# shellcheck disable=SC2086
"$PIP_AUDIT" -r requirements.txt --no-deps --disable-pip --progress-spinner off $IGNORES
# torch is pinned as the CPU build (2.x.y+cpu), which PyPI's advisory lookup skips.
# Its source is identical to the upstream release, so audit that version explicitly.
TORCH=$(grep -E '^torch==[0-9.]+\+cpu' requirements.txt | head -1 | sed -E 's/^torch==([0-9.]+)\+cpu.*/\1/')
TMP=$(mktemp)
echo "torch==${TORCH}" > "$TMP"
"$PIP_AUDIT" -r "$TMP" --no-deps --disable-pip --progress-spinner off
rm -f "$TMP"
