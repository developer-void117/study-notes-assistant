#!/usr/bin/env sh
# Audit pinned dependencies (CI + `make audit`). Fails on any vulnerability not in .pip-audit-ignore.
set -eu
PIP_AUDIT="${PIP_AUDIT:-pip-audit}"
IGNORES=$(grep -v '^#' .pip-audit-ignore | awk 'NF {printf "--ignore-vuln %s ", $1}')
# shellcheck disable=SC2086
"$PIP_AUDIT" -r requirements.txt --no-deps --disable-pip --progress-spinner off $IGNORES
