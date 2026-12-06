#!/usr/bin/env bash
# Fetch the DFlash2 hidden-state taps patch from Preston Logan's upstream
# repository at an IMMUTABLE commit, verifying SHA-256 integrity.
#
# The upstream repository (prestonlogan/Qwen4-35B-Single-DGX-Spark) carries no
# license, so this recipe does NOT redistribute the patch. Instead we download
# it at build time from a pinned commit and verify it against the hash of the
# version actually used on DGX Spark. If the hash does not match, the build
# stops with an explicit error (integrity checks are never bypassed).
#
# Usage: fetch_dflash2_taps.sh [OUTPUT_DIR]
set -euo pipefail

COMMIT="2020f8c51f7de00775e4025660fffc49d3cfcbda"
URL="https://raw.githubusercontent.com/prestonlogan/Qwen4-35B-Single-DGX-Spark/${COMMIT}/tools/apply_dflash2_taps.py"
EXPECTED_SHA256="6ad709be41efe12aac876d7b92576bfdd0839d0f891bb69461d163dd0c85768b"

OUT_DIR="${1:-.}"
mkdir -p "${OUT_DIR}"
DEST="${OUT_DIR}/apply_dflash2_taps.py"

echo "fetch_dflash2_taps.sh: downloading pinned patch from upstream commit ${COMMIT:0:12}..."
TMP="$(mktemp)"
trap 'rm -f "${TMP}"' EXIT
if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "${TMP}" "${URL}"
elif command -v wget >/dev/null 2>&1; then
    wget -q -O "${TMP}" "${URL}"
else
    echo "fetch_dflash2_taps.sh: ERROR: neither curl nor wget available" >&2
    exit 1
fi

ACTUAL="$(sha256sum "${TMP}" | awk '{print $1}')"
if [ "${ACTUAL}" != "${EXPECTED_SHA256}" ]; then
    echo "fetch_dflash2_taps.sh: ERROR: SHA-256 mismatch." >&2
    echo "  expected: ${EXPECTED_SHA256}" >&2
    echo "  actual:   ${ACTUAL}" >&2
    echo "  The upstream file changed or the download was tampered with." >&2
    echo "  Refusing to proceed. Do NOT bypass this check." >&2
    exit 1
fi

cp "${TMP}" "${DEST}"
echo "fetch_dflash2_taps.sh: SHA-256 verified. Patch written to ${DEST}"
