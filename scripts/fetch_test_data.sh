#!/usr/bin/env bash
#
# Download the DDMSC dump replayed by the NONREG test into
# tests/data/lofar_hba_ic2476/, replacing any existing copy.
#
# Usage:
#   ./scripts/fetch_test_data.sh

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

TAG=nonreg-data-v2
ASSET=lofar_hba_ic2476.tar.gz
SHA256=21a559562d63f2b32c1df7ad8d020f781c63ad0ab4a02ae8e035c414487b0033

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

curl -fL --retry 3 -o "$TMP/$ASSET" "https://github.com/HugoGaquere/fast-deconv/releases/download/${TAG}/${ASSET}"
echo "${SHA256}  $TMP/$ASSET" | sha256sum -c -

mkdir -p tests/data
rm -rf tests/data/lofar_hba_ic2476
tar -xzf "$TMP/$ASSET" -C tests/data
