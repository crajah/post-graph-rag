#!/usr/bin/env bash
# Fetch the official Snap Research LoCoMo dataset (locomo10.json) locally.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
curl -sSL "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json" -o "$HERE/locomo10.json"
ls -lh "$HERE/locomo10.json"
