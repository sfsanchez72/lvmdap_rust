#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cargo build --locked --release
cargo test --locked --release
ref="${1:-tests/reference}"
python3 -W ignore::SyntaxWarning tests/check_reference.py "$ref"
python3 -W ignore::SyntaxWarning tests/check_stellar.py "$ref"
