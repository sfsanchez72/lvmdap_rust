#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cargo build --locked --release
cargo test --locked --release
ref="${1:-tests/reference}"
# The bit-for-bit references were made on AVX2 CPUs. On AVX-512 CPUs OpenBLAS and NumPy choose other kernels, whose
# summation order differs, so a check can fail by rounding. The failure is kept (no tolerance is changed); only the
# reason is printed. See "How the port is compared with Python" in README.md.
cpu_note() {
    if grep -qw avx512f /proc/cpuinfo 2>/dev/null; then
        cat >&2 <<'EOF'

verify.sh: this CPU has AVX-512. The references were made on AVX2 CPUs, and OpenBLAS and NumPy use other kernels
here, with a different summation order, so the bit-for-bit checks can differ by rounding (for example chi2
1.8931777660978477 against 1.8931777660994933). This does not show a different algorithm. To reproduce the
references exactly, run verify.sh on an AVX2 machine. See "How the port is compared with Python" in README.md.
EOF
    fi
}
for check in tests/check_reference.py tests/check_stellar.py; do
    python3 -W ignore::SyntaxWarning "$check" "$ref" || { status=$?; cpu_note; exit "$status"; }
done
