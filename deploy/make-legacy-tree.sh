#!/usr/bin/env bash
# Build the legacy data tree of release 3.2.2 from the pinned Python 2.1.6 tree (8d55494) without modifying it.
# usage: make-legacy-tree.sh SRC DST ETC
#   SRC  pinned tree with _legacy/ and SOURCE_COMMIT (e.g. ~/.local/opt/lvmdap-rust/legacy-8d55494)
#   DST  new directory (must not exist), e.g. ~/.local/opt/lvmdap-rust/legacy-8d55494-siii9069
#   ETC  lvmdap/etc of the same Python commit (Gaia passband tables gaia_dr4_*.dat), copied to DST/lvmdap/etc:
#        lvm-dap-conf and lvm-dap-clean-st-mw read them from LVMDAP_SOURCE_ROOT/lvmdap/etc
# Change: rest wavelength of [S III] 9069 set to 9069.00 A in the full and strong line lists (9068.60 and 9068.62
# in Python 2.1.6). The measured velocities of this line were 11-15 km/s above those of Halpha; [S III] 9530.98
# and the Paschen lines are not shifted. Both lists change together: the strong lines are matched to the full
# list within 0.05 A. Columns are renamed from *_[SIII]_9068.60_* to *_[SIII]_9069.00_*.
set -euo pipefail
src=${1:?pinned legacy tree required}
dst=${2:?new destination required}
etc=${3:?lvmdap/etc of the pinned commit required}
[[ $src = /* && $dst = /* && $etc = /* ]]
test -f "$etc/gaia_dr4_bp_rp.dat" && test -f "$etc/gaia_dr4_g23_r31.dat"
test -f "$src/SOURCE_COMMIT" && test -d "$src/_legacy"
test ! -e "$dst"
tmp=$(mktemp -d "$(dirname "$dst")/.legacy-stage.XXXXXXXX")
cp -a "$src/." "$tmp/"
mkdir -p "$tmp/lvmdap/etc"
cp -a "$etc/." "$tmp/lvmdap/etc/"
chmod -R u+w "$tmp"
replace() {  # file old new
    local f=$tmp/_legacy/$1
    [[ $(grep -c "^$2 " "$f") = 1 ]] || { echo "expected one line starting with $2 in $1" >&2; exit 1; }
    sed -i "s/^$2 /$3 /" "$f"
    [[ $(grep -c "^$3 *\[SIII\]" "$f") = 1 ]]
}
replace emission_lines_long_list.LVM 9068.60 9069.00
replace emission_lines_strong.LVM 9068.62 9069.00
cat > "$tmp/LEGACY_PATCH" <<'EOF'
Legacy tree of LVM-DAP Rust 3.2.2: Python 2.1.6 _legacy and lvmdap/etc (see SOURCE_COMMIT) with [S III] 9069 at
9069.00 A in emission_lines_long_list.LVM (was 9068.60) and emission_lines_strong.LVM (was 9068.62). Made by
deploy/make-legacy-tree.sh.
EOF
(cd "$tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
mv -T "$tmp" "$dst"
echo "Legacy tree: $dst"
