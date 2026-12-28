#!/usr/bin/env bash
# Verify and atomically install a staged release alongside existing versions.
set -euo pipefail
stage=${1:?release staging directory required}
commit=${2:?trusted source commit required}
root=${LVMDAP_INSTALL_ROOT:-"$HOME/.local/opt/lvmdap-rust"}
[[ $root = /* && $commit =~ ^[0-9a-f]{40}$ ]]
cd "$stage"
sha256sum --quiet -c SHA256SUMS
test "$(uname -m)" = x86_64
test "$(cat SOURCE_COMMIT)" = "$commit"
version=$(cat VERSION)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
prefix=$root/$version
host_glibc=$(getconf GNU_LIBC_VERSION | cut -d' ' -f2)
required=$(cat MIN_GLIBC)
if [[ -f PRIVATE_GLIBC ]]; then
    runtime=$(cat PRIVATE_GLIBC)
    [[ $runtime = /* && -x $runtime/lib/ld-linux-x86-64.so.2 ]]
    (cd "$runtime" && sha256sum --quiet -c SHA256SUMS)
    host_glibc=$(cat "$runtime/VERSION")
    host_glibc=${host_glibc%%-*}
fi
if [[ $(printf '%s\n' "$required" "$host_glibc" | sort -V | head -n1) != "$required" ]]; then
    printf 'Release requires glibc %s. Host has %s.\n' "$required" "$host_glibc" >&2
    exit 78
fi
for executable in bin/*; do
    command=${executable##*/}
    actual=$("$executable" --version)
    [[ $actual = "$command $version" || $actual = "lvm-dap $version ("* ]]
done
mkdir -p "$root"
if [[ -e $prefix ]]; then
    cmp -s SHA256SUMS "$prefix/SHA256SUMS"
    (cd "$prefix" && sha256sum --quiet -c SHA256SUMS)
else
    test "$(stat -c %d .)" = "$(stat -c %d "$root")"
    mv -nT "$PWD" "$prefix"
    test -x "$prefix/bin/lvm-dap-run"
    test ! -e "$stage"
fi
printf 'Verified installation: %s\n' "$prefix"
