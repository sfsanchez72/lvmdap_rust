#!/usr/bin/env bash
# Package verified release binaries. Run from the exact source revision.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?new absolute staging directory required}
commit=${2:?verified source commit required}
build=${3:-$PWD/target/release}
runtime=${4:-}
[[ $out = /* && ! -e $out && $build = /* ]]
[[ $commit =~ ^[0-9a-f]{40}$ && $(git rev-parse HEAD) = "$commit" ]]
git diff --quiet "$commit" -- Cargo.toml Cargo.lock build.rs src
version=$(sed -n 's/^version = "\([0-9]*\.[0-9]*\.[0-9]*\)"$/\1/p' Cargo.toml)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
commands=(lvm-dap-conf lvm-dap-run lvm-dap-clean-st-mw lvm-dap-yaml-set-z
    lvm-dap-pointing-type lvm-dap-sim lvm-dap-3dcube-gen lvm-dap-bin-frame)
lib="$HOME/sda2/code/python/lvmdap_rust_env/py312/lib/python3.12/site-packages"
if [[ -n $runtime ]]; then
    [[ $runtime = /* && $runtime != *[[:cntrl:]]* ]]
    command -v patchelf >/dev/null
fi
mkdir -p "$out"/{bin,lib,libexec}
cp -L "$lib"/numpy.libs/{libscipy_openblas64_*,libgfortran*,libquadmath*}.so* "$out/lib/"
cp -L "$lib"/scipy.libs/libscipy_openblas-*.so* "$out/lib/"
cp -L vendor/qhull-8.0.2/lib/libqhull_r.so.8.0 "$out/lib/"
for command in "${commands[@]}"; do
    cp "$build/$command" "$out/libexec/"
    if [[ -n $runtime ]]; then
        patchelf --set-interpreter "$runtime/lib/ld-linux-x86-64.so.2" \
            --force-rpath --set-rpath "$runtime/lib:"'$ORIGIN/../lib' "$out/libexec/$command"
        test "$(patchelf --print-interpreter "$out/libexec/$command")" = "$runtime/lib/ld-linux-x86-64.so.2"
    fi
    cat >"$out/bin/$command" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
export PATH="$root/bin:$PATH"
export LD_LIBRARY_PATH="$root/lib"
exec "$root/libexec/${0##*/}" "$@"
SH
    chmod +x "$out/bin/$command"
done
printf '%s\n' "$commit" >"$out/SOURCE_COMMIT"
printf '%s\n' "$version" >"$out/VERSION"
cp deploy/install-release.sh "$out/"
# Production configuration: the 2.1.6 general template with the 3.1.0 renderer key (plot_backend).
mkdir "$out/share"
cp deploy/lvm-dap_SN5_general_3.1.0.yaml "$out/share/"
(
    cd "$out"
    readelf --version-info libexec/* lib/* |
        awk '/Name: GLIBC_[0-9]/{for(i=1;i<=NF;i++)if($i~/^GLIBC_[0-9]/){sub(/^GLIBC_/,"",$i);print $i}}' |
        sort -Vu | tail -n1 > MIN_GLIBC
    test -s MIN_GLIBC
    metadata=(MIN_GLIBC SOURCE_COMMIT VERSION install-release.sh)
    if [[ -n $runtime ]]; then
        printf '%s\n' "$runtime" > PRIVATE_GLIBC
        metadata+=(PRIVATE_GLIBC)
    fi
    sha256sum "${metadata[@]}" bin/* lib/* libexec/* share/* > SHA256SUMS
)
