// Feature `qhull` (owner decision of 25 Dec 2026): compile src/qhull_shim.c against the vendored Qhull 8.0.2
// (qhull_r 2020.2.r, the version bundled with the pinned SciPy 1.17) and link libqhull_r from vendor/qhull-8.0.2/lib.
fn main() {
    println!("cargo:rerun-if-changed=src/qhull_shim.c");
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_QHULL").is_none() {
        return;
    }
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let vendor = root.join("vendor/qhull-8.0.2");
    cc::Build::new().file("src/qhull_shim.c").include(&vendor).opt_level(2).warnings(false).compile("lvmdap_qhull_shim");
    let lib = vendor.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=qhull_r");
    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{}", lib.display());
}
