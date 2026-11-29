use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/bridge.mm");
    println!("cargo:rerun-if-changed=shaders/gemm_metal3.metal");
    println!("cargo:rerun-if-changed=shaders/gemm_mpp.metal");
    println!("cargo:rerun-if-changed=shaders/ops.metal");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let obj_path = out_dir.join("bridge.o");
    let lib_path = out_dir.join("libroton_metal_bridge.a");

    let status = Command::new("clang++")
        .args([
            "-std=c++17",
            "-ObjC++",
            "-fobjc-arc",
            "-O3",
            "-mmacosx-version-min=11.0",
            "-Wall",
            "-Wextra",
            "-c",
            "src/bridge.mm",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang++ for bridge.mm");
    assert!(status.success(), "clang++ failed compiling src/bridge.mm");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating static archive");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=roton_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=c++");
}
