//! Stages the ONNX Runtime libraries (yojin's `download_ort.ps1 -Dest .` or
//! `download_ort.sh .` puts them in the repo root) next to every executable built in
//! this workspace. Without them the build still succeeds (checks and tests need no
//! runtime); the executables then cannot load models until the libraries are there.

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.ancestors().nth(2).expect("crates/<name> has a workspace root").to_path_buf();
    let libs: &[&str] = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("windows") => &yojin_build::WINDOWS_LIBRARIES,
        Ok("linux") => &yojin_build::LINUX_LIBRARIES,
        _ => &[],
    };
    for lib in libs {
        println!("cargo:rerun-if-changed={}", root.join(lib).display());
    }
    if !libs.is_empty() && libs.iter().all(|l| root.join(l).is_file()) {
        yojin_build::stage_runtime(&root);
    } else if !libs.is_empty() {
        println!("cargo:warning=ONNX Runtime libraries not staged (run yojin's download_ort script into the repo root to run models)");
    }
}
