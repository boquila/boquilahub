//! `cargo xtask fetch` prepares native libraries before Cargo builds their Rust bindings.

#![cfg_attr(target_os = "macos", allow(dead_code))]

use std::path::{Path, PathBuf};
use std::process::Command;

// Normalized destination dirs, used by boquilahub/build.rs and .cargo/config.toml.
const FFMPEG_DIR: &str = "ffmpeg";

fn main() {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "fetch".into());
    match cmd.as_str() {
        "fetch" => fetch(),
        other => {
            eprintln!("unknown task: {other}\n\nusage: cargo xtask fetch");
            std::process::exit(1);
        }
    }
}

// deps/ lives at the workspace root, regardless of the caller's working dir.
fn deps_dir() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")); // <root>/src/xtask
    manifest
        .parent()
        .and_then(Path::parent)
        .expect("xtask manifest should be at <root>/src/xtask")
        .join("deps")
}

fn fetch() {
    let deps = deps_dir();
    std::fs::create_dir_all(&deps).unwrap();
    #[cfg(windows)]
    ensure_msvcprt(&deps);
    ensure_ffmpeg(&deps);
    println!("xtask: deps ready in {}", deps.display());
}

#[cfg(windows)]
fn ensure_msvcprt(deps: &Path) {
    let dest = deps.join("msvc-14.53");
    if dest.join("msvcprt.lib").is_file() {
        return;
    }
    let archive = deps.join("msvc.zip");
    let hash = "1c58a8ad4bccfcf61a5e05bdbf81686a1c53a0114b754dee60ad10dc131c2f95";
    let url = format!("https://download.visualstudio.microsoft.com/download/pr/aad09a18-fd5d-45d3-91e5-9fc87e932d9f/{hash}/Microsoft.VC.14.53.CRT.x64.Store.base.vsix");
    download(&archive, &url, hash);
    let member = "Contents/VC/Tools/MSVC/14.53.36930/lib/x64/msvcprt.lib";
    run("tar.exe", &["-xf", str(&archive), "-C", str(deps), "--strip-components", "7", member]);
    std::fs::create_dir_all(&dest).unwrap();
    std::fs::rename(deps.join("msvcprt.lib"), dest.join("msvcprt.lib")).unwrap();
    let _ = std::fs::remove_file(archive);
}

#[cfg(windows)]
fn download(archive: &Path, url: &str, sha256: &str) {
    use sha2::{Digest, Sha256};

    run("curl.exe", &["-fsSL", "--retry", "3", "-o", str(archive), url]);
    let mut hash = Sha256::new();
    std::io::copy(&mut std::fs::File::open(archive).unwrap(), &mut hash).unwrap();
    assert_eq!(format!("{:x}", hash.finalize()), sha256, "checksum mismatch for {url}");
}

#[cfg(windows)]
fn ensure_ffmpeg(deps: &Path) {
    let dest = deps.join(FFMPEG_DIR);
    if dest.exists() {
        return;
    }
    println!("xtask: downloading ffmpeg 9.0.2 (windows) ...");
    let archive = deps.join("ffmpeg.zip");
    download(&archive,
        "https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/ffmpeg-9.0.2-full_build-shared.zip",
        "8d31e162f1616e37aab3fa2db991b97e1b8dbeb1c8465fd81a81be16ff91b328");
    run("tar.exe", &["-xf", str(&archive), "-C", str(deps)]);
    let _ = std::fs::remove_file(archive);
    rename_into(deps, "ffmpeg-9.0.2-full_build-shared", FFMPEG_DIR);
    assert!(dest.exists(), "ffmpeg setup failed: {} missing", dest.display());
}

#[cfg(target_os = "linux")]
fn ensure_ffmpeg(deps: &Path) {
    let dest = deps.join(FFMPEG_DIR);
    if dest.exists() {
        return;
    }
    println!("xtask: downloading ffmpeg 9.1 (linux, BtbN gpl-shared) ...");
    let archive = deps.join("ffmpeg.tar.xz");
    run("curl", &["-fL", "--retry", "3", "-o", str(&archive),
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-linux64-gpl-shared-9.1.tar.xz"]);
    run("tar", &["xf", str(&archive), "-C", str(deps)]);
    let _ = std::fs::remove_file(&archive);
    rename_into(deps, "ffmpeg-n9.1-latest-linux64-gpl-shared-9.1", FFMPEG_DIR);
    assert!(dest.exists(), "ffmpeg setup failed: {} missing", dest.display());
}

#[cfg(target_os = "macos")]
fn ensure_ffmpeg(deps: &Path) {
    let dest = deps.join(FFMPEG_DIR);
    if dest.exists() {
        return;
    }

    println!("xtask: linking Homebrew ffmpeg@9 into deps/ffmpeg ...");
    let out = Command::new("brew")
        .args(["--prefix", "ffmpeg@9"])
        .output()
        .expect("failed to run `brew`; install Homebrew, then `brew install ffmpeg@9`");
    assert!(
        out.status.success(),
        "`brew --prefix ffmpeg@9` failed; run `brew install ffmpeg@9` first"
    );
    let prefix = String::from_utf8(out.stdout).expect("brew output not UTF-8");
    let prefix = Path::new(prefix.trim());
    assert!(
        prefix.join("include").exists() && prefix.join("lib").exists(),
        "Homebrew ffmpeg@9 at {} lacks include/ or lib/; try `brew reinstall ffmpeg@9`",
        prefix.display()
    );
    std::os::unix::fs::symlink(prefix, &dest)
        .unwrap_or_else(|e| panic!("symlink {} -> {}: {e}", prefix.display(), dest.display()));
    assert!(dest.exists(), "ffmpeg setup failed: {} missing", dest.display());
}

// ---- helpers -------------------------------------------------------------

// Rename the freshly extracted, version-named folder to a stable name so the
// rest of the build can reference a single path across platforms/versions.
fn rename_into(deps: &Path, extracted: &str, stable: &str) {
    let from = deps.join(extracted);
    let to = deps.join(stable);
    if from.exists() {
        std::fs::rename(&from, &to)
            .unwrap_or_else(|e| panic!("rename {} -> {}: {e}", from.display(), to.display()));
    }
}

fn str(p: &Path) -> &str {
    p.to_str().expect("path is not valid UTF-8")
}

fn run(cmd: &str, args: &[&str]) {
    let status = Command::new(cmd)
        .args(args)
        .status()
        .unwrap_or_else(|e| panic!("failed to launch {cmd}: {e}"));
    assert!(status.success(), "{cmd} exited with {status}");
}
