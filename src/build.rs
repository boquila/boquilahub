use ab_glyph::{Font as _, FontRef};
use font_subset::FontReader;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

#[cfg(any(windows, not(feature = "ffmpeg-static")))]
const FFMPEG_DIR: &str = "deps/ffmpeg";

pub fn main() {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    #[allow(unused_variables)] // used only under some platform/feature combos below
    let target_dir = out_dir.ancestors()
        .find(|path| path.file_name().is_some_and(|name| name == "build"))
        .and_then(Path::parent)
        .expect("Cargo build directory")
        .to_path_buf();

    require_deps();
    validate_geofence();
    subset_font(&out_dir);

    #[cfg(windows)]
    {
        // ONNX Runtime uses STL helpers missing from VS 2022.
        println!("cargo:rustc-link-search=native={}/deps/msvc-14.53", env!("CARGO_MANIFEST_DIR"));
        #[cfg(target_env = "msvc")]
        delay_load_dlls(&out_dir);
        copy_ffmpeg_libs(&target_dir);
        add_icon()
    }

    // `--features ffmpeg-static` (release builds) compiles ffmpeg from source
    // and links it statically instead — no .so to copy for it in that case,
    // but ORT's provider libraries are still bundled next to the binary, so the rpath
    // is needed either way.
    #[cfg(target_os = "linux")]
    {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        #[cfg(not(feature = "ffmpeg-static"))]
        copy_ffmpeg_libs(&target_dir);
    }

    #[cfg(target_os = "macos")]
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
}

fn require_deps() {
    #[cfg(any(windows, not(feature = "ffmpeg-static")))]
    assert!(
        Path::new(FFMPEG_DIR).exists(),
        "missing native deps: `{FFMPEG_DIR}` not found.\n\
         Run `cargo xtask fetch` first to download ffmpeg."
    );
}

fn subset_font(out_dir: &Path) {
    const FONT_SRC: &str = "assets/NotoSansSC-Regular.ttf";
    const LOC_SRC: &str = "src/localization.rs";
    const HANZI_SRC: &str = "assets/common-hanzi.txt";

    println!("cargo:rerun-if-changed={FONT_SRC}");
    println!("cargo:rerun-if-changed={LOC_SRC}");
    println!("cargo:rerun-if-changed={HANZI_SRC}");

    let mut wanted: BTreeSet<char> = BTreeSet::new();

    wanted.extend(std::fs::read_to_string(LOC_SRC).unwrap().chars());
    wanted.extend("↑↓→■▶".chars()); // GUI symbols aren't localized.

    for &(lo, hi) in &[
        (0x0020u32, 0x007E),
        (0x00A0, 0x024F),
        (0x0300, 0x036F),
        (0x1E00, 0x1EFF),
        (0x2000, 0x206F),
        (0x3000, 0x303F),
        (0x3040, 0x30FF),
        (0xFF00, 0xFFEF),
    ] {
        wanted.extend((lo..=hi).filter_map(char::from_u32));
    }

    match std::fs::read_to_string(HANZI_SRC) {
        Ok(list) => wanted.extend(list.chars().filter(|c| !c.is_whitespace())),
        Err(_) => println!(
            "cargo:warning={HANZI_SRC} missing: font subset covers UI text only — \
             Chinese filenames/model labels may render as boxes."
        ),
    }

    let bytes = std::fs::read(FONT_SRC).unwrap();
    let face = FontRef::try_from_slice(&bytes).expect("parse source font");
    wanted.retain(|&c| face.glyph_id(c).0 != 0);

    let subset = FontReader::new(bytes.as_slice())
        .expect("read source font")
        .read()
        .expect("parse source font")
        .subset(&wanted)
        .expect("subset font")
        .to_opentype();

    std::fs::write(out_dir.join("NotoSansSC-subset.ttf"), &subset).unwrap();
}

fn validate_geofence() {
    const SRC: &str = "assets/geofence.json";
    println!("cargo:rerun-if-changed={SRC}");
    let bytes = std::fs::read(SRC).unwrap_or_else(|e| panic!("read {SRC}: {e}"));
    serde_json::from_slice::<HashMap<String, Vec<String>>>(&bytes)
        .unwrap_or_else(|e| panic!("{SRC} is not a map of string -> list of strings: {e}"));
}

#[cfg(windows)]
fn add_icon() {
    embed_resource::compile("assets/app.rc", embed_resource::NONE)
        .manifest_optional()
        .unwrap();
}

#[cfg(all(windows, target_env = "msvc"))]
fn delay_load_dlls(out_dir: &Path) {
    println!("cargo:rustc-link-arg-bins=delayimp.lib");
    // Keep the GUI's graphics driver off the CLI startup path.
    println!("cargo:rustc-link-arg-bins=/DELAYLOAD:OPENGL32.dll");
    #[cfg(feature = "webgpu")]
    println!("cargo:rustc-link-arg-bins=/DELAYLOAD:webgpu_dawn.dll");
    // The CPU and CUDA variants of ort also link the unused DirectML provider.
    #[cfg(not(feature = "webgpu"))]
    {
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:directml.dll");
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
    }

    // The Windows FFmpeg package ships GNU import libraries, which LINK
    // cannot delay-load. Build MSVC import libraries from its export lists.
    let dir = format!("{FFMPEG_DIR}/lib");
    println!("cargo:rerun-if-changed={dir}");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    let target = std::env::var("TARGET").unwrap();
    let lib = find_msvc_tools::find_tool(&target, "lib.exe").expect("MSVC lib.exe");
    let mut dlls = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let def = entry.unwrap().path();
        if def.extension().is_none_or(|ext| ext != "def") {
            continue;
        }
        let stem = def.file_stem().unwrap().to_str().unwrap();
        let (name, _) = stem.split_once('-').expect("versioned FFmpeg .def file");
        let status = lib
            .to_command()
            .args(["/NOLOGO", "/MACHINE:X64"])
            .arg(format!("/DEF:{}", def.display()))
            .arg(format!("/NAME:{stem}.dll"))
            .arg(format!("/OUT:{}/{name}.lib", out_dir.display()))
            .status()
            .unwrap();
        assert!(status.success(), "could not build {name}.lib");
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{stem}.dll");
        dlls.push(format!("{stem}.dll"));
    }
    assert!(!dlls.is_empty(), "missing FFmpeg .def files in {FFMPEG_DIR}/lib");
    dlls.sort();
    println!("cargo:rustc-env=FFMPEG_DLLS={}", dlls.join(";"));
}

#[cfg(any(windows, all(target_os = "linux", not(feature = "ffmpeg-static"))))]
fn copy_ffmpeg_libs(target_dir: &Path) {
    #[cfg(windows)]
    let (subdir, ext) = ("bin", ".dll");
    #[cfg(target_os = "linux")]
    let (subdir, ext) = ("lib", ".so");

    for entry in std::fs::read_dir(format!("{FFMPEG_DIR}/{subdir}")).expect("read ffmpeg dir") {
        let entry = entry.unwrap();
        if !entry.file_type().map(|ft| ft.is_file() || ft.is_symlink()).unwrap_or(false) {
            continue;
        }
        let path = entry.path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.contains(ext) {
            let dest = target_dir.join(&name);
            if !dest.exists() {
                std::fs::copy(&path, &dest).unwrap();
            }
        }
    }
}
