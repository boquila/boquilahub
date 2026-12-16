use ffmpeg_next as ffmpeg;
use std::sync::LazyLock;

// MSVC's delay loader raises a Windows exception on a missing DLL. Load the
// bundled libraries first so we can return a normal error to the caller.
#[cfg(all(windows, target_env = "msvc"))]
mod windows {
    use libloading::os::windows::{LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, Library};

    pub(super) type Libraries = Result<Vec<Library>, String>;

    pub(super) fn load(names: &str) -> Libraries {
        names
            .split(';')
            .map(|name| {
                // SAFETY: Load the same native libraries we link against. Exclude the
                // working directory and PATH, and keep the handles for process lifetime.
                unsafe { Library::load_with_flags(name, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) }
                    .map_err(|error| {
                        // The loader may report a parent DLL when a dependency is missing.
                        if let Ok(exe) = std::env::current_exe()
                            && let Some(missing) = names.split(';').find(|n| !exe.with_file_name(n).is_file())
                        {
                            return format!("Missing {missing}. Restore the DLLs next to boquilahub.exe and restart.");
                        }
                        format!("Could not load {name}. {error}")
                    })
            })
            .collect()
    }
}

#[cfg(all(windows, target_env = "msvc", feature = "webgpu"))]
pub(super) fn require_webgpu() -> anyhow::Result<()> {
    static DAWN: LazyLock<windows::Libraries> = LazyLock::new(|| windows::load("webgpu_dawn.dll"));
    DAWN.as_ref().map_err(|msg| anyhow::anyhow!("{msg}"))?;
    Ok(())
}

pub(super) fn init_ffmpeg() -> anyhow::Result<()> {
    #[cfg(all(windows, target_env = "msvc"))]
    {
        static DLLS: LazyLock<windows::Libraries> =
            LazyLock::new(|| windows::load(env!("FFMPEG_DLLS")));
        DLLS.as_ref().map_err(|msg| anyhow::anyhow!("{msg}"))?;
    }

    // ffmpeg-next populates global error strings during initialization.
    static INIT: LazyLock<Result<(), ffmpeg::Error>> = LazyLock::new(|| {
        ffmpeg::init()?;
        ffmpeg::util::log::set_level(ffmpeg::util::log::Level::Quiet);
        Ok(())
    });
    (*INIT)?;
    Ok(())
}
