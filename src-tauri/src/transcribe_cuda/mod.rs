//! Optional native CUDA backend management for `transcribe-cpp` on Windows x64.
//!
//! Keeps SelTranslate's CUDA backend discovery and package metadata isolated
//! from upstream Handy's core files.

pub mod catalog;
pub mod manager;

pub use manager::{
    transcribe_cuda_cancel, transcribe_cuda_discard, transcribe_cuda_dismiss_error,
    transcribe_cuda_install, transcribe_cuda_plan, transcribe_cuda_set_enabled,
    transcribe_cuda_uninstall, TranscribeCudaDone, TranscribeCudaErrorEvent, TranscribeCudaPhase,
    TranscribeCudaPlan, TranscribeCudaProgress, TranscribeCudaState, TranscribeCudaStateView,
};

use std::path::Path;

use crate::engine_supervisor::CudaPaths;

/// Resolve the CUDA paths to pass to the transcription worker when CUDA is
/// supported on this platform, enabled in settings, and installed on disk.
pub fn active_cuda_paths(app_data: &Path, enabled: bool) -> Option<CudaPaths> {
    if !catalog::is_platform_supported() || !enabled {
        return None;
    }
    catalog::resolve_runtime_dirs(app_data).map(|(backend_dir, extra_runtime_dir)| CudaPaths {
        backend_dir,
        extra_runtime_dir,
    })
}

#[cfg(test)]
mod tests {
    use super::catalog::*;
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "seltranslate_transcribe_cuda_{label}_{}_{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn touch(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, b"stub").expect("write stub file");
    }

    #[test]
    fn resolve_runtime_dirs_none_when_missing_or_incomplete() {
        let tmp = TempDir::new("missing");
        assert_eq!(resolve_runtime_dirs(&tmp.0), None);
        assert!(!is_installed(&tmp.0));

        // Only ggml-cuda.dll without runtime DLLs is not usable.
        let dir = cuda_dir(&tmp.0);
        touch(&dir.join(GGML_CUDA_DLL));
        assert!(has_ggml_cuda(&dir));
        assert!(!has_runtime_dlls(&dir));
        assert_eq!(resolve_runtime_dirs(&tmp.0), None);
        assert!(!is_installed(&tmp.0));
    }

    #[test]
    fn resolve_runtime_dirs_self_contained() {
        let tmp = TempDir::new("self_contained");
        let dir = cuda_dir(&tmp.0);
        touch(&dir.join(GGML_CUDA_DLL));
        for dll in CUDA_RUNTIME_DLLS {
            touch(&dir.join(dll));
        }

        assert_eq!(resolve_runtime_dirs(&tmp.0), Some((dir.clone(), None)));
        assert!(is_installed(&tmp.0));
        assert_eq!(active_cuda_paths(&tmp.0, false), None);
        #[cfg(all(windows, target_arch = "x86_64"))]
        assert_eq!(
            active_cuda_paths(&tmp.0, true),
            Some(CudaPaths {
                backend_dir: dir,
                extra_runtime_dir: None,
            })
        );
    }

    #[test]
    fn resolve_runtime_dirs_falls_back_to_translate_cudart() {
        let tmp = TempDir::new("translate_fallback");
        let dir = cuda_dir(&tmp.0);
        let translate_dir = translate_cudart_dir(&tmp.0);
        touch(&dir.join(GGML_CUDA_DLL));
        for dll in CUDA_RUNTIME_DLLS {
            touch(&translate_dir.join(dll));
        }

        assert_eq!(
            resolve_runtime_dirs(&tmp.0),
            Some((dir, Some(translate_dir)))
        );
        assert!(is_installed(&tmp.0));
    }
}
