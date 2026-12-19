//! Pinned catalog and on-disk layout for the optional native CUDA transcription
//! backend (`ggml-cuda.dll` + CUDA 13 runtime DLLs) on Windows x64.

use std::path::{Path, PathBuf};

use crate::translate::setup::catalog::{engine_dir, EngineFlavor};

/// Exact `transcribe-cpp` version this `ggml-cuda.dll` package is ABI-matched to.
pub const TRANSCRIBE_CPP_VERSION: &str = "0.6.0";

/// Directory name under `<app_data>/transcribe/cuda/` holding the active CUDA package.
pub const CUDA_DIR_NAME: &str = "v0.6.0-cu13";

/// Dynamic backend DLL loaded by `transcribe-cpp` (`GGML_BACKEND_DL`).
pub const GGML_CUDA_DLL: &str = "ggml-cuda.dll";

/// CUDA 13 runtime DLLs required by `ggml-cuda.dll` at load time.
pub const CUDA_RUNTIME_DLLS: [&str; 3] = [
    "cudart64_13.dll",
    "cublas64_13.dll",
    "cublasLt64_13.dll",
];

/// Archive filename built by `.github/workflows/seltranslate-cuda-build.yml`.
pub const CUDA_PACKAGE_FILE: &str = "transcribe-cuda-0.6.0-cu13-win-x64.zip";

/// Download URL on the non-latest `transcribe-cuda-0.6.0` GitHub release.
pub const CUDA_PACKAGE_URL: &str = "https://github.com/Milk-Dream-sRGB/SelTranslate/releases/download/transcribe-cuda-0.6.0/transcribe-cuda-0.6.0-cu13-win-x64.zip";

/// Pinned byte size of `CUDA_PACKAGE_FILE`.
pub const CUDA_PACKAGE_SIZE: u64 = 148_393_181;

/// Pinned lowercase SHA-256 of `CUDA_PACKAGE_FILE`.
pub const CUDA_PACKAGE_SHA256: &str =
    "bcb727f8eab59273798833ad6619a860291522b1b64f660c5fbccb0586d7f61e";

/// Conservative unpacked disk-space estimate for `ggml-cuda.dll` + metadata.
pub const UNPACKED_GGML_CUDA_BYTES: u64 = 250 << 20;

/// Conservative unpacked disk-space estimate for CUDA 13.4 runtime DLLs when not
/// reused from the translation CUDA engine.
pub const UNPACKED_CUDART_BYTES: u64 = 900 << 20;

/// Whether the pinned `ggml-cuda.dll` archive size and SHA-256 have been filled in.
pub fn is_package_configured() -> bool {
    CUDA_PACKAGE_SIZE > 0 && CUDA_PACKAGE_SHA256.len() == 64
}

/// Whether this build target supports the downloadable Windows x64 CUDA backend.
pub fn is_platform_supported() -> bool {
    cfg!(all(windows, target_arch = "x86_64"))
}

/// Root folder for versioned transcription CUDA backend packages.
pub fn cuda_root(app_data: &Path) -> PathBuf {
    app_data.join("transcribe").join("cuda")
}

/// Folder holding `ggml-cuda.dll` (and linked/unpacked CUDA 13 runtime DLLs)
/// for the current `transcribe-cpp` version.
pub fn cuda_dir(app_data: &Path) -> PathBuf {
    cuda_root(app_data).join(CUDA_DIR_NAME)
}

/// Folder holding resumable `.partial` downloads for the CUDA package.
pub fn downloads_dir(app_data: &Path) -> PathBuf {
    app_data.join("transcribe").join("downloads")
}

/// Resumable `.partial` file path for a given archive filename.
pub fn partial_path(app_data: &Path, file_name: &str) -> PathBuf {
    downloads_dir(app_data).join(format!("{file_name}.partial"))
}

/// The pinned CUDA 13.4 runtime archive shared with the translation setup catalog.
pub fn cudart_item() -> &'static crate::translate::setup::catalog::Item {
    crate::translate::setup::catalog::item(crate::translate::setup::catalog::ENGINE_CUDART)
        .expect("ENGINE_CUDART catalog entry")
}

/// Folder where the translation CUDA 13.4 engine stores its runtime DLLs, if installed.
pub fn translate_cudart_dir(app_data: &Path) -> PathBuf {
    engine_dir(app_data, EngineFlavor::Cuda)
}

/// Whether `dir` contains `ggml-cuda.dll`.
pub fn has_ggml_cuda(dir: &Path) -> bool {
    dir.join(GGML_CUDA_DLL).is_file()
}

/// Whether `dir` contains all required CUDA 13 runtime DLLs.
pub fn has_runtime_dlls(dir: &Path) -> bool {
    CUDA_RUNTIME_DLLS.iter().all(|dll| dir.join(dll).is_file())
}

/// Resolve the active backend directory and any extra runtime DLL directory
/// needed to load `ggml-cuda.dll`.
///
/// Returns `Some((backend_dir, None))` when `cuda_dir` is self-contained, or
/// `Some((backend_dir, Some(translate_dir)))` when the CUDA 13 runtime DLLs
/// live in the translation engine folder. Returns `None` if `ggml-cuda.dll` or
/// any required runtime DLL is missing.
pub fn resolve_runtime_dirs(app_data: &Path) -> Option<(PathBuf, Option<PathBuf>)> {
    let dir = cuda_dir(app_data);
    if !has_ggml_cuda(&dir) {
        return None;
    }
    if has_runtime_dlls(&dir) {
        return Some((dir, None));
    }
    let translate_dir = translate_cudart_dir(app_data);
    if has_runtime_dlls(&translate_dir) {
        return Some((dir, Some(translate_dir)));
    }
    None
}

/// Whether a usable transcription CUDA backend is present on disk.
pub fn is_installed(app_data: &Path) -> bool {
    resolve_runtime_dirs(app_data).is_some()
}
