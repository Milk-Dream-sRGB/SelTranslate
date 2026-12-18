//! Download, install, verify, toggle, and uninstall lifecycle for the optional
//! Windows x64 CUDA transcription backend (`ggml-cuda.dll` + CUDA 13 runtime).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hf_hub::api::tokio::CancellationToken;
use log::{info, warn};
use serde::Serialize;
use specta::Type;
use tauri::{AppHandle, Emitter, Manager};

use crate::engine_supervisor::{CudaPaths, EngineSupervisor};
use crate::managers::model::{HttpDownloadEvent, HttpDownloadOutcome, ModelManager};
use crate::managers::transcription::TranscriptionManager;
use crate::settings::{get_settings, write_settings};
use crate::translate::setup::install::{self, ErrorKind, SetupError};
use crate::translate::setup::tier;

use super::catalog::{
    self, CUDA_PACKAGE_FILE, CUDA_PACKAGE_SHA256, CUDA_PACKAGE_SIZE, CUDA_PACKAGE_URL,
    CUDA_RUNTIME_DLLS, GGML_CUDA_DLL, TRANSCRIBE_CPP_VERSION, UNPACKED_CUDART_BYTES,
    UNPACKED_GGML_CUDA_BYTES,
};

const RETRY_DELAYS_SECS: [u32; 3] = [2, 5, 15];
const HASH_RETRIES: u32 = 1;
const SPACE_MARGIN: u64 = 512 << 20;
const SPEED_WINDOW: Duration = Duration::from_secs(5);

pub const EVENT_PROGRESS: &str = "transcribe-cuda-progress";
pub const EVENT_DONE: &str = "transcribe-cuda-done";
pub const EVENT_ERROR: &str = "transcribe-cuda-error";
pub const EVENT_CANCELLED: &str = "transcribe-cuda-cancelled";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum TranscribeCudaPhase {
    Downloading,
    Verifying,
    Extracting,
    CheckingEngine,
    Retrying,
}

#[derive(Debug, Clone, PartialEq, Serialize, Type)]
pub struct TranscribeCudaProgress {
    pub item: String,
    pub phase: TranscribeCudaPhase,
    pub item_done: u64,
    pub item_total: u64,
    pub overall_done: u64,
    pub overall_total: u64,
    pub bytes_per_sec: u64,
    pub eta_secs: Option<u64>,
    pub retry_in_secs: Option<u32>,
    pub attempt: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Type)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum TranscribeCudaStateView {
    Idle,
    Running {
        progress: TranscribeCudaProgress,
    },
    Error {
        item: String,
        kind: ErrorKind,
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Type)]
pub struct TranscribeCudaDone {
    pub cuda_devices: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Type)]
pub struct TranscribeCudaErrorEvent {
    pub item: String,
    pub kind: ErrorKind,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Type)]
pub struct TranscribeCudaPlan {
    pub supported: bool,
    pub package_configured: bool,
    pub nvidia: bool,
    pub gpu_name: Option<String>,
    pub gpu_vram_mib: Option<u64>,
    pub installed: bool,
    pub enabled: bool,
    pub cuda_fallback_active: bool,
    pub reuses_translate_cudart: bool,
    pub download_total_bytes: u64,
    pub required_space_bytes: u64,
    pub free_space_bytes: Option<u64>,
    pub partial_bytes: u64,
    pub installed_bytes: u64,
    pub transcribe_version: String,
    pub state: TranscribeCudaStateView,
}

pub struct TranscribeCudaState {
    running: AtomicBool,
    token: Mutex<Option<CancellationToken>>,
    view: Mutex<TranscribeCudaStateView>,
}

impl Default for TranscribeCudaState {
    fn default() -> Self {
        Self {
            running: AtomicBool::new(false),
            token: Mutex::new(None),
            view: Mutex::new(TranscribeCudaStateView::Idle),
        }
    }
}

impl TranscribeCudaState {
    fn set_view(&self, view: TranscribeCudaStateView) {
        *self.view.lock().unwrap_or_else(|e| e.into_inner()) = view;
    }

    fn view(&self) -> TranscribeCudaStateView {
        self.view.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }
}

struct RunningGuard {
    app: AppHandle,
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        if let Some(state) = self.app.try_state::<TranscribeCudaState>() {
            *state.token.lock().unwrap_or_else(|e| e.into_inner()) = None;
            state.running.store(false, Ordering::SeqCst);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DownloadSpec {
    id: &'static str,
    file_name: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
}

struct SpeedMeter {
    samples: VecDeque<(Instant, u64)>,
}

impl SpeedMeter {
    fn new() -> Self {
        Self {
            samples: VecDeque::new(),
        }
    }

    fn record(&mut self, overall_done: u64) -> u64 {
        let now = Instant::now();
        self.samples.push_back((now, overall_done));
        while let Some(&(t, _)) = self.samples.front() {
            if now.duration_since(t) > SPEED_WINDOW {
                self.samples.pop_front();
            } else {
                break;
            }
        }
        let Some(&(first_t, first_b)) = self.samples.front() else {
            return 0;
        };
        let dt = now.duration_since(first_t).as_secs_f64();
        if dt < 0.25 || overall_done <= first_b {
            return 0;
        }
        ((overall_done - first_b) as f64 / dt) as u64
    }
}

struct RunTracker {
    item: String,
    item_done: u64,
    item_total: u64,
    completed_bytes: u64,
    overall_total: u64,
    speed: SpeedMeter,
}

struct InstallCtx {
    app: AppHandle,
    app_data: PathBuf,
    token: CancellationToken,
    tracker: Mutex<RunTracker>,
}

impl InstallCtx {
    fn new(app: AppHandle, app_data: PathBuf, token: CancellationToken, overall_total: u64) -> Self {
        Self {
            app,
            app_data,
            token,
            tracker: Mutex::new(RunTracker {
                item: String::new(),
                item_done: 0,
                item_total: 0,
                completed_bytes: 0,
                overall_total,
                speed: SpeedMeter::new(),
            }),
        }
    }

    fn start_item(&self, spec: DownloadSpec) {
        let mut t = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
        t.item = spec.id.to_string();
        t.item_done = 0;
        t.item_total = spec.size;
    }

    fn finish_item(&self) {
        let mut t = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
        t.completed_bytes = t.completed_bytes.saturating_add(t.item_total);
        t.item_done = t.item_total;
    }

    fn current_item(&self) -> String {
        self.tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .item
            .clone()
    }

    fn set_item(&self, item: &str) {
        self.tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .item = item.to_string();
    }

    fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    fn snapshot(
        &self,
        phase: TranscribeCudaPhase,
        retry: Option<(u32, u32)>,
    ) -> TranscribeCudaProgress {
        let mut t = self.tracker.lock().unwrap_or_else(|e| e.into_inner());
        let overall_done = t
            .completed_bytes
            .saturating_add(t.item_done)
            .min(t.overall_total);
        let bytes_per_sec = if phase == TranscribeCudaPhase::Downloading {
            t.speed.record(overall_done)
        } else {
            0
        };
        let remaining = t.overall_total.saturating_sub(overall_done);
        let eta_secs = if bytes_per_sec > 0 {
            Some(remaining / bytes_per_sec)
        } else {
            None
        };
        TranscribeCudaProgress {
            item: t.item.clone(),
            phase,
            item_done: t.item_done,
            item_total: t.item_total,
            overall_done,
            overall_total: t.overall_total,
            bytes_per_sec,
            eta_secs,
            retry_in_secs: retry.map(|(s, _)| s),
            attempt: retry.map(|(_, a)| a).unwrap_or(0),
        }
    }

    fn emit(&self, phase: TranscribeCudaPhase, retry: Option<(u32, u32)>) {
        let progress = self.snapshot(phase, retry);
        publish_progress(&self.app, progress);
    }

    fn on_download_event(&self, event: HttpDownloadEvent) {
        match event {
            HttpDownloadEvent::Progress(p) => {
                self.tracker
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .item_done = p.downloaded;
                self.emit(TranscribeCudaPhase::Downloading, None);
            }
            HttpDownloadEvent::VerificationStarted => {
                self.emit(TranscribeCudaPhase::Verifying, None);
            }
            HttpDownloadEvent::VerificationCompleted => {}
        }
    }

    async fn fetch(&self, spec: DownloadSpec) -> Result<bool, SetupError> {
        self.start_item(spec);
        let partial = catalog::partial_path(&self.app_data, spec.file_name);
        if let Some(dir) = partial.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| SetupError::new(ErrorKind::Other, e.to_string()))?;
        }

        let mut network_retries = 0;
        let mut hash_retries = 0;
        loop {
            self.emit(TranscribeCudaPhase::Downloading, None);
            let result = match install::resolve_redirects(spec.url).await {
                Ok(url) => ModelManager::download_http_resumable_with_events(
                    spec.id,
                    &url,
                    &partial,
                    Some(spec.size),
                    Some(spec.sha256),
                    &self.token,
                    &|event| self.on_download_event(event),
                )
                .await
                .map_err(|e| SetupError::new(install::classify(&e), format!("{e:#}"))),
                Err(e) => Err(e),
            };
            match result {
                Ok(HttpDownloadOutcome::Completed) => return Ok(true),
                Ok(HttpDownloadOutcome::Cancelled) => return Ok(false),
                Err(e)
                    if e.kind == ErrorKind::Network
                        && network_retries < RETRY_DELAYS_SECS.len() =>
                {
                    let secs = RETRY_DELAYS_SECS[network_retries];
                    network_retries += 1;
                    warn!(
                        "Transcribe CUDA setup: {} failed ({}), retry {network_retries} in {secs} s",
                        spec.id, e.message
                    );
                    self.emit(
                        TranscribeCudaPhase::Retrying,
                        Some((secs, network_retries as u32)),
                    );
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_secs(secs.into())) => {}
                        _ = self.token.cancelled() => return Ok(false),
                    }
                }
                Err(e) if e.kind == ErrorKind::Hash && hash_retries < HASH_RETRIES => {
                    hash_retries += 1;
                    warn!(
                        "Transcribe CUDA setup: {} failed hash verification, retrying from scratch",
                        spec.id
                    );
                }
                Err(e) => return Err(e),
            }
        }
    }
}

fn publish_progress(app: &AppHandle, progress: TranscribeCudaProgress) {
    if let Some(state) = app.try_state::<TranscribeCudaState>() {
        state.set_view(TranscribeCudaStateView::Running {
            progress: progress.clone(),
        });
    }
    let _ = app.emit(EVENT_PROGRESS, progress);
}

fn detect_nvidia_gpu() -> Option<(String, u64)> {
    tier::adapters()
        .into_iter()
        .filter(|a| a.is_nvidia() && !a.software)
        .max_by_key(|a| a.dedicated_mib)
        .map(|a| (a.name, a.dedicated_mib))
}

fn compute_plan_metrics(
    reuses_translate_cudart: bool,
    cuda_pkg_size: u64,
    cudart_size: u64,
) -> (u64, u64) {
    let download_total = if reuses_translate_cudart {
        cuda_pkg_size
    } else {
        cuda_pkg_size.saturating_add(cudart_size)
    };
    let unpacked = if reuses_translate_cudart {
        UNPACKED_GGML_CUDA_BYTES
    } else {
        UNPACKED_GGML_CUDA_BYTES.saturating_add(UNPACKED_CUDART_BYTES)
    };
    let required_space = unpacked.saturating_add(SPACE_MARGIN);
    (download_total, required_space)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(meta) = std::fs::symlink_metadata(&path) {
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            } else if meta.is_dir() {
                total = total.saturating_add(dir_size_bytes(&path));
            }
        }
    }
    total
}

fn partial_bytes_in(app_data: &Path) -> u64 {
    let cudart = catalog::cudart_item();
    [CUDA_PACKAGE_FILE, cudart.file_name]
        .into_iter()
        .filter_map(|name| std::fs::metadata(catalog::partial_path(app_data, name)).ok())
        .map(|m| m.len())
        .sum()
}

fn cleanup_downloads_and_temps(app_data: &Path) {
    let cudart = catalog::cudart_item();
    for name in [CUDA_PACKAGE_FILE, cudart.file_name] {
        let _ = std::fs::remove_file(catalog::partial_path(app_data, name));
    }
    let root = catalog::cuda_root(app_data);
    if let Ok(entries) = std::fs::read_dir(&root) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with(".tmp-") || name.starts_with(".old-") {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
}

/// Hard-link (zero extra disk space on NTFS, survives source removal) or copy
/// the required CUDA 13 runtime DLLs from `src_dir` into `dest_dir`.
fn link_or_copy_runtime_dlls(src_dir: &Path, dest_dir: &Path) -> Result<(), SetupError> {
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| SetupError::new(ErrorKind::Other, e.to_string()))?;
    for dll in CUDA_RUNTIME_DLLS {
        let src = src_dir.join(dll);
        if !src.is_file() {
            return Err(SetupError::new(
                ErrorKind::Tar,
                format!("Missing CUDA runtime library {dll} in {}", src_dir.display()),
            ));
        }
        let dst = dest_dir.join(dll);
        if dst.exists() {
            let _ = std::fs::remove_file(&dst);
        }
        if std::fs::hard_link(&src, &dst).is_err() {
            std::fs::copy(&src, &dst).map_err(|e| {
                SetupError::new(
                    ErrorKind::Other,
                    format!("Failed to copy {dll} into {}: {e}", dest_dir.display()),
                )
            })?;
        }
    }
    Ok(())
}

/// Locate the unique directory (at depth <= 2) containing `file_name`.
fn find_file_dir(root: &Path, file_name: &str) -> Result<PathBuf, String> {
    fn search(
        dir: &Path,
        file_name: &str,
        depth: u32,
        found: &mut Vec<PathBuf>,
    ) -> Result<(), String> {
        if dir.join(file_name).is_file() {
            found.push(dir.to_path_buf());
            return Ok(());
        }
        if depth == 0 {
            return Ok(());
        }
        for entry in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                search(&path, file_name, depth - 1, found)?;
            }
        }
        Ok(())
    }

    let mut found = Vec::new();
    search(root, file_name, 2, &mut found)?;
    match found.as_slice() {
        [one] => Ok(one.clone()),
        [] => Err(format!("{file_name} is not in the archive")),
        _ => Err(format!("{file_name} is in several folders of the archive")),
    }
}

fn copy_dir_files(src: &Path, dst: &Path) -> Result<(), SetupError> {
    std::fs::create_dir_all(dst).map_err(|e| SetupError::new(ErrorKind::Other, e.to_string()))?;
    for entry in
        std::fs::read_dir(src).map_err(|e| SetupError::new(ErrorKind::Other, e.to_string()))?
    {
        let entry = entry.map_err(|e| SetupError::new(ErrorKind::Other, e.to_string()))?;
        let path = entry.path();
        if path.is_file() {
            let target = dst.join(entry.file_name());
            std::fs::copy(&path, &target)
                .map_err(|e| SetupError::new(ErrorKind::Other, e.to_string()))?;
        }
    }
    Ok(())
}

fn install_unpacked_package(
    app_data: &Path,
    reuses_translate_cudart: bool,
    on_check: impl FnOnce(),
    before_replace: impl FnOnce(),
) -> Result<Vec<String>, SetupError> {
    let root = catalog::cuda_root(app_data);
    let io = |e: std::io::Error| SetupError::new(ErrorKind::Other, e.to_string());
    std::fs::create_dir_all(&root).map_err(io)?;
    let tmp = root.join(format!(".tmp-{}", install::random_suffix()));
    let pkg_dir = tmp.join("pkg");
    let stage = tmp.join("stage");

    let result = (|| {
        // 1. Unpack ggml-cuda package.
        let pkg_partial = catalog::partial_path(app_data, CUDA_PACKAGE_FILE);
        install::unpack(&pkg_partial, &pkg_dir)?;
        install::check_tree(&pkg_dir).map_err(|e| SetupError::new(ErrorKind::Tar, e))?;
        let ggml_src = find_file_dir(&pkg_dir, GGML_CUDA_DLL)
            .map_err(|e| SetupError::new(ErrorKind::Tar, e))?;
        copy_dir_files(&ggml_src, &stage)?;

        // 2. Populate CUDA 13 runtime DLLs (hardlink from translate engine or unpack cudart zip).
        if reuses_translate_cudart {
            let translate_dir = catalog::translate_cudart_dir(app_data);
            link_or_copy_runtime_dlls(&translate_dir, &stage)?;
        } else {
            let cudart = catalog::cudart_item();
            let cudart_partial = catalog::partial_path(app_data, cudart.file_name);
            let cudart_unpacked = tmp.join("cudart");
            install::unpack(&cudart_partial, &cudart_unpacked)?;
            install::check_tree(&cudart_unpacked)
                .map_err(|e| SetupError::new(ErrorKind::Tar, e))?;
            let cudart_src = find_file_dir(&cudart_unpacked, CUDA_RUNTIME_DLLS[0])
                .map_err(|e| SetupError::new(ErrorKind::Tar, e))?;
            link_or_copy_runtime_dlls(&cudart_src, &stage)?;
            for entry in std::fs::read_dir(&cudart_src).map_err(io)?.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if entry.path().is_file() && name_str.to_ascii_uppercase().starts_with("LICENSE") {
                    let _ = std::fs::copy(entry.path(), stage.join(name));
                }
            }
        }

        if !catalog::has_ggml_cuda(&stage) || !catalog::has_runtime_dlls(&stage) {
            return Err(SetupError::new(
                ErrorKind::Tar,
                "Extracted CUDA package is missing ggml-cuda.dll or CUDA 13 runtime libraries",
            ));
        }

        // 3. Probe in an isolated worker to confirm the driver supports CUDA 13.
        on_check();
        let probe_paths = CudaPaths {
            backend_dir: stage.clone(),
            extra_runtime_dir: None,
        };
        let devices = EngineSupervisor::probe_cuda_paths(&probe_paths)
            .map_err(|e| SetupError::new(ErrorKind::CudaFailed, e))?;
        let cuda_devices: Vec<String> = devices
            .into_iter()
            .filter(|d| d.is_gpu() && d.kind.eq_ignore_ascii_case("cuda"))
            .map(|d| d.label().to_string())
            .collect();
        if cuda_devices.is_empty() {
            return Err(SetupError::new(
                ErrorKind::CudaFailed,
                "No CUDA device was detected by the transcription worker (the NVIDIA driver may be too old for CUDA 13)",
            ));
        }

        // 4. Atomically swap staged folder into place.
        let target = catalog::cuda_dir(app_data);
        if target.exists() {
            before_replace();
            let old = root.join(format!(".old-{}", install::random_suffix()));
            std::fs::rename(&target, &old).map_err(io)?;
            std::fs::rename(&stage, &target).map_err(io)?;
            let _ = std::fs::remove_dir_all(&old);
        } else {
            std::fs::rename(&stage, &target).map_err(io)?;
        }

        Ok(cuda_devices)
    })();

    let _ = std::fs::remove_dir_all(&tmp);
    if result.is_ok() || matches!(&result, Err(e) if e.kind == ErrorKind::CudaFailed) {
        let cudart = catalog::cudart_item();
        for name in [CUDA_PACKAGE_FILE, cudart.file_name] {
            let _ = std::fs::remove_file(catalog::partial_path(app_data, name));
        }
    }
    result
}

async fn run_install(
    app: AppHandle,
    tm: Arc<TranscriptionManager>,
    token: CancellationToken,
) {
    let _guard = RunningGuard { app: app.clone() };
    let app_data = match crate::portable::app_data_dir(&app) {
        Ok(d) => d,
        Err(e) => {
            emit_error(
                &app,
                "transcribe-cuda",
                SetupError::new(ErrorKind::Other, format!("Cannot resolve app data dir: {e}")),
            );
            return;
        }
    };

    let reuses_translate_cudart =
        catalog::has_runtime_dlls(&catalog::translate_cudart_dir(&app_data));
    let cudart = catalog::cudart_item();
    let (download_total, required_space) =
        compute_plan_metrics(reuses_translate_cudart, CUDA_PACKAGE_SIZE, cudart.size);

    if let Some(free) = install::free_bytes(&app_data) {
        if free < required_space {
            emit_error(
                &app,
                "transcribe-cuda",
                SetupError::new(
                    ErrorKind::DiskFull,
                    format!(
                        "Need {} MiB free, only {} MiB available",
                        required_space >> 20,
                        free >> 20
                    ),
                ),
            );
            return;
        }
    }

    let mut specs = vec![DownloadSpec {
        id: "transcribe-cuda",
        file_name: CUDA_PACKAGE_FILE,
        url: CUDA_PACKAGE_URL,
        size: CUDA_PACKAGE_SIZE,
        sha256: CUDA_PACKAGE_SHA256,
    }];
    if !reuses_translate_cudart {
        specs.push(DownloadSpec {
            id: "transcribe-cudart",
            file_name: cudart.file_name,
            url: cudart.url,
            size: cudart.size,
            sha256: cudart.sha256,
        });
    }

    let ctx = InstallCtx::new(app.clone(), app_data.clone(), token, download_total);
    for spec in specs {
        match ctx.fetch(spec).await {
            Ok(true) => ctx.finish_item(),
            Ok(false) => {
                if let Some(state) = app.try_state::<TranscribeCudaState>() {
                    state.set_view(TranscribeCudaStateView::Idle);
                }
                let _ = app.emit(EVENT_CANCELLED, ());
                return;
            }
            Err(err) => {
                emit_error(&app, spec.id, err);
                return;
            }
        }
    }

    if ctx.is_cancelled() {
        if let Some(state) = app.try_state::<TranscribeCudaState>() {
            state.set_view(TranscribeCudaStateView::Idle);
        }
        let _ = app.emit(EVENT_CANCELLED, ());
        return;
    }

    ctx.set_item("transcribe-cuda");
    ctx.emit(TranscribeCudaPhase::Extracting, None);
    let checking_progress = ctx.snapshot(TranscribeCudaPhase::CheckingEngine, None);
    let app_for_check = app.clone();
    let tm_for_replace = Arc::clone(&tm);
    let app_data_for_install = app_data.clone();

    let install_result = tauri::async_runtime::spawn_blocking(move || {
        install_unpacked_package(
            &app_data_for_install,
            reuses_translate_cudart,
            || publish_progress(&app_for_check, checking_progress),
            || tm_for_replace.unload_and_wait(),
        )
    })
    .await
    .map_err(|e| SetupError::new(ErrorKind::Other, e.to_string()))
    .and_then(|r| r);

    if ctx.is_cancelled() {
        if install_result.is_ok() {
            let _ = std::fs::remove_dir_all(catalog::cuda_dir(&app_data));
        }
        if let Some(state) = app.try_state::<TranscribeCudaState>() {
            state.set_view(TranscribeCudaStateView::Idle);
        }
        let _ = app.emit(EVENT_CANCELLED, ());
        return;
    }

    match install_result {
        Ok(cuda_devices) => {
            let mut settings = get_settings(&app);
            settings.transcribe_cuda_enabled = true;
            write_settings(&app, settings);
            tm.refresh_cuda_backend();
            info!(
                "Transcribe CUDA backend installed and verified ({:?})",
                cuda_devices
            );
            if let Some(state) = app.try_state::<TranscribeCudaState>() {
                state.set_view(TranscribeCudaStateView::Idle);
            }
            let _ = app.emit(EVENT_DONE, TranscribeCudaDone { cuda_devices });
        }
        Err(err) => {
            let item = ctx.current_item();
            emit_error(&app, &item, err);
        }
    }
}

fn emit_error(app: &AppHandle, item: &str, err: SetupError) {
    warn!(
        "Transcribe CUDA setup error ({:?}) on {}: {}",
        err.kind, item, err.message
    );
    if let Some(state) = app.try_state::<TranscribeCudaState>() {
        state.set_view(TranscribeCudaStateView::Error {
            item: item.to_string(),
            kind: err.kind,
            message: err.message.clone(),
        });
    }
    let _ = app.emit(
        EVENT_ERROR,
        TranscribeCudaErrorEvent {
            item: item.to_string(),
            kind: err.kind,
            message: err.message,
        },
    );
}

#[tauri::command]
#[specta::specta]
pub fn transcribe_cuda_plan(
    app: AppHandle,
    state: tauri::State<'_, TranscribeCudaState>,
    tm: tauri::State<'_, Arc<TranscriptionManager>>,
) -> Result<TranscribeCudaPlan, String> {
    let app_data = crate::portable::app_data_dir(&app)
        .map_err(|e| format!("Failed to resolve app data directory: {e}"))?;
    let supported = catalog::is_platform_supported();
    let gpu = if supported { detect_nvidia_gpu() } else { None };
    let installed = catalog::is_installed(&app_data);
    let enabled = get_settings(&app).transcribe_cuda_enabled;
    let reuses_translate_cudart =
        catalog::has_runtime_dlls(&catalog::translate_cudart_dir(&app_data));
    let cudart = catalog::cudart_item();
    let (download_total_bytes, required_space_bytes) =
        compute_plan_metrics(reuses_translate_cudart, CUDA_PACKAGE_SIZE, cudart.size);
    let installed_bytes = if installed {
        dir_size_bytes(&catalog::cuda_dir(&app_data))
    } else {
        0
    };

    Ok(TranscribeCudaPlan {
        supported,
        package_configured: catalog::is_package_configured(),
        nvidia: gpu.is_some(),
        gpu_name: gpu.as_ref().map(|(n, _)| n.clone()),
        gpu_vram_mib: gpu.map(|(_, m)| m),
        installed,
        enabled,
        cuda_fallback_active: tm.is_cuda_unavailable(),
        reuses_translate_cudart,
        download_total_bytes,
        required_space_bytes,
        free_space_bytes: install::free_bytes(&app_data),
        partial_bytes: partial_bytes_in(&app_data),
        installed_bytes,
        transcribe_version: TRANSCRIBE_CPP_VERSION.to_string(),
        state: state.view(),
    })
}

#[tauri::command]
#[specta::specta]
pub fn transcribe_cuda_install(
    app: AppHandle,
    state: tauri::State<'_, TranscribeCudaState>,
    tm: tauri::State<'_, Arc<TranscriptionManager>>,
) -> Result<(), String> {
    if !catalog::is_platform_supported() {
        return Err("CUDA transcription backend is only supported on Windows x64".to_string());
    }
    if !catalog::is_package_configured() {
        return Err(
            "CUDA transcription package metadata is not configured in this build yet".to_string(),
        );
    }
    if detect_nvidia_gpu().is_none() {
        return Err("No NVIDIA GPU was detected on this computer".to_string());
    }
    if state
        .running
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("CUDA installation is already in progress".to_string());
    }

    let token = CancellationToken::new();
    *state.token.lock().unwrap_or_else(|e| e.into_inner()) = Some(token.clone());
    let tm_arc = Arc::clone(tm.inner());
    tauri::async_runtime::spawn(run_install(app, tm_arc, token));
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn transcribe_cuda_cancel(state: tauri::State<'_, TranscribeCudaState>) -> Result<(), String> {
    if let Some(token) = state.token.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        token.cancel();
    }
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn transcribe_cuda_discard(
    app: AppHandle,
    state: tauri::State<'_, TranscribeCudaState>,
) -> Result<(), String> {
    if state.is_running() {
        return Err("Cannot discard while CUDA installation is running".to_string());
    }
    let app_data = crate::portable::app_data_dir(&app)
        .map_err(|e| format!("Failed to resolve app data directory: {e}"))?;
    cleanup_downloads_and_temps(&app_data);
    state.set_view(TranscribeCudaStateView::Idle);
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub async fn transcribe_cuda_set_enabled(
    app: AppHandle,
    tm: tauri::State<'_, Arc<TranscriptionManager>>,
    enabled: bool,
) -> Result<(), String> {
    tm.ensure_model_unlocked()?;
    let mut settings = get_settings(&app);
    settings.transcribe_cuda_enabled = enabled;
    write_settings(&app, settings);
    let tm_clone = Arc::clone(&tm);
    tauri::async_runtime::spawn_blocking(move || tm_clone.refresh_cuda_backend())
        .await
        .map_err(|e| format!("Failed to update CUDA backend: {e}"))?;
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub async fn transcribe_cuda_uninstall(
    app: AppHandle,
    state: tauri::State<'_, TranscribeCudaState>,
    tm: tauri::State<'_, Arc<TranscriptionManager>>,
) -> Result<(), String> {
    if state.is_running() {
        return Err("Cannot uninstall while CUDA installation is running".to_string());
    }
    tm.ensure_model_unlocked()?;
    let app_data = crate::portable::app_data_dir(&app)
        .map_err(|e| format!("Failed to resolve app data directory: {e}"))?;

    let tm_clone = Arc::clone(&tm);
    let app_data_clone = app_data.clone();
    let remove_result = tauri::async_runtime::spawn_blocking(move || {
        // Release any open DLL handles held by the transcription worker first.
        tm_clone.disable_cuda_and_wait_unload();

        let dir = catalog::cuda_dir(&app_data_clone);
        let res = if dir.exists() {
            std::fs::remove_dir_all(&dir)
                .map_err(|e| format!("Failed to remove {}: {e}", dir.display()))
        } else {
            Ok(())
        };
        if res.is_ok() {
            cleanup_downloads_and_temps(&app_data_clone);
        }
        // Re-sync backend state whether removal succeeded or failed.
        tm_clone.refresh_cuda_backend();
        res
    })
    .await
    .map_err(|e| format!("Failed to uninstall CUDA backend: {e}"))?;

    remove_result?;
    state.set_view(TranscribeCudaStateView::Idle);
    info!("Transcribe CUDA backend uninstalled");
    Ok(())
}

#[tauri::command]
#[specta::specta]
pub fn transcribe_cuda_dismiss_error(
    state: tauri::State<'_, TranscribeCudaState>,
) -> Result<(), String> {
    if !state.is_running() {
        state.set_view(TranscribeCudaStateView::Idle);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "seltranslate_cuda_mgr_{label}_{}_{nanos}",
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

    fn write_stub(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, bytes).expect("write stub");
    }

    #[test]
    fn link_or_copy_runtime_dlls_survives_source_removal() {
        let tmp = TempDir::new("link_copy");
        let src = tmp.0.join("translate_cuda");
        let dst = tmp.0.join("transcribe_cuda");
        for dll in CUDA_RUNTIME_DLLS {
            write_stub(&src.join(dll), b"cuda-dll-payload");
        }

        link_or_copy_runtime_dlls(&src, &dst).expect("link or copy");
        assert!(catalog::has_runtime_dlls(&dst));

        // Removing the source engine must leave the transcription copy intact.
        fs::remove_dir_all(&src).expect("remove source dir");
        assert!(catalog::has_runtime_dlls(&dst));
        for dll in CUDA_RUNTIME_DLLS {
            assert_eq!(fs::read(dst.join(dll)).unwrap(), b"cuda-dll-payload");
        }
    }

    #[test]
    fn find_file_dir_handles_root_nested_missing_and_duplicate() {
        let tmp = TempDir::new("find_file");

        // Missing
        assert!(find_file_dir(&tmp.0, GGML_CUDA_DLL).is_err());

        // Root
        let root_case = tmp.0.join("root_case");
        write_stub(&root_case.join(GGML_CUDA_DLL), b"dll");
        assert_eq!(
            find_file_dir(&root_case, GGML_CUDA_DLL).unwrap(),
            root_case
        );

        // Nested 1 level
        let nested_case = tmp.0.join("nested_case");
        write_stub(&nested_case.join("bin").join(GGML_CUDA_DLL), b"dll");
        assert_eq!(
            find_file_dir(&nested_case, GGML_CUDA_DLL).unwrap(),
            nested_case.join("bin")
        );

        // Duplicate -> error
        let dup_case = tmp.0.join("dup_case");
        write_stub(&dup_case.join("a").join(GGML_CUDA_DLL), b"dll");
        write_stub(&dup_case.join("b").join(GGML_CUDA_DLL), b"dll");
        assert!(find_file_dir(&dup_case, GGML_CUDA_DLL).is_err());
    }

    #[test]
    fn compute_plan_metrics_reflects_translate_cudart_reuse() {
        let (dl_reuse, space_reuse) = compute_plan_metrics(true, 100, 400);
        let (dl_fresh, space_fresh) = compute_plan_metrics(false, 100, 400);

        assert_eq!(dl_reuse, 100);
        assert_eq!(dl_fresh, 500);
        assert_eq!(space_reuse, UNPACKED_GGML_CUDA_BYTES + SPACE_MARGIN);
        assert_eq!(
            space_fresh,
            UNPACKED_GGML_CUDA_BYTES + UNPACKED_CUDART_BYTES + SPACE_MARGIN
        );
    }

    #[test]
    fn partial_bytes_and_cleanup_leave_installed_dir_intact() {
        let tmp = TempDir::new("cleanup");
        let installed_dll = catalog::cuda_dir(&tmp.0).join(GGML_CUDA_DLL);
        write_stub(&installed_dll, b"installed");

        let partial = catalog::partial_path(&tmp.0, CUDA_PACKAGE_FILE);
        write_stub(&partial, b"12345");
        let temp_dir = catalog::cuda_root(&tmp.0).join(".tmp-abcd1234");
        write_stub(&temp_dir.join("junk"), b"x");
        let old_dir = catalog::cuda_root(&tmp.0).join(".old-efgh5678");
        write_stub(&old_dir.join("old"), b"y");

        assert_eq!(partial_bytes_in(&tmp.0), 5);
        cleanup_downloads_and_temps(&tmp.0);
        assert_eq!(partial_bytes_in(&tmp.0), 0);
        assert!(!temp_dir.exists());
        assert!(!old_dir.exists());
        assert!(installed_dll.is_file());
    }
}
