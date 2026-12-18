//! SelTranslate Agent-First headless CLI for `--transcribe-file`,
//! `--list-devices`, and `--list-models`.
//!
//! I/O contract:
//! - `stdout` carries only clean structured results (JSON, JSONL, or plain text).
//! - `stderr` carries all logs, progress lines, warnings, and hints.
//! - Exit codes:
//!   - `0`: all inputs succeeded
//!   - `1`: runtime / engine / I/O failure
//!   - `2`: invalid CLI usage, bad input, or `--strict-timestamps` mismatch
//!   - `3`: partial success in batch mode (some files succeeded, some failed)

pub mod format;
pub mod media;
pub mod merge;

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;
use tauri::{AppHandle, Manager};

use crate::cli::CliArgs;
use crate::engine_supervisor::LoadedInfo;
use crate::managers::model::ModelManager;
use crate::managers::transcription::{
    describe_compute_devices, list_compute_devices, TranscriptionManager,
};
use crate::settings::{get_settings, TranscribeAcceleratorSetting};

use format::{format_plain_timestamp, format_srt, format_vtt, resolve_subtitle_paths, write_subtitle_file};
use media::decode_media;
use merge::{
    merge_chunk_timings, plan_timestamp_request, timestamp_kind_str, CliWarning,
    RequestedTimestamps, TimedSegment, TimedWord,
};

pub const EXIT_OK: i32 = 0;
pub const EXIT_RUNTIME_ERROR: i32 = 1;
pub const EXIT_USAGE_OR_INPUT: i32 = 2;
pub const EXIT_PARTIAL_FAILURE: i32 = 3;

#[derive(Debug, Clone, Serialize)]
struct CliError {
    code: String,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    suggestion: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct SubtitleOutputs {
    #[serde(skip_serializing_if = "Option::is_none")]
    srt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vtt: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct FileTranscriptionOutput {
    ok: bool,
    file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    variant: Option<String>,
    requested_device: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    bound_backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bound_device: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    on_gpu: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decoder: Option<String>,
    audio_secs: f64,
    decode_ms: u64,
    load_ms: u64,
    model_reloaded: bool,
    transcribe_ms: Vec<u64>,
    best_ms: u64,
    rtf: f64,
    chunks: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<String>,
    text: String,
    requested_timestamps: RequestedTimestamps,
    #[serde(skip_serializing_if = "Option::is_none")]
    timestamp_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    segments: Option<Vec<TimedSegment>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<TimedWord>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    outputs: Option<SubtitleOutputs>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<CliWarning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<CliError>,
}

#[derive(Debug, Clone, Serialize)]
struct BatchSummary {
    total: usize,
    succeeded: usize,
    failed: usize,
    total_audio_secs: f64,
    total_load_ms: u64,
    total_decode_ms: u64,
    total_transcribe_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
struct BatchOutput {
    ok: bool,
    results: Vec<FileTranscriptionOutput>,
    summary: BatchSummary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FailureKind {
    InputOrUsage,
    Runtime,
}

/// Main entry point for headless CLI invocations.
pub fn run(app: &AppHandle, args: &CliArgs) -> i32 {
    if args.json && args.jsonl {
        emit_top_level_error(
            args,
            "conflicting_flags",
            "Cannot use --json and --jsonl together.",
            Some("Use --json for a single JSON document, or --jsonl for one JSON line per file."),
        );
        return EXIT_USAGE_OR_INPUT;
    }

    if args.out.is_some() && args.out_dir.is_some() {
        emit_top_level_error(
            args,
            "conflicting_flags",
            "Cannot use --out and --out-dir together.",
            Some("Pass --out for a single output path or --out-dir for an output directory."),
        );
        return EXIT_USAGE_OR_INPUT;
    }

    let has_inputs = !args.transcribe_file.is_empty() || args.input_list.is_some();

    if args.list_devices {
        let code = handle_list_devices(app, args);
        if code != EXIT_OK || (!has_inputs && !args.list_models) {
            return code;
        }
    }

    if args.list_models {
        let code = handle_list_models(app, args);
        if code != EXIT_OK || !has_inputs {
            return code;
        }
    }

    if !has_inputs {
        return EXIT_OK;
    }

    let inputs = match collect_input_paths(args) {
        Ok(paths) if !paths.is_empty() => paths,
        Ok(_) => {
            emit_top_level_error(
                args,
                "no_inputs",
                "No input media files were provided.",
                Some("Pass one or more files with -f/--transcribe-file or via --input-list."),
            );
            return EXIT_USAGE_OR_INPUT;
        }
        Err(err) => {
            emit_top_level_error(
                args,
                &err.code,
                &err.message,
                err.suggestion.as_deref(),
            );
            return EXIT_USAGE_OR_INPUT;
        }
    };

    run_batch_transcription(app, args, &inputs)
}

fn handle_list_devices(app: &AppHandle, args: &CliArgs) -> i32 {
    let tm = app.state::<Arc<TranscriptionManager>>();
    if args.json || args.jsonl {
        let devices = match list_compute_devices(&tm) {
            Ok(d) => d,
            Err(e) => {
                emit_top_level_error(
                    args,
                    "list_devices_failed",
                    &e.to_string(),
                    None,
                );
                return EXIT_RUNTIME_ERROR;
            }
        };
        let rows: Vec<serde_json::Value> = devices
            .iter()
            .map(|d| {
                serde_json::json!({
                    "index": d.index,
                    "kind": d.kind,
                    "name": d.name,
                    "description": d.description,
                    "label": d.label(),
                    "device_type": d.device_type,
                    "is_gpu": d.is_gpu(),
                    "vram_mb": d.memory_total / (1024 * 1024),
                    "device_id": d.device_id,
                    "device_uuid": d.device_uuid,
                    "key": d.key,
                })
            })
            .collect();
        if args.jsonl {
            for row in rows {
                if let Ok(line) = serde_json::to_string(&row) {
                    println!("{}", line);
                }
            }
        } else {
            match serde_json::to_string_pretty(&rows) {
                Ok(s) => println!("{}", s),
                Err(e) => {
                    eprintln!("error: failed to serialize devices: {}", e);
                    return EXIT_RUNTIME_ERROR;
                }
            }
        }
        return EXIT_OK;
    }

    let devices = match describe_compute_devices(&tm) {
        Ok(devices) => devices,
        Err(e) => {
            eprintln!("error: {}", e);
            return EXIT_RUNTIME_ERROR;
        }
    };
    if devices.is_empty() {
        println!("No transcribe-cpp compute devices registered.");
    } else {
        println!("transcribe-cpp compute devices:");
        for d in &devices {
            println!("  {}", d);
        }
    }
    EXIT_OK
}

fn handle_list_models(app: &AppHandle, args: &CliArgs) -> i32 {
    let model_manager = app.state::<Arc<ModelManager>>();
    let models = model_manager.get_available_models();
    if args.jsonl {
        for m in &models {
            if let Ok(line) = serde_json::to_string(m) {
                println!("{}", line);
            }
        }
        return EXIT_OK;
    }
    if args.json {
        match serde_json::to_string_pretty(&models) {
            Ok(s) => println!("{}", s),
            Err(e) => {
                eprintln!("error: failed to serialize models: {}", e);
                return EXIT_RUNTIME_ERROR;
            }
        }
        return EXIT_OK;
    }
    if models.is_empty() {
        println!("No models available.");
    } else {
        println!("Available models (✓ = installed):");
        let width = models.iter().map(|m| m.id.len()).max().unwrap_or(0);
        for m in &models {
            let mark = if m.is_downloaded { "✓" } else { " " };
            let rec = if m.is_recommended {
                "  [recommended]"
            } else {
                ""
            };
            println!(
                "  {}  {:<width$}  {}{}",
                mark,
                m.id,
                m.name,
                rec,
                width = width
            );
        }
    }
    EXIT_OK
}

fn collect_input_paths(args: &CliArgs) -> Result<Vec<PathBuf>, CliError> {
    let mut paths = args.transcribe_file.clone();
    if let Some(list_path) = &args.input_list {
        let content = if list_path == Path::new("-") {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf).map_err(|e| CliError {
                code: "input_list_read_failed".to_string(),
                message: format!("Failed to read input list from stdin: {}", e),
                suggestion: Some("Pipe one file path per line into stdin.".to_string()),
            })?;
            buf
        } else {
            fs::read_to_string(list_path).map_err(|e| CliError {
                code: "input_list_read_failed".to_string(),
                message: format!(
                    "Failed to read input list '{}': {}",
                    list_path.display(),
                    e
                ),
                suggestion: Some("Verify that the --input-list file exists and is UTF-8 text.".to_string()),
            })?
        };
        paths.extend(parse_input_list_content(&content));
    }
    Ok(paths)
}

/// Parse newline-separated media paths, skipping blank lines and `#` comments
/// and stripping matching surrounding quotes.
pub(crate) fn parse_input_list_content(content: &str) -> Vec<PathBuf> {
    content
        .lines()
        .filter_map(|raw| {
            let trimmed = raw.trim().trim_start_matches('\u{feff}');
            if trimmed.is_empty() || trimmed.starts_with('#') {
                return None;
            }
            let unquoted = if (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
                || (trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2)
            {
                &trimmed[1..trimmed.len() - 1]
            } else {
                trimmed
            };
            if unquoted.is_empty() {
                None
            } else {
                Some(PathBuf::from(unquoted))
            }
        })
        .collect()
}

fn requested_timestamps_from_args(args: &CliArgs) -> RequestedTimestamps {
    if args.word_timestamps {
        RequestedTimestamps::Word
    } else if args.timestamps || args.srt || args.vtt {
        RequestedTimestamps::Segment
    } else {
        RequestedTimestamps::None
    }
}

fn cpu_fallback_warning(
    info: &LoadedInfo,
    device_index: Option<usize>,
    accelerator: TranscribeAcceleratorSetting,
) -> Option<CliWarning> {
    if !info.on_gpu && device_index.is_none() && accelerator != TranscribeAcceleratorSetting::Cpu {
        Some(CliWarning {
            code: "cpu_fallback".to_string(),
            message: format!(
                "Model bound to CPU ({} / {}) instead of GPU.",
                info.backend, info.device
            ),
            suggestion: "Run --list-devices to inspect available GPUs and pass --device-index <N> to pin a GPU explicitly.".to_string(),
        })
    } else {
        None
    }
}

fn run_batch_transcription(app: &AppHandle, args: &CliArgs, inputs: &[PathBuf]) -> i32 {
    let tm = app.state::<Arc<TranscriptionManager>>();
    let app_settings = get_settings(app);
    let file_settings = crate::file_transcription::settings::load(app);
    let requested_ts = requested_timestamps_from_args(args);
    let requested_device = match args.device_index {
        Some(idx) => format!("index {}", idx),
        None => "settings".to_string(),
    };
    let is_batch = inputs.len() > 1;
    let runs = args.repeat.unwrap_or(1).max(1);

    // When `--model` is omitted and `auto_select_by_language` is on with
    // overrides, the model is resolved per file after decoding; otherwise we
    // resolve and load the model once into VRAM for the entire batch.
    let auto_model_per_file = args.model.is_none()
        && crate::file_transcription::settings::needs_language_detection(&file_settings, None);

    let mut loaded_model_id: Option<String> = None;
    let mut loaded_info: Option<LoadedInfo> = None;
    let mut initial_load_ms: u64 = 0;
    let mut total_load_ms: u64 = 0;
    let mut cpu_warning_logged = false;

    if !auto_model_per_file {
        let model_id = args
            .model
            .clone()
            .or_else(|| crate::file_transcription::resolve_model_for_job(app, &tm, &[], None))
            .unwrap_or_else(|| app_settings.selected_model.clone());
        if model_id.is_empty() {
            emit_top_level_error(
                args,
                "no_model_selected",
                "No model selected.",
                Some("Pass --model <id> (run --list-models to see installed models) or select a model in the app."),
            );
            return EXIT_USAGE_OR_INPUT;
        }
        let load_start = Instant::now();
        if let Err(e) = tm.load_model_with_device(&model_id, args.device_index) {
            emit_top_level_error(
                args,
                "model_load_failed",
                &format!("Failed to load model '{}': {}", model_id, e),
                Some("Check that the model is installed via --list-models and that the compute device is available via --list-devices."),
            );
            return EXIT_RUNTIME_ERROR;
        }
        initial_load_ms = load_start.elapsed().as_millis() as u64;
        total_load_ms += initial_load_ms;
        loaded_info = tm.loaded_info();
        loaded_model_id = Some(model_id);

        if let Some(info) = &loaded_info {
            eprintln!(
                "loaded model={} backend={} device=\"{}\" on_gpu={} max_timestamps={} load={}ms",
                loaded_model_id.as_deref().unwrap_or("?"),
                info.backend,
                info.device,
                info.on_gpu,
                timestamp_kind_str(info.capabilities.max_timestamp_kind),
                initial_load_ms,
            );
            if let Some(w) = cpu_fallback_warning(info, args.device_index, app_settings.transcribe_accelerator) {
                print_warning_stderr(&w);
                cpu_warning_logged = true;
            }
        }
    }

    let mut results: Vec<FileTranscriptionOutput> = Vec::with_capacity(inputs.len());
    let mut used_stems: HashMap<PathBuf, usize> = HashMap::new();
    let mut succeeded = 0usize;
    let mut failed = 0usize;
    let mut failure_kinds: Vec<FailureKind> = Vec::new();
    let mut total_audio_secs = 0.0f64;
    let mut total_decode_ms = 0u64;
    let mut total_transcribe_ms = 0u64;

    for (idx, path) in inputs.iter().enumerate() {
        let file_label = path.display().to_string();
        let step_tag = format!("[{}/{}]", idx + 1, inputs.len());

        // Validate/resolve subtitle paths up front.
        let subtitle_targets = match resolve_subtitle_paths(
            path,
            args.srt,
            args.vtt,
            args.out.as_deref(),
            args.out_dir.as_deref(),
            is_batch,
            &mut used_stems,
        ) {
            Ok(t) => t,
            Err(msg) => {
                let err = CliError {
                    code: "invalid_output_path".to_string(),
                    message: msg,
                    suggestion: Some("Use --out-dir <DIR> when transcribing multiple files.".to_string()),
                };
                let row = failed_file_output(
                    &file_label,
                    loaded_model_id.clone(),
                    loaded_info.as_ref(),
                    &requested_device,
                    requested_ts,
                    err,
                );
                record_and_emit_failure(args, &step_tag, row, &mut results, &mut failed, &mut failure_kinds, FailureKind::InputOrUsage);
                if args.fail_fast {
                    break;
                }
                continue;
            }
        };

        // Decode audio/video to 16 kHz mono PCM.
        let decoded = match decode_media(path, !args.no_ffmpeg) {
            Ok(d) => d,
            Err(e) => {
                let err = CliError {
                    code: e.code.to_string(),
                    message: e.message,
                    suggestion: Some(e.suggestion),
                };
                let kind = if e.code == "file_not_found" || e.code == "unsupported_media" {
                    FailureKind::InputOrUsage
                } else {
                    FailureKind::Runtime
                };
                let row = failed_file_output(
                    &file_label,
                    loaded_model_id.clone(),
                    loaded_info.as_ref(),
                    &requested_device,
                    requested_ts,
                    err,
                );
                record_and_emit_failure(args, &step_tag, row, &mut results, &mut failed, &mut failure_kinds, kind);
                if args.fail_fast {
                    break;
                }
                continue;
            }
        };

        let audio_secs = decoded.samples.len() as f64 / 16_000.0;
        let decode_ms = decoded.decode_ms;
        let decoder_name = decoded.decoder.as_str().to_string();
        total_audio_secs += audio_secs;
        total_decode_ms += decode_ms;

        // Resolve/load model if per-file language auto-selection is enabled, or
        // reload if the engine unexpectedly dropped.
        let mut file_load_ms = if idx == 0 && !auto_model_per_file {
            initial_load_ms
        } else {
            0
        };
        let mut model_reloaded = idx == 0 && !auto_model_per_file;

        let target_model_id = if auto_model_per_file {
            let resolved = crate::file_transcription::resolve_model_for_job(
                app,
                &tm,
                &decoded.samples,
                None,
            )
            .unwrap_or_else(|| app_settings.selected_model.clone());
            if resolved.is_empty() {
                let err = CliError {
                    code: "no_model_selected".to_string(),
                    message: "No model selected for file transcription.".to_string(),
                    suggestion: Some("Pass --model <id> or configure a default model in Settings.".to_string()),
                };
                let row = failed_file_output(
                    &file_label,
                    None,
                    None,
                    &requested_device,
                    requested_ts,
                    err,
                );
                record_and_emit_failure(args, &step_tag, row, &mut results, &mut failed, &mut failure_kinds, FailureKind::InputOrUsage);
                if args.fail_fast {
                    break;
                }
                continue;
            }
            resolved
        } else {
            loaded_model_id.clone().unwrap_or_default()
        };

        let needs_load =
            loaded_model_id.as_deref() != Some(target_model_id.as_str()) || !tm.is_model_loaded();
        if needs_load {
            let load_start = Instant::now();
            if let Err(e) = tm.load_model_with_device(&target_model_id, args.device_index) {
                let err = CliError {
                    code: "model_load_failed".to_string(),
                    message: format!("Failed to load model '{}': {}", target_model_id, e),
                    suggestion: Some("Check installed models via --list-models and compute devices via --list-devices.".to_string()),
                };
                let row = failed_file_output(
                    &file_label,
                    Some(target_model_id),
                    loaded_info.as_ref(),
                    &requested_device,
                    requested_ts,
                    err,
                );
                record_and_emit_failure(args, &step_tag, row, &mut results, &mut failed, &mut failure_kinds, FailureKind::Runtime);
                if args.fail_fast {
                    break;
                }
                continue;
            }
            file_load_ms = load_start.elapsed().as_millis() as u64;
            total_load_ms += file_load_ms;
            model_reloaded = true;
            loaded_info = tm.loaded_info();
            loaded_model_id = Some(target_model_id.clone());
            cpu_warning_logged = false;
            if let Some(info) = &loaded_info {
                eprintln!(
                    "{} switched model={} backend={} device=\"{}\" on_gpu={} load={}ms",
                    step_tag, target_model_id, info.backend, info.device, info.on_gpu, file_load_ms
                );
            }
        }

        let max_supported_ts = loaded_info
            .as_ref()
            .map(|i| i.capabilities.max_timestamp_kind)
            .unwrap_or(transcribe_cpp::TimestampKind::Auto);
        let (run_ts_kind, mut pre_warnings, pre_mismatch) =
            plan_timestamp_request(requested_ts, max_supported_ts, &target_model_id);

        if let Some(info) = &loaded_info {
            if let Some(w) = cpu_fallback_warning(info, args.device_index, app_settings.transcribe_accelerator) {
                if !cpu_warning_logged {
                    print_warning_stderr(&w);
                    cpu_warning_logged = true;
                }
                pre_warnings.push(w);
            }
        }

        if args.strict_timestamps && pre_mismatch {
            let primary = pre_warnings
                .iter()
                .find(|w| w.code != "cpu_fallback")
                .cloned()
                .unwrap_or(CliWarning {
                    code: "timestamps_unsupported".to_string(),
                    message: format!("Model '{}' cannot produce requested timestamps.", target_model_id),
                    suggestion: "Pick a timestamp-capable model via --model or omit --strict-timestamps.".to_string(),
                });
            let err = CliError {
                code: primary.code,
                message: primary.message,
                suggestion: Some(primary.suggestion),
            };
            let row = failed_file_output(
                &file_label,
                Some(target_model_id),
                loaded_info.as_ref(),
                &requested_device,
                requested_ts,
                err,
            );
            record_and_emit_failure(args, &step_tag, row, &mut results, &mut failed, &mut failure_kinds, FailureKind::InputOrUsage);
            if args.fail_fast {
                break;
            }
            continue;
        }

        // Run inference (keeping model hot in VRAM across repeats and batch files).
        let mut samples = decoded.samples;
        let mut times_ms: Vec<u64> = Vec::with_capacity(runs);
        let mut last_outcome = None;
        let mut run_error: Option<String> = None;

        for r in 0..runs {
            if !tm.is_model_loaded() {
                if let Err(e) = tm.load_model_with_device(&target_model_id, args.device_index) {
                    run_error = Some(format!("reload before run {} failed: {}", r + 1, e));
                    break;
                }
            }
            let pcm = if r + 1 == runs {
                std::mem::take(&mut samples)
            } else {
                samples.clone()
            };
            let t = Instant::now();
            match tm.transcribe_detailed(pcm, run_ts_kind, args.language.as_deref(), true) {
                Ok(outcome) => {
                    times_ms.push(t.elapsed().as_millis() as u64);
                    last_outcome = Some(outcome);
                }
                Err(e) => {
                    run_error = Some(e.to_string());
                    break;
                }
            }
        }

        if let Some(msg) = run_error {
            let err = CliError {
                code: "transcription_failed".to_string(),
                message: format!("Transcription failed for {}: {}", file_label, msg),
                suggestion: Some("Inspect stderr logs or retry with --debug for detailed diagnostics.".to_string()),
            };
            let row = failed_file_output(
                &file_label,
                Some(target_model_id),
                loaded_info.as_ref(),
                &requested_device,
                requested_ts,
                err,
            );
            record_and_emit_failure(args, &step_tag, row, &mut results, &mut failed, &mut failure_kinds, FailureKind::Runtime);
            if args.fail_fast {
                break;
            }
            continue;
        }

        let outcome = last_outcome.expect("runs >= 1 produces outcome on Ok");
        loaded_info = Some(outcome.loaded_info.clone());

        let best_ms = times_ms.iter().copied().min().unwrap_or(0);
        total_transcribe_ms += best_ms;
        let rtf = if best_ms > 0 {
            audio_secs / (best_ms as f64 / 1000.0)
        } else {
            0.0
        };
        let chunks_count = outcome.chunks.len();

        let mut merged = merge_chunk_timings(
            &outcome.chunks,
            requested_ts,
            pre_warnings,
            pre_mismatch,
            &target_model_id,
            &outcome.text,
        );

        if args.strict_timestamps && merged.capability_mismatch {
            let primary = merged
                .warnings
                .iter()
                .find(|w| w.code != "cpu_fallback")
                .cloned()
                .unwrap_or(CliWarning {
                    code: "timestamps_unsupported".to_string(),
                    message: format!("Model '{}' did not produce the requested timestamps.", target_model_id),
                    suggestion: "Pick a timestamp-capable model via --model or omit --strict-timestamps.".to_string(),
                });
            let err = CliError {
                code: primary.code,
                message: primary.message,
                suggestion: Some(primary.suggestion),
            };
            let row = failed_file_output(
                &file_label,
                Some(target_model_id),
                loaded_info.as_ref(),
                &requested_device,
                requested_ts,
                err,
            );
            record_and_emit_failure(args, &step_tag, row, &mut results, &mut failed, &mut failure_kinds, FailureKind::InputOrUsage);
            if args.fail_fast {
                break;
            }
            continue;
        }

        // Write optional .srt / .vtt files when timed segments are available.
        let mut written_srt: Option<String> = None;
        let mut written_vtt: Option<String> = None;
        let mut io_write_err: Option<String> = None;

        if args.srt || args.vtt {
            if merged.segments.is_empty() {
                merged.warnings.push(CliWarning {
                    code: "subtitles_skipped".to_string(),
                    message: format!(
                        "Skipped writing subtitle file(s) for '{}' because no timestamp segments were produced.",
                        file_label
                    ),
                    suggestion: "Use a timestamp-capable model with --model (Whisper, Parakeet, or GigaAM) to generate .srt/.vtt files.".to_string(),
                });
            } else {
                if let Some(srt_path) = &subtitle_targets.srt {
                    let content = format_srt(&merged.segments);
                    match write_subtitle_file(srt_path, &content) {
                        Ok(()) => written_srt = Some(srt_path.display().to_string()),
                        Err(e) => io_write_err = Some(e),
                    }
                }
                if io_write_err.is_none() {
                    if let Some(vtt_path) = &subtitle_targets.vtt {
                        let content = format_vtt(&merged.segments);
                        match write_subtitle_file(vtt_path, &content) {
                            Ok(()) => written_vtt = Some(vtt_path.display().to_string()),
                            Err(e) => io_write_err = Some(e),
                        }
                    }
                }
            }
        }

        if let Some(msg) = io_write_err {
            let err = CliError {
                code: "subtitle_write_failed".to_string(),
                message: msg,
                suggestion: Some("Check write permissions for the destination path or pass a writable --out-dir.".to_string()),
            };
            let row = failed_file_output(
                &file_label,
                Some(target_model_id),
                loaded_info.as_ref(),
                &requested_device,
                requested_ts,
                err,
            );
            record_and_emit_failure(args, &step_tag, row, &mut results, &mut failed, &mut failure_kinds, FailureKind::Runtime);
            if args.fail_fast {
                break;
            }
            continue;
        }

        for w in &merged.warnings {
            if w.code == "cpu_fallback" && cpu_warning_logged {
                continue;
            }
            print_warning_stderr(w);
        }

        let info = &outcome.loaded_info;
        eprintln!(
            "{} ok file={} audio={:.2}s decode={}ms({}) transcribe={}ms({:.2}x) chunks={} backend={} device=\"{}\" warnings={}",
            step_tag,
            file_label,
            audio_secs,
            decode_ms,
            decoder_name,
            best_ms,
            rtf,
            chunks_count,
            info.backend,
            info.device,
            merged.warnings.len(),
        );

        let outputs = if written_srt.is_some() || written_vtt.is_some() {
            Some(SubtitleOutputs {
                srt: written_srt,
                vtt: written_vtt,
            })
        } else {
            None
        };

        let detected_language = outcome
            .language
            .as_ref()
            .and_then(|d| d.language.clone());

        let file_out = FileTranscriptionOutput {
            ok: true,
            file: file_label,
            model: Some(target_model_id),
            arch: (!info.arch.is_empty()).then(|| info.arch.clone()),
            variant: (!info.variant.is_empty()).then(|| info.variant.clone()),
            requested_device: requested_device.clone(),
            bound_backend: Some(info.backend.clone()),
            bound_device: Some(info.device.clone()),
            on_gpu: Some(info.on_gpu),
            decoder: Some(decoder_name),
            audio_secs,
            decode_ms,
            load_ms: file_load_ms,
            model_reloaded,
            transcribe_ms: times_ms,
            best_ms,
            rtf,
            chunks: chunks_count,
            language: detected_language,
            text: outcome.text,
            requested_timestamps: requested_ts,
            timestamp_kind: Some(timestamp_kind_str(merged.actual).to_string()),
            segments: (requested_ts != RequestedTimestamps::None).then_some(merged.segments),
            words: (requested_ts == RequestedTimestamps::Word).then_some(merged.words),
            outputs,
            warnings: merged.warnings,
            error: None,
        };

        succeeded += 1;

        if args.jsonl {
            if let Ok(line) = serde_json::to_string(&file_out) {
                println!("{}", line);
                let _ = io::stdout().flush();
            }
        } else if args.json {
            results.push(file_out);
        } else {
            print_plain_file_output(&file_out);
        }
    }

    if args.json {
        if inputs.len() == 1 && results.len() == 1 {
            if let Ok(s) = serde_json::to_string(&results[0]) {
                println!("{}", s);
            }
        } else {
            let batch = BatchOutput {
                ok: failed == 0,
                results,
                summary: BatchSummary {
                    total: inputs.len(),
                    succeeded,
                    failed,
                    total_audio_secs,
                    total_load_ms,
                    total_decode_ms,
                    total_transcribe_ms,
                },
            };
            if let Ok(s) = serde_json::to_string(&batch) {
                println!("{}", s);
            }
        }
    }

    if failed == 0 {
        EXIT_OK
    } else if succeeded > 0 {
        EXIT_PARTIAL_FAILURE
    } else if failure_kinds
        .iter()
        .all(|k| *k == FailureKind::InputOrUsage)
    {
        EXIT_USAGE_OR_INPUT
    } else {
        EXIT_RUNTIME_ERROR
    }
}

fn failed_file_output(
    file: &str,
    model: Option<String>,
    info: Option<&LoadedInfo>,
    requested_device: &str,
    requested_timestamps: RequestedTimestamps,
    error: CliError,
) -> FileTranscriptionOutput {
    FileTranscriptionOutput {
        ok: false,
        file: file.to_string(),
        model,
        arch: info.filter(|i| !i.arch.is_empty()).map(|i| i.arch.clone()),
        variant: info
            .filter(|i| !i.variant.is_empty())
            .map(|i| i.variant.clone()),
        requested_device: requested_device.to_string(),
        bound_backend: info.map(|i| i.backend.clone()),
        bound_device: info.map(|i| i.device.clone()),
        on_gpu: info.map(|i| i.on_gpu),
        decoder: None,
        audio_secs: 0.0,
        decode_ms: 0,
        load_ms: 0,
        model_reloaded: false,
        transcribe_ms: Vec::new(),
        best_ms: 0,
        rtf: 0.0,
        chunks: 0,
        language: None,
        text: String::new(),
        requested_timestamps,
        timestamp_kind: None,
        segments: None,
        words: None,
        outputs: None,
        warnings: Vec::new(),
        error: Some(error),
    }
}

fn record_and_emit_failure(
    args: &CliArgs,
    step_tag: &str,
    row: FileTranscriptionOutput,
    results: &mut Vec<FileTranscriptionOutput>,
    failed: &mut usize,
    failure_kinds: &mut Vec<FailureKind>,
    kind: FailureKind,
) {
    *failed += 1;
    failure_kinds.push(kind);
    if let Some(err) = &row.error {
        eprintln!("{} error [{}]: {}", step_tag, err.code, err.message);
        if let Some(hint) = &err.suggestion {
            eprintln!("  hint: {}", hint);
        }
    }
    if args.jsonl {
        if let Ok(line) = serde_json::to_string(&row) {
            println!("{}", line);
            let _ = io::stdout().flush();
        }
    } else if args.json {
        results.push(row);
    }
}

fn print_warning_stderr(w: &CliWarning) {
    eprintln!("warning [{}]: {}", w.code, w.message);
    if !w.suggestion.is_empty() {
        eprintln!("  hint: {}", w.suggestion);
    }
}

fn print_plain_file_output(out: &FileTranscriptionOutput) {
    println!(
        "file={} model={} device={} backend={} audio={:.2}s decode={}ms load={}ms best={}ms rtf={:.2}x",
        out.file,
        out.model.as_deref().unwrap_or("?"),
        out.requested_device,
        out.bound_backend.as_deref().unwrap_or("?"),
        out.audio_secs,
        out.decode_ms,
        out.load_ms,
        out.best_ms,
        out.rtf,
    );
    if let Some(outputs) = &out.outputs {
        if let Some(srt) = &outputs.srt {
            println!("srt: {}", srt);
        }
        if let Some(vtt) = &outputs.vtt {
            println!("vtt: {}", vtt);
        }
    }
    if let Some(segments) = &out.segments {
        if !segments.is_empty() {
            for seg in segments {
                println!(
                    "[{} --> {}] {}",
                    format_plain_timestamp(seg.start),
                    format_plain_timestamp(seg.end),
                    seg.text
                );
            }
            return;
        }
    }
    println!("text: {}", out.text);
}

fn emit_top_level_error(args: &CliArgs, code: &str, message: &str, suggestion: Option<&str>) {
    eprintln!("error [{}]: {}", code, message);
    if let Some(hint) = suggestion {
        eprintln!("  hint: {}", hint);
    }
    if args.json || args.jsonl {
        let payload = serde_json::json!({
            "ok": false,
            "error": {
                "code": code,
                "message": message,
                "suggestion": suggestion,
            }
        });
        if let Ok(line) = serde_json::to_string(&payload) {
            println!("{}", line);
            let _ = io::stdout().flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn cli_args_parses_single_and_batch_flags() {
        let single = CliArgs::try_parse_from([
            "handy",
            "-f",
            "clip.mp4",
            "--timestamps",
            "--srt",
            "--json",
        ])
        .unwrap();
        assert_eq!(single.transcribe_file, vec![PathBuf::from("clip.mp4")]);
        assert!(single.timestamps);
        assert!(single.srt);
        assert!(single.json);
        assert!(single.is_headless());

        let batch = CliArgs::try_parse_from([
            "handy",
            "-f",
            "a.mp4",
            "b.mkv",
            "-f",
            "c.m4a",
            "--language",
            "ru",
            "--word-timestamps",
            "--vtt",
            "--out-dir",
            "subs",
            "--jsonl",
            "--strict-timestamps",
            "--no-ffmpeg",
            "--fail-fast",
        ])
        .unwrap();
        assert_eq!(
            batch.transcribe_file,
            vec![
                PathBuf::from("a.mp4"),
                PathBuf::from("b.mkv"),
                PathBuf::from("c.m4a"),
            ]
        );
        assert_eq!(batch.language.as_deref(), Some("ru"));
        assert!(batch.word_timestamps);
        assert!(batch.vtt);
        assert_eq!(batch.out_dir, Some(PathBuf::from("subs")));
        assert!(batch.jsonl);
        assert!(batch.strict_timestamps);
        assert!(batch.no_ffmpeg);
        assert!(batch.fail_fast);
        assert!(batch.is_headless());
    }

    #[test]
    fn parse_input_list_skips_comments_blanks_and_strips_quotes() {
        let text = "\u{feff}# comment\n\n  \"C:\\Media\\video 1.mp4\"  \n'clip2.mkv'\nplain.wav\n";
        let paths = parse_input_list_content(text);
        assert_eq!(
            paths,
            vec![
                PathBuf::from(r"C:\Media\video 1.mp4"),
                PathBuf::from("clip2.mkv"),
                PathBuf::from("plain.wav"),
            ]
        );
    }
}
