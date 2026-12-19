//! SelTranslate Agent-First headless CLI for `--describe-image`.
//!
//! I/O contract (matches `cli_transcribe`):
//! - `stdout` carries only clean structured results (JSON, JSONL, or plain text).
//! - `stderr` carries all logs, progress lines, warnings, and hints.
//! - Every JSON / JSONL record includes `sha256` (full 64-char lowercase hex)
//!   and `sha256_prefix` (first 12 chars lowercase hex) for downstream indexing.
//! - Exit codes:
//!   - `0`: all inputs succeeded (or skipped via `--resume`)
//!   - `1`: runtime / engine / I/O failure
//!   - `2`: invalid CLI usage or bad input
//!   - `3`: partial success in batch mode (some images succeeded, some failed)

pub mod client;
pub mod preset;

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use futures_util::stream::{self, StreamExt};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Manager};

use crate::cli::CliArgs;
use crate::cli_transcribe::parse_input_list_content;
use crate::translate::llama_server::{
    base_url_for_port, chat_format_for, LlamaServer, ServerConfig, GPU_LAYERS_AUTO,
};

pub const EXIT_OK: i32 = 0;
pub const EXIT_RUNTIME_ERROR: i32 = 1;
pub const EXIT_USAGE_OR_INPUT: i32 = 2;
pub const EXIT_PARTIAL_FAILURE: i32 = 3;

pub const DEFAULT_VISION_MAX_TOKENS: u32 = 1024;
pub const DEFAULT_VISION_CTX_SIZE: u32 = 8192;
pub const DEFAULT_VISION_BATCH_SIZE: u32 = 2048;
pub const DEFAULT_VISION_UBATCH_SIZE: u32 = 2048;
const VISION_LOG_FILE: &str = "llama-server-vision.log";

#[derive(Debug, Clone, Serialize)]
pub struct CliError {
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageDescriptionOutput {
    pub ok: bool,
    pub file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256_prefix: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<String>,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parsed: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<CliError>,
}

#[derive(Debug, Clone, Serialize)]
struct VisionBatchSummary {
    total: usize,
    succeeded: usize,
    failed: usize,
    skipped: usize,
    load_ms: u64,
    total_inference_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
struct VisionBatchOutput {
    ok: bool,
    results: Vec<ImageDescriptionOutput>,
    summary: VisionBatchSummary,
}

#[derive(Debug, Default)]
pub(crate) struct ResumeIndex {
    pub hashes: HashSet<String>,
    pub paths: HashSet<String>,
}

impl ResumeIndex {
    pub fn contains(&self, sha256: Option<&str>, path: &Path) -> bool {
        if let Some(h) = sha256 {
            if self.hashes.contains(&h.to_ascii_lowercase()) {
                return true;
            }
        }
        let norm = normalize_path_key(path);
        self.paths.contains(&norm)
    }
}

fn normalize_path_key(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

/// Resolve a potentially relative path against the current working directory
/// without calling `fs::canonicalize` (which adds a `\\?\` prefix on Windows).
fn absolutize_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

fn needs_leading_newline(path: &Path) -> bool {
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    if meta.len() == 0 {
        return false;
    }
    use std::io::{Read as _, Seek as _, SeekFrom};
    if file.seek(SeekFrom::End(-1)).is_err() {
        return false;
    }
    let mut last = [0u8; 1];
    matches!(file.read_exact(&mut last), Ok(()) if last[0] != b'\n')
}

/// Compute lowercase SHA-256 hex (64 chars) and its 12-char prefix.
pub fn compute_sha256(bytes: &[u8]) -> (String, String) {
    let digest = Sha256::digest(bytes);
    format_sha256_digest(&digest)
}

fn format_sha256_digest(digest: &[u8]) -> (String, String) {
    let mut full = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut full, "{b:02x}");
    }
    let prefix = full[..12].to_string();
    (full, prefix)
}

/// Stream-hash a file without retaining its bytes in memory.
fn hash_file_streaming(path: &Path) -> io::Result<(u64, String, String)> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_bytes: u64 = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total_bytes = total_bytes.saturating_add(n as u64);
    }
    let digest = hasher.finalize();
    let (full, prefix) = format_sha256_digest(&digest);
    Ok((total_bytes, full, prefix))
}

/// Compute total `llama-server` `-c` context size scaled for parallel `--slots`.
fn compute_vision_ctx_size(slots: u32, max_tokens: u32, image_max_tokens: Option<u32>) -> u32 {
    let image_budget = image_max_tokens.unwrap_or(2048);
    let min_per_slot = max_tokens
        .saturating_add(image_budget)
        .saturating_add(1024)
        .max(4096);
    let total = if slots <= 1 {
        min_per_slot.max(DEFAULT_VISION_CTX_SIZE)
    } else {
        min_per_slot.saturating_mul(slots)
    };
    total.min(32768)
}

/// Auto-discover a matching `mmproj*.gguf` in the same directory as `model_path`.
pub fn find_mmproj_for_model(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.parent().map(|d| {
        if d.as_os_str().is_empty() {
            Path::new(".")
        } else {
            d
        }
    })?;
    let entries = fs::read_dir(dir).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_mmproj_gguf(p))
        .collect();
    candidates.sort();

    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        return candidates.into_iter().next();
    }

    let model_tokens = filename_tokens(model_path);
    candidates
        .into_iter()
        .max_by_key(|cand| {
            let cand_tokens = filename_tokens(cand);
            let overlap = model_tokens
                .iter()
                .filter(|t| cand_tokens.contains(*t))
                .count();
            (overlap, std::cmp::Reverse(cand.clone()))
        })
}

pub fn is_mmproj_gguf(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".gguf") && lower.contains("mmproj")
}

fn filename_tokens(path: &Path) -> HashSet<String> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    stem.split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .filter(|t| !t.is_empty() && *t != "mmproj" && *t != "gguf" && *t != "f16" && *t != "bf16")
        .map(String::from)
        .collect()
}

/// Load completed `sha256` hashes and `file` paths from an existing JSONL `--out` file.
pub(crate) fn load_resume_index(path: &Path) -> Result<ResumeIndex, CliError> {
    if !path.exists() {
        return Ok(ResumeIndex::default());
    }
    let file = fs::File::open(path).map_err(|e| CliError {
        code: "resume_read_failed".into(),
        message: format!("Failed to read --out file '{}' for --resume: {e}", path.display()),
        suggestion: Some("Check file permissions or remove the corrupted output file.".into()),
    })?;
    let mut index = ResumeIndex::default();
    for line in BufReader::new(file).lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };
        let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        // Only skip items that succeeded previously.
        if val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            continue;
        }
        if let Some(hash) = val.get("sha256").and_then(|v| v.as_str()) {
            if !hash.is_empty() {
                index.hashes.insert(hash.to_ascii_lowercase());
            }
        }
        if let Some(file_str) = val.get("file").and_then(|v| v.as_str()) {
            if !file_str.is_empty() {
                index.paths.insert(normalize_path_key(Path::new(file_str)));
            }
        }
    }
    Ok(index)
}

fn collect_image_paths(args: &CliArgs) -> Result<Vec<PathBuf>, CliError> {
    let mut paths = args.describe_image.clone();
    if let Some(list_path) = &args.input_list {
        let content = if list_path == Path::new("-") {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf).map_err(|e| CliError {
                code: "input_list_read_failed".into(),
                message: format!("Failed to read input list from stdin: {e}"),
                suggestion: Some("Pipe one image path per line into stdin.".into()),
            })?;
            buf
        } else {
            fs::read_to_string(list_path).map_err(|e| CliError {
                code: "input_list_read_failed".into(),
                message: format!("Failed to read input list '{}': {e}", list_path.display()),
                suggestion: Some(
                    "Verify that the --input-list file exists and is UTF-8 text.".into(),
                ),
            })?
        };
        paths.extend(parse_input_list_content(&content));
    }
    Ok(paths)
}

fn emit_top_level_error(args: &CliArgs, err: &CliError) {
    if args.json || args.jsonl {
        let payload = serde_json::json!({
            "ok": false,
            "error": err,
        });
        if let Ok(line) = serde_json::to_string(&payload) {
            println!("{line}");
            let _ = io::stdout().flush();
        }
    }
    eprintln!("error [{}]: {}", err.code, err.message);
    if let Some(ref hint) = err.suggestion {
        eprintln!("hint: {hint}");
    }
}

/// Main entry point for headless Vision CLI (`--describe-image`).
pub fn run(app: &AppHandle, args: &CliArgs) -> i32 {
    if !args.transcribe_file.is_empty() {
        emit_top_level_error(
            args,
            &CliError {
                code: "conflicting_modes".into(),
                message: "--describe-image and --transcribe-file cannot be combined in one call."
                    .into(),
                suggestion: Some("Run audio transcription and image description separately.".into()),
            },
        );
        return EXIT_USAGE_OR_INPUT;
    }

    if args.json && args.jsonl {
        emit_top_level_error(
            args,
            &CliError {
                code: "conflicting_flags".into(),
                message: "--json and --jsonl cannot be used together.".into(),
                suggestion: Some("Pass either --json or --jsonl, not both.".into()),
            },
        );
        return EXIT_USAGE_OR_INPUT;
    }

    if args.prompt.is_some() && args.prompt_file.is_some() {
        emit_top_level_error(
            args,
            &CliError {
                code: "conflicting_flags".into(),
                message: "--prompt and --prompt-file cannot be used together.".into(),
                suggestion: Some("Pass either --prompt or --prompt-file.".into()),
            },
        );
        return EXIT_USAGE_OR_INPUT;
    }

    if args.resume && args.json {
        emit_top_level_error(
            args,
            &CliError {
                code: "conflicting_flags".into(),
                message: "--json and --resume cannot be used together.".into(),
                suggestion: Some("Use --jsonl --resume --out <FILE> for resumable runs.".into()),
            },
        );
        return EXIT_USAGE_OR_INPUT;
    }

    if args.resume && args.out.is_none() {
        emit_top_level_error(
            args,
            &CliError {
                code: "resume_requires_out".into(),
                message: "--resume requires --out <FILE> pointing to a JSONL output file.".into(),
                suggestion: Some("Add --out results.jsonl --jsonl --resume.".into()),
            },
        );
        return EXIT_USAGE_OR_INPUT;
    }

    let inputs = match collect_image_paths(args) {
        Ok(list) => list,
        Err(err) => {
            emit_top_level_error(args, &err);
            return EXIT_USAGE_OR_INPUT;
        }
    };
    if inputs.is_empty() {
        emit_top_level_error(
            args,
            &CliError {
                code: "no_inputs".into(),
                message: "No image files provided.".into(),
                suggestion: Some(
                    "Pass one or more paths via --describe-image <IMG> or --input-list <FILE>."
                        .into(),
                ),
            },
        );
        return EXIT_USAGE_OR_INPUT;
    }

    // Resolve prompt & optional JSON schema.
    let custom_prompt = match (&args.prompt, &args.prompt_file) {
        (Some(text), None) => Some(text.clone()),
        (None, Some(path)) => match fs::read_to_string(path) {
            Ok(text) => Some(text),
            Err(e) => {
                emit_top_level_error(
                    args,
                    &CliError {
                        code: "prompt_file_read_failed".into(),
                        message: format!(
                            "Failed to read --prompt-file '{}': {e}",
                            path.display()
                        ),
                        suggestion: Some("Check that the prompt file exists and is UTF-8.".into()),
                    },
                );
                return EXIT_USAGE_OR_INPUT;
            }
        },
        _ => None,
    };

    let custom_schema = match &args.schema {
        Some(path) => match fs::read_to_string(path)
            .map_err(|e| format!("Failed to read --schema '{}': {e}", path.display()))
            .and_then(|raw| {
                serde_json::from_str::<Value>(&raw)
                    .map_err(|e| format!("Invalid JSON in --schema '{}': {e}", path.display()))
            }) {
            Ok(v) => Some(v),
            Err(msg) => {
                emit_top_level_error(
                    args,
                    &CliError {
                        code: "invalid_schema".into(),
                        message: msg,
                        suggestion: Some("Provide a valid JSON Schema file.".into()),
                    },
                );
                return EXIT_USAGE_OR_INPUT;
            }
        },
        None => None,
    };

    let stream_jsonl = args.jsonl || args.resume;
    let use_default_schema =
        custom_schema.is_none() && custom_prompt.is_none() && (args.json || stream_jsonl);
    let json_schema = custom_schema.or_else(|| {
        if use_default_schema {
            Some(preset::default_response_schema())
        } else {
            None
        }
    });
    let (system_prompt, user_prompt) = match custom_prompt {
        Some(p) => (None, p),
        None => (
            Some(preset::DEFAULT_SYSTEM_PROMPT.to_string()),
            preset::DEFAULT_USER_PROMPT.to_string(),
        ),
    };

    // Resolve engine binary (`llama-server`) and Vision model + mmproj.
    let translate_settings = crate::translate::settings::load(app);
    let vision_settings = crate::vision::settings::load(app);
    let exe_path = PathBuf::from(&translate_settings.llama_server_path);
    if !exe_path.is_file() {
        emit_top_level_error(
            args,
            &CliError {
                code: "engine_not_found".into(),
                message: format!(
                    "llama-server executable not found at '{}'.",
                    exe_path.display()
                ),
                suggestion: Some(
                    "Install the local translation engine in Settings -> Translate first.".into(),
                ),
            },
        );
        return EXIT_RUNTIME_ERROR;
    }

    let resolved_model_arg = args.vision_model.clone().or_else(|| {
        let saved = vision_settings.model_path.trim();
        if saved.is_empty() {
            None
        } else {
            Some(PathBuf::from(saved))
        }
    });

    let model_path = match resolved_model_arg {
        Some(p) if p.is_file() => absolutize_path(&p),
        Some(p) => {
            emit_top_level_error(
                args,
                &CliError {
                    code: "vision_model_not_found".into(),
                    message: format!("Vision model not found: '{}'.", p.display()),
                    suggestion: Some(
                        "Pass an existing GGUF file to --vision-model or configure it in Settings -> Translate -> Vision."
                            .into(),
                    ),
                },
            );
            return EXIT_USAGE_OR_INPUT;
        }
        None => {
            emit_top_level_error(
                args,
                &CliError {
                    code: "vision_model_missing".into(),
                    message: "No Vision model specified.".into(),
                    suggestion: Some(
                        "Pass --vision-model <MODEL.gguf> or configure a default Vision model in Settings -> Translate -> Vision."
                            .into(),
                    ),
                },
            );
            return EXIT_USAGE_OR_INPUT;
        }
    };

    let mmproj_path = match &args.mmproj {
        Some(p) if p.is_file() => Some(absolutize_path(p)),
        Some(p) => {
            emit_top_level_error(
                args,
                &CliError {
                    code: "mmproj_not_found".into(),
                    message: format!("Multimodal projector not found: '{}'.", p.display()),
                    suggestion: Some("Pass an existing mmproj GGUF file to --mmproj.".into()),
                },
            );
            return EXIT_USAGE_OR_INPUT;
        }
        None => {
            let saved_mmproj = vision_settings.mmproj_path.trim();
            let from_settings = if !saved_mmproj.is_empty() && args.vision_model.is_none() {
                let p = PathBuf::from(saved_mmproj);
                if p.is_file() {
                    Some(absolutize_path(&p))
                } else {
                    None
                }
            } else {
                None
            };
            let found = from_settings.or_else(|| find_mmproj_for_model(&model_path).map(|p| absolutize_path(&p)));
            if found.is_none() {
                eprintln!(
                    "warning [mmproj_not_found]: no mmproj*.gguf found next to '{}'; continuing without --mmproj",
                    model_path.display()
                );
            }
            found
        }
    };

    let resume_index = if args.resume {
        match load_resume_index(args.out.as_deref().expect("checked above")) {
            Ok(idx) => idx,
            Err(err) => {
                emit_top_level_error(args, &err);
                return EXIT_RUNTIME_ERROR;
            }
        }
    } else {
        ResumeIndex::default()
    };

    // Prepare each input: stream-hash for SHA-256 without holding image bytes in RAM, check `--resume`.
    let total = inputs.len();
    let mut skipped: usize = 0;
    let mut pending: Vec<(usize, PathBuf, Result<(u64, String, String), CliError>)> =
        Vec::with_capacity(total);

    for (idx, path) in inputs.into_iter().enumerate() {
        match hash_file_streaming(&path) {
            Ok((byte_len, sha256, sha256_prefix)) => {
                if args.resume && resume_index.contains(Some(&sha256), &path) {
                    skipped += 1;
                    eprintln!(
                        "[{}/{}] skip (resume) {} [{}]",
                        idx + 1,
                        total,
                        path.display(),
                        sha256_prefix
                    );
                    continue;
                }
                pending.push((idx, path, Ok((byte_len, sha256, sha256_prefix))));
            }
            Err(e) => {
                if args.resume && resume_index.contains(None, &path) {
                    skipped += 1;
                    eprintln!("[{}/{}] skip (resume) {}", idx + 1, total, path.display());
                    continue;
                }
                pending.push((
                    idx,
                    path.clone(),
                    Err(CliError {
                        code: "image_read_failed".into(),
                        message: format!("Failed to read '{}': {e}", path.display()),
                        suggestion: Some("Check that the image file exists and is readable.".into()),
                    }),
                ));
            }
        }
    }

    let model_name = model_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "vision".into());
    let mmproj_name = mmproj_path
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned());

    // Open streaming JSONL output file if requested.
    let mut out_file = if stream_jsonl {
        if let Some(ref out_path) = args.out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let prepend_newline = args.resume && needs_leading_newline(out_path);
            match OpenOptions::new()
                .create(true)
                .write(true)
                .append(args.resume)
                .truncate(!args.resume)
                .open(out_path)
            {
                Ok(mut f) => {
                    if prepend_newline {
                        let _ = writeln!(f);
                    }
                    Some(f)
                }
                Err(e) => {
                    emit_top_level_error(
                        args,
                        &CliError {
                            code: "out_open_failed".into(),
                            message: format!(
                                "Failed to open --out '{}': {e}",
                                out_path.display()
                            ),
                            suggestion: Some("Verify directory permissions.".into()),
                        },
                    );
                    return EXIT_RUNTIME_ERROR;
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    // If every file was skipped via `--resume`, exit cleanly without starting llama-server.
    if pending.is_empty() {
        eprintln!("All {total} image(s) already present in output (--resume); nothing to do.");
        if args.json && !stream_jsonl {
            let batch = VisionBatchOutput {
                ok: true,
                results: Vec::new(),
                summary: VisionBatchSummary {
                    total,
                    succeeded: 0,
                    failed: 0,
                    skipped,
                    load_ms: 0,
                    total_inference_ms: 0,
                },
            };
            let _ = write_final_output(args, &batch, total == 1);
        }
        return EXIT_OK;
    }

    // Start llama-server ONCE for the whole batch.
    let no_mmproj_offload = args.no_mmproj_offload || vision_settings.no_mmproj_offload;
    let quant_kv_cache = args.quant_kv_cache || vision_settings.quant_kv_cache;
    let max_tokens = args
        .max_tokens
        .filter(|&n| n > 0)
        .unwrap_or(vision_settings.max_tokens.max(1));
    let image_max_tokens = args
        .image_max_tokens
        .filter(|&n| n > 0)
        .or_else(|| (vision_settings.image_max_tokens > 0).then_some(vision_settings.image_max_tokens));
    let slots = args
        .slots
        .filter(|&n| n > 0)
        .unwrap_or(vision_settings.parallel_slots.max(1));
    let ctx_size = compute_vision_ctx_size(slots, max_tokens, image_max_tokens);
    let log_dir = crate::portable::app_log_dir(app).unwrap_or_else(|_| std::env::temp_dir());
    let server_config = ServerConfig {
        exe_path,
        model_path: model_path.clone(),
        gpu_layers: GPU_LAYERS_AUTO,
        ctx_size,
        log_path: log_dir.join(VISION_LOG_FILE),
        chat_format: chat_format_for(&model_path),
        cpu_only: false,
        mmproj_path: mmproj_path.clone(),
        no_mmproj_offload,
        quant_kv_cache,
        image_max_tokens,
        batch_size: Some(DEFAULT_VISION_BATCH_SIZE),
        ubatch_size: Some(DEFAULT_VISION_UBATCH_SIZE),
        parallel_slots: Some(slots),
        max_tokens: Some(max_tokens),
    };

    let server = app.state::<Arc<LlamaServer>>();
    let load_start = Instant::now();
    eprintln!(
        "loading vision model={} mmproj={} slots={} ctx={} quant_kv_cache={} no_mmproj_offload={}",
        model_name,
        mmproj_name.as_deref().unwrap_or("none"),
        slots,
        ctx_size,
        quant_kv_cache,
        no_mmproj_offload,
    );
    let (port, api_key) = match server.ensure_running(&server_config) {
        Ok(endpoint) => endpoint,
        Err(e) => {
            emit_top_level_error(
                args,
                &CliError {
                    code: "server_start_failed".into(),
                    message: format!("Failed to start llama-server for Vision: {e}"),
                    suggestion: Some(
                        "Try --no-mmproj-offload or --quant-kv-cache if VRAM is tight.".into(),
                    ),
                },
            );
            return EXIT_RUNTIME_ERROR;
        }
    };
    let load_ms = load_start.elapsed().as_millis() as u64;
    eprintln!("loaded vision model={model_name} in {load_ms}ms (port={port})");

    let http_client = match client::build_http_client() {
        Ok(c) => c,
        Err(msg) => {
            server.stop();
            emit_top_level_error(
                args,
                &CliError {
                    code: "http_client_failed".into(),
                    message: msg,
                    suggestion: None,
                },
            );
            return EXIT_RUNTIME_ERROR;
        }
    };
    let base_url = base_url_for_port(port);

    let mut results: Vec<(usize, ImageDescriptionOutput)> = Vec::with_capacity(pending.len());
    let mut succeeded: usize = 0;
    let mut failed: usize = 0;
    let mut total_inference_ms: u64 = 0;

    tauri::async_runtime::block_on(async {
        let mut work = stream::iter(pending.into_iter().map(|(idx, path, prep)| {
            let http_client = http_client.clone();
            let base_url = base_url.clone();
            let api_key = api_key.clone();
            let model_name = model_name.clone();
            let mmproj_name = mmproj_name.clone();
            let system_prompt = system_prompt.clone();
            let user_prompt = user_prompt.clone();
            let json_schema = json_schema.clone();
            async move {
                let start = Instant::now();
                let file_str = path.to_string_lossy().into_owned();
                let (byte_len, sha256, sha256_prefix) = match prep {
                    Ok(data) => data,
                    Err(err) => {
                        return (
                            idx,
                            ImageDescriptionOutput {
                                ok: false,
                                file: file_str,
                                sha256: None,
                                sha256_prefix: None,
                                bytes: None,
                                model: Some(model_name),
                                mmproj: mmproj_name,
                                elapsed_ms: start.elapsed().as_millis() as u64,
                                prompt_tokens: None,
                                completion_tokens: None,
                                text: None,
                                parsed: None,
                                error: Some(err),
                            },
                        );
                    }
                };
                let bytes = match fs::read(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        return (
                            idx,
                            ImageDescriptionOutput {
                                ok: false,
                                file: file_str,
                                sha256: Some(sha256),
                                sha256_prefix: Some(sha256_prefix),
                                bytes: Some(byte_len),
                                model: Some(model_name),
                                mmproj: mmproj_name,
                                elapsed_ms: start.elapsed().as_millis() as u64,
                                prompt_tokens: None,
                                completion_tokens: None,
                                text: None,
                                parsed: None,
                                error: Some(CliError {
                                    code: "image_read_failed".into(),
                                    message: format!("Failed to read '{}': {e}", path.display()),
                                    suggestion: Some(
                                        "Check that the image file exists and is readable.".into(),
                                    ),
                                }),
                            },
                        );
                    }
                };
                let byte_len = bytes.len() as u64;
                let data_url = match client::encode_image_data_url(&path, &bytes) {
                    Ok(u) => u,
                    Err(msg) => {
                        return (
                            idx,
                            ImageDescriptionOutput {
                                ok: false,
                                file: file_str,
                                sha256: Some(sha256),
                                sha256_prefix: Some(sha256_prefix),
                                bytes: Some(byte_len),
                                model: Some(model_name),
                                mmproj: mmproj_name,
                                elapsed_ms: start.elapsed().as_millis() as u64,
                                prompt_tokens: None,
                                completion_tokens: None,
                                text: None,
                                parsed: None,
                                error: Some(CliError {
                                    code: "unsupported_image".into(),
                                    message: msg,
                                    suggestion: Some(
                                        "Supported formats: JPEG, PNG, WebP, GIF, BMP.".into(),
                                    ),
                                }),
                            },
                        );
                    }
                };

                let req = client::VisionRequest {
                    base_url,
                    api_key,
                    model: model_name.clone(),
                    system_prompt,
                    user_prompt,
                    image_data_url: data_url,
                    max_tokens,
                    json_schema,
                };
                match client::send_vision_request(&http_client, &req).await {
                    Ok(resp) => (
                        idx,
                        ImageDescriptionOutput {
                            ok: true,
                            file: file_str,
                            sha256: Some(sha256),
                            sha256_prefix: Some(sha256_prefix),
                            bytes: Some(byte_len),
                            model: Some(model_name),
                            mmproj: mmproj_name,
                            elapsed_ms: start.elapsed().as_millis() as u64,
                            prompt_tokens: resp.prompt_tokens,
                            completion_tokens: resp.completion_tokens,
                            text: Some(resp.raw_text),
                            parsed: resp.parsed,
                            error: None,
                        },
                    ),
                    Err(msg) => (
                        idx,
                        ImageDescriptionOutput {
                            ok: false,
                            file: file_str,
                            sha256: Some(sha256),
                            sha256_prefix: Some(sha256_prefix),
                            bytes: Some(byte_len),
                            model: Some(model_name),
                            mmproj: mmproj_name,
                            elapsed_ms: start.elapsed().as_millis() as u64,
                            prompt_tokens: None,
                            completion_tokens: None,
                            text: None,
                            parsed: None,
                            error: Some(CliError {
                                code: "inference_failed".into(),
                                message: msg,
                                suggestion: None,
                            }),
                        },
                    ),
                }
            }
        }))
        .buffer_unordered(slots as usize);

        while let Some((idx, item)) = work.next().await {
            total_inference_ms += item.elapsed_ms;
            if item.ok {
                succeeded += 1;
                eprintln!(
                    "[{}/{}] ok {} [{}] ({}ms)",
                    idx + 1,
                    total,
                    item.file,
                    item.sha256_prefix.as_deref().unwrap_or("-"),
                    item.elapsed_ms,
                );
            } else {
                failed += 1;
                eprintln!(
                    "[{}/{}] err {} ({})",
                    idx + 1,
                    total,
                    item.file,
                    item.error
                        .as_ref()
                        .map(|e| e.message.as_str())
                        .unwrap_or("unknown error"),
                );
            }

            if stream_jsonl {
                if let Ok(line) = serde_json::to_string(&item) {
                    if let Some(ref mut f) = out_file {
                        let _ = writeln!(f, "{line}");
                        let _ = f.flush();
                    } else {
                        println!("{line}");
                        let _ = io::stdout().flush();
                    }
                }
            } else {
                results.push((idx, item.clone()));
            }

            if args.fail_fast && !item.ok {
                break;
            }
        }
    });

    server.stop();

    if !stream_jsonl {
        results.sort_by_key(|(idx, _)| *idx);
        let ordered_results: Vec<ImageDescriptionOutput> =
            results.into_iter().map(|(_, item)| item).collect();
        let batch = VisionBatchOutput {
            ok: failed == 0,
            results: ordered_results,
            summary: VisionBatchSummary {
                total,
                succeeded,
                failed,
                skipped,
                load_ms,
                total_inference_ms,
            },
        };
        if let Err(msg) = write_final_output(args, &batch, total == 1) {
            eprintln!("error [output_write_failed]: {msg}");
            return EXIT_RUNTIME_ERROR;
        }
    }

    if failed == 0 {
        EXIT_OK
    } else if succeeded > 0 || skipped > 0 {
        EXIT_PARTIAL_FAILURE
    } else {
        EXIT_RUNTIME_ERROR
    }
}

fn write_final_output(
    args: &CliArgs,
    batch: &VisionBatchOutput,
    single_input: bool,
) -> Result<(), String> {
    let rendered = if args.json {
        if single_input && batch.results.len() == 1 {
            serde_json::to_string_pretty(&batch.results[0])
                .map_err(|e| format!("Failed to serialize JSON: {e}"))?
        } else {
            serde_json::to_string_pretty(batch)
                .map_err(|e| format!("Failed to serialize batch JSON: {e}"))?
        }
    } else {
        let mut out = String::new();
        for (i, item) in batch.results.iter().enumerate() {
            if batch.results.len() > 1 {
                if i > 0 {
                    out.push('\n');
                }
                out.push_str(&format!("=== {} ===\n", item.file));
            }
            if let Some(ref text) = item.text {
                out.push_str(text);
                if !text.ends_with('\n') {
                    out.push('\n');
                }
            } else if let Some(ref err) = item.error {
                out.push_str(&format!("ERROR [{}]: {}\n", err.code, err.message));
            }
        }
        out
    };

    if let Some(ref out_path) = args.out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create output dir: {e}"))?;
            }
        }
        fs::write(out_path, rendered)
            .map_err(|e| format!("Failed to write '{}': {e}", out_path.display()))?;
    } else {
        print!("{rendered}");
        if !rendered.ends_with('\n') {
            println!();
        }
        let _ = io::stdout().flush();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_sha256_matches_known_vector_and_prefix() {
        let (full, prefix) = compute_sha256(b"hello");
        assert_eq!(
            full,
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
        assert_eq!(prefix, "2cf24dba5fb0");
        assert_eq!(prefix.len(), 12);
    }

    #[test]
    fn find_mmproj_picks_best_matching_model_projector() {
        let dir = tempfile::tempdir().unwrap();
        let m9 = dir.path().join("Qwen3.5-9B-Q8_0.gguf");
        let m27 = dir.path().join("Qwen3.5-27B-UD-Q3_K_XL.gguf");
        let p9 = dir.path().join("mmproj-Qwen3.5-9B-F16.gguf");
        let p27 = dir.path().join("mmproj-Qwen3.5-27B-F16.gguf");
        for p in [&m9, &m27, &p9, &p27] {
            fs::write(p, b"stub").unwrap();
        }
        assert_eq!(find_mmproj_for_model(&m9).as_deref(), Some(p9.as_path()));
        assert_eq!(find_mmproj_for_model(&m27).as_deref(), Some(p27.as_path()));
    }

    #[test]
    fn resume_index_skips_succeeded_and_retries_failed() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.jsonl");
        fs::write(
            &out,
            concat!(
                "\u{feff}{\"ok\":true,\"file\":\"a.jpg\",\"sha256\":\"ABCDEF0123456789\"}\n",
                "{\"ok\":false,\"file\":\"b.jpg\",\"sha256\":\"1111111111111111\"}\n",
                "{\"file\":\"c.jpg\",\"sha256\":\"2222222222222222\"}\n",
                "not-json\n"
            ),
        )
        .unwrap();
        let idx = load_resume_index(&out).unwrap();
        assert!(idx.contains(Some("abcdef0123456789"), Path::new("other.jpg")));
        assert!(idx.contains(None, Path::new("a.jpg")));
        assert!(!idx.contains(Some("1111111111111111"), Path::new("b.jpg")));
        assert!(!idx.contains(Some("2222222222222222"), Path::new("c.jpg")));
    }

    #[test]
    fn needs_leading_newline_detects_unterminated_jsonl() {
        let dir = tempfile::tempdir().unwrap();
        let with_nl = dir.path().join("with_nl.jsonl");
        let without_nl = dir.path().join("without_nl.jsonl");
        let empty = dir.path().join("empty.jsonl");
        fs::write(&with_nl, "{\"ok\":true}\n").unwrap();
        fs::write(&without_nl, "{\"ok\":true}").unwrap();
        fs::write(&empty, "").unwrap();
        assert!(!needs_leading_newline(&with_nl));
        assert!(needs_leading_newline(&without_nl));
        assert!(!needs_leading_newline(&empty));
    }

    #[test]
    fn hash_file_streaming_matches_in_memory_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("sample.bin");
        let payload = vec![0xABu8; 150_000];
        fs::write(&file, &payload).unwrap();
        let (len, full, prefix) = hash_file_streaming(&file).unwrap();
        let (exp_full, exp_prefix) = compute_sha256(&payload);
        assert_eq!(len, payload.len() as u64);
        assert_eq!(full, exp_full);
        assert_eq!(prefix, exp_prefix);
    }

    #[test]
    fn compute_vision_ctx_size_scales_with_slots_and_caps() {
        assert_eq!(compute_vision_ctx_size(1, 1024, None), 8192);
        assert_eq!(compute_vision_ctx_size(2, 1024, None), 8192);
        assert_eq!(compute_vision_ctx_size(4, 1024, None), 16384);
        assert_eq!(compute_vision_ctx_size(4, 2048, Some(2048)), 20480);
        assert_eq!(compute_vision_ctx_size(8, 4096, None), 32768);
    }
}
