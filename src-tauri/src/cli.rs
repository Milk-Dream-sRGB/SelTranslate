use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug, Clone, Default)]
#[command(name = "handy", about = "Handy - Speech to Text")]
pub struct CliArgs {
    /// Start with the main window hidden
    #[arg(long)]
    pub start_hidden: bool,

    /// Disable the system tray icon
    #[arg(long)]
    pub no_tray: bool,

    /// Toggle transcription on/off (sent to the running instance, or starts
    /// recording once Handy has launched)
    #[arg(long)]
    pub toggle_transcription: bool,

    /// Toggle transcription with post-processing on/off (sent to the running
    /// instance, or starts recording once Handy has launched)
    #[arg(long)]
    pub toggle_post_process: bool,

    /// Cancel the current operation (sent to the running instance; does
    /// nothing if Handy isn't running yet)
    #[arg(long)]
    pub cancel: bool,

    /// Enable debug mode with verbose logging
    #[arg(long)]
    pub debug: bool,

    /// Transcribe audio or video file(s) headlessly and exit. Supports any
    /// format handled by the built-in decoder (WAV, MP3, FLAC, OGG/Opus,
    /// M4A/AAC/ALAC, AIFF, MP4, MOV, WebM, MKV) with optional ffmpeg fallback.
    /// Pass multiple files to process a batch while keeping the model loaded in
    /// VRAM.
    #[arg(
        short = 'f',
        long = "transcribe-file",
        value_name = "MEDIA",
        action = clap::ArgAction::Append,
        num_args = 1..,
    )]
    pub transcribe_file: Vec<PathBuf>,

    /// Read input media file paths from a text file (one path per line; blank
    /// lines and `#` comments are ignored). Pass `-` to read paths from stdin.
    #[arg(long, value_name = "FILE")]
    pub input_list: Option<PathBuf>,

    /// Model id to load for --transcribe-file (default: file transcription
    /// model settings, falling back to the selected model).
    #[arg(long)]
    pub model: Option<String>,

    /// Override spoken language for --transcribe-file (ISO code such as `ru`,
    /// `en`, or `auto`). Does not modify persisted app settings.
    #[arg(long, value_name = "LANG")]
    pub language: Option<String>,

    /// Hard-select the compute device for --transcribe-file by its registry
    /// index (see --list-devices). Omit to use the persisted accelerator
    /// setting. transcribe-cpp (whisper-family) models only.
    #[arg(long, value_name = "N")]
    pub device_index: Option<usize>,

    /// List the transcribe-cpp compute devices (with indices) and exit.
    /// Honors --json / --jsonl for machine-readable output.
    #[arg(long)]
    pub list_devices: bool,

    /// List the available models (with ids) and exit. Pass an id to --model.
    /// Honors --json / --jsonl for machine-readable output.
    #[arg(long)]
    pub list_models: bool,

    /// Repeat the transcription N times (best_ms reports the fastest run).
    #[arg(long, value_name = "N")]
    pub repeat: Option<usize>,

    /// Emit --transcribe-file results as JSON.
    #[arg(long)]
    pub json: bool,

    /// Emit --transcribe-file results as compact JSON Lines (one JSON object
    /// per line as each file finishes).
    #[arg(long)]
    pub jsonl: bool,

    /// Include segment-level timestamps (`segments`: [{start, end, text}] in
    /// seconds from the start of the file).
    #[arg(long)]
    pub timestamps: bool,

    /// Include word-level timestamps (`words`: [{start, end, text}]) where the
    /// model supports them (also includes `segments`).
    #[arg(long)]
    pub word_timestamps: bool,

    /// Write SubRip (.srt) subtitle file(s) next to each input, or to
    /// --out / --out-dir.
    #[arg(long)]
    pub srt: bool,

    /// Write WebVTT (.vtt) subtitle file(s) next to each input, or to
    /// --out / --out-dir.
    #[arg(long)]
    pub vtt: bool,

    /// Output path for single-file --srt / --vtt (or output directory when
    /// pointing to a directory or running in batch mode).
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Output directory for generated --srt / --vtt files (created if missing).
    #[arg(long, value_name = "DIR")]
    pub out_dir: Option<PathBuf>,

    /// Exit with code 2 if the loaded model cannot produce the requested
    /// timestamp granularity, instead of warning and keeping the transcript.
    #[arg(long)]
    pub strict_timestamps: bool,

    /// Disable automatic fallback to `ffmpeg` from PATH when the built-in
    /// media decoder cannot read an input file.
    #[arg(long)]
    pub no_ffmpeg: bool,

    /// Stop batch processing immediately after the first file error.
    #[arg(long)]
    pub fail_fast: bool,

    // --- Vision CLI (--describe-image) ---

    /// Describe one or more image files headlessly using a local Vision GGUF
    /// model via llama-server and exit. Pass multiple paths (or --input-list)
    /// to process a batch with a single model load in VRAM.
    #[arg(
        long = "describe-image",
        value_name = "IMAGE",
        action = clap::ArgAction::Append,
        num_args = 1..,
    )]
    pub describe_image: Vec<PathBuf>,

    /// Path to the Vision GGUF model file for --describe-image.
    #[arg(long = "vision-model", value_name = "MODEL")]
    pub vision_model: Option<PathBuf>,

    /// Path to the multimodal projector GGUF (`mmproj-*.gguf`) for
    /// --describe-image. Auto-discovered next to the model when omitted.
    #[arg(long = "mmproj", value_name = "MMPROJ")]
    pub mmproj: Option<PathBuf>,

    /// Keep the multimodal projector on CPU (`--no-mmproj-offload`) to save
    /// VRAM for large Vision models (e.g. 27B on 16 GB VRAM).
    #[arg(long = "no-mmproj-offload")]
    pub no_mmproj_offload: bool,

    /// Quantize KV cache to Q8_0 with Flash Attention (`-ctk q8_0 -ctv q8_0 -fa on`).
    #[arg(long = "quant-kv-cache")]
    pub quant_kv_cache: bool,

    /// Custom user prompt for --describe-image.
    #[arg(long = "prompt", value_name = "TEXT")]
    pub prompt: Option<String>,

    /// Read custom user prompt for --describe-image from a UTF-8 file.
    #[arg(long = "prompt-file", value_name = "FILE")]
    pub prompt_file: Option<PathBuf>,

    /// Path to a JSON Schema file for structured --describe-image output
    /// (`response_format: json_schema`).
    #[arg(long = "schema", value_name = "FILE")]
    pub schema: Option<PathBuf>,

    /// Resume a --describe-image batch by skipping images already present
    /// (by sha256 or path) in the JSONL --out file and appending new results.
    #[arg(long = "resume")]
    pub resume: bool,

    /// Maximum output tokens per image for --describe-image (default: 1024).
    #[arg(long = "max-tokens", value_name = "N")]
    pub max_tokens: Option<u32>,

    /// Optional `--image-max-tokens <N>` cap passed to llama-server.
    #[arg(long = "image-max-tokens", value_name = "N")]
    pub image_max_tokens: Option<u32>,

    /// Parallel request slots (`-np <N>`) for --describe-image batching.
    #[arg(long = "slots", value_name = "N")]
    pub slots: Option<u32>,
}

impl CliArgs {
    /// Whether this invocation targets the headless Vision CLI (`--describe-image`).
    pub fn is_vision_headless(&self) -> bool {
        !self.describe_image.is_empty()
            || (self.input_list.is_some()
                && self.transcribe_file.is_empty()
                && (self.vision_model.is_some()
                    || self.mmproj.is_some()
                    || self.prompt.is_some()
                    || self.prompt_file.is_some()
                    || self.schema.is_some()
                    || self.resume
                    || self.no_mmproj_offload
                    || self.quant_kv_cache
                    || self.max_tokens.is_some()
                    || self.image_max_tokens.is_some()
                    || self.slots.is_some()))
    }

    /// Whether this invocation should run in headless CLI mode instead of
    /// launching or signaling the GUI app.
    pub fn is_headless(&self) -> bool {
        self.is_vision_headless()
            || !self.transcribe_file.is_empty()
            || self.input_list.is_some()
            || self.list_devices
            || self.list_models
    }
}
