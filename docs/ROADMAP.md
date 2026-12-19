# SelTranslate roadmap

Planned work, in order. Status as of 2026-12-19 (version 0.2.2).

## 1. A separate model for file transcription [Done in 0.2.0]

Today file transcription (`src-tauri/src/transcription_jobs.rs`) uses the
dictation model. Goal: use a dedicated speech model for files without
switching the dictation model.

- One default speech model for file transcription, plus optional per-language
  overrides (for example, `Russian -> GigaAM v4`), instead of a rigid
  "Russian / other languages" pair.
- When Settings specifies an explicit recording language, use that language's
  override (if configured) or fall back to the default file model.
- Each file can still pick another model, and the last chosen model is
  remembered so a batch of files needs no repeated switching.
- An **Auto-select by language** checkbox, off by default. When on, the
  recording language of each file is detected and mapped to the matching
  per-language override, falling back to the default file model when no
  override is set or detection is uncertain. Check whether
  `src-tauri/src/language_detection/detector.rs` can be reused.
- Keep new code in separate files; touch shared files only to register it,
  so the diff against upstream Handy stays small.
- First read Handy's file queue code and write a plan by files and
  functions, then implement.

## 2. Native CUDA for transcription [Done in 0.2.0]

Built `ggml-cuda.dll` for `transcribe-cpp` 0.6.0 on CUDA 13.4 with RTX 50 series support (`sm_120`), shipped as a separate downloadable package (`transcribe-cuda-0.6.0` non-latest release) with automatic CUDA -> Vulkan -> CPU fallback and UI management in Settings -> Advanced.

## 2a. Agent-first `--transcribe-file` CLI with timestamps and media formats [Done in 0.2.0]

Standalone task (does not have to wait for item 2 CUDA, though they
complement each other) with **Agent-First CLI** priority: a dense,
predictable interface built primarily for AI agents, paired with clean UI
settings for occasional manual runs. Also supports video and podcast editing
(DaVinci Resolve) with word and phrase timings. Today `--json` returns only
`"text"` (`src-tauri/src/cli.rs`).

1. Agent-first I/O contract: clean JSON / JSONL on `stdout`, all logs and
   progress strictly on `stderr`, batch file input in a single invocation so
   the model loads into VRAM once without reloading per file, and clear
   structured error/exit codes.
2. `--timestamps` (with `--json`) adds `"segments"`:
   `[{"start": 12.34, "end": 15.80, "text": "..."}]`, seconds from the start
   of the file.
3. `--word-timestamps` adds `"words"`: `[{"start", "end", "text"}]` where the
   model supports it (whisper-family via transcribe-cpp word/token
   timestamps).
4. `--srt` and `--vtt`: a file next to the input, or the path given with
   `--out`.
5. Long audio is still chunked at pauses, but times count from the start of
   the whole file (add each chunk's offset), not from the start of the chunk.
6. A model without timings (GigaAM, for example): a clear error, or segments
   without words; never silence.
7. Accept any audio/video container and codec that symphonia/ffmpeg can read
   (`mp4`, `m4a`, `mkv`, `mp3`, etc.), not only 16 kHz mono WAV, so nothing
   has to be cut by hand.
8. Neat UI settings for manual runs where appropriate.

Minimal diff to upstream: new code in separate files, only registration in
shared ones. Afterwards update the owner's batch script and the
transcribe-video skill (outside this repository) so their `.txt` output
carries timecodes.

## 3. Manual text-length threshold for translation [Done in 0.2.0]

A setting in Settings -> Translate for the character limit up to which Auto
mode uses the small Fast (4B) model before switching to the large Quality
(12B) model.

## 4. handy-keys upstream [0.3.6 vendored in 0.2.0; awaiting upstream merge]

The Windows stuck-key fix lives in `src-tauri/vendor/handy-keys` (see
`SELTRANSLATE.md` there).

- Upstream PR [`handy-computer/handy-keys#46`](https://github.com/handy-computer/handy-keys/pull/46)
  (branch `windows-key-release-follows-press`) was submitted on 2026-12-15 and
  is awaiting maintainer review.
- [Done in 0.2.0] Moved the vendored copy to handy-keys 0.3.6 (macOS fixes)
  with the same Windows patch preserved.
- Once upstream releases the fix: delete the vendored copy and its
  `[patch.crates-io]` line.

## 5. Vision image transcriber and tagger (Agent-First CLI + UI settings) [Done in 0.2.1]

Local image description and tagging built on top of SelTranslate's bundled
`llama-server` (`--mmproj` multimodal support).

1. **Phase 1 — Research & live benchmark [Done]:** Benchmarked local Vision
   GGUF models on RTX 5070 Ti (16 GB VRAM) against real photo samples.
   Selected `Qwen3.5-9B-Q8_0.gguf` + `mmproj-Qwen3.5-9B-F16.gguf` as the
   default workhorse and `Qwen3.5-27B-UD-Q3_K_XL.gguf` +
   `mmproj-Qwen3.5-27B-F16.gguf` (with `--no-mmproj-offload`) for maximum
   quality.
2. **Phase 2 — Implementation [Done in 0.2.1]:** Extended `ServerConfig` in
   `llama-server` with optional Vision flags (`--mmproj`,
   `--no-mmproj-offload`, `-fa on -ctk q8_0 -ctv q8_0`, `--image-max-tokens`,
   `-np`, `-n`), built the Agent-First `--describe-image` batch CLI (clean
   JSON/JSONL on `stdout`, logs on `stderr`, `sha256` + `sha256_prefix`,
   `--resume`, streaming hashing/reads, slot-scaled context), and added the
   **Vision** section under **Settings -> Translate** with automatic `mmproj`
   discovery.

## Release checklist

1. Bump the version in `package.json`, `src-tauri/Cargo.toml`,
   `src-tauri/Cargo.lock` and `src-tauri/tauri.conf.json` (three-part
   number: 0.1.1, not 0.1).
2. Add a note in `src/content/release-notes/<version>.md` (or
   `<version>.windows.md` / `.macos.md` for one platform). Upstream's 0.9.x
   and 0.10.x notes sit there too and compare higher than 0.1.x: keep that
   in mind before a 0.10.x version.
3. Pull request into `seltranslate`; "SelTranslate Test" runs on it.
4. After the merge: Actions, "SelTranslate Build" on `seltranslate`, with
   "Create a draft release" ticked.
5. The macOS runner is often unavailable: re-run only the failed jobs.
6. Check the draft has the Windows and macOS installers and `latest.json`,
   then publish it. A published release reaches every installed copy
   through the updater within a week.
7. Do not run `bun run format:frontend`; check with
   `bun x prettier --check <files>`.
