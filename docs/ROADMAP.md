# SelTranslate roadmap

Planned work, in order. Status as of 2026-12-15 (version 0.1.1).

## 1. A separate model for file transcription

Today file transcription (`src-tauri/src/transcription_jobs.rs`) uses the
dictation model. Goal: for example GigaAM v4 for Russian files and another
model for English ones, without switching the dictation model.

- The model and the recording language are set in Settings. The language is
  set explicitly, not detected: that is more reliable for recognition.
- Each file can use another model, but the last choice is always offered by
  default, so a batch of files needs no switching.
- An **Auto-select by language** checkbox, off by default. When on, the
  recording language is detected and the model is taken from two settings:
  "model for Russian" and "model for other languages". Exact names and the
  behavior when detection is unsure: decide in the plan. Check whether
  `src-tauri/src/language_detection/detector.rs` can be reused.
- Keep new code in separate files; touch shared files only to register it,
  so the diff against upstream Handy stays small.
- First read Handy's file queue code and write a plan by files and
  functions, then implement.

## 2. Native CUDA for transcription

A current CUDA build with RTX 50 series support (sm_120). Build
`ggml-cuda.dll` in CI and ship the libraries as a separate download for
NVIDIA only, like the translation engine. A large piece of work: needs its
own design first.

## 2a. Timestamps in the `--transcribe-file` CLI

For video and podcast editing (DaVinci Resolve): word and phrase timings to
place markers, cut filler words and mute single words. Today `--json` returns
only `"text"` (`src-tauri/src/cli.rs`). Do it together with CUDA (item 2).

1. `--timestamps` (with `--json`) adds `"segments"`:
   `[{"start": 12.34, "end": 15.80, "text": "..."}]`, seconds from the start
   of the file.
2. `--word-timestamps` adds `"words"`: `[{"start", "end", "text"}]` where the
   model supports it (whisper-family via transcribe-cpp word/token
   timestamps).
3. `--srt` and `--vtt`: a file next to the input, or the path given with
   `--out`.
4. Long audio is still chunked at pauses, but times count from the start of
   the whole file (add each chunk's offset), not from the start of the chunk.
5. A model without timings (GigaAM, for example): a clear error, or segments
   without words; never silence.
6. Accept any file that symphonia/ffmpeg can read (mp4, m4a…), not only
   16 kHz mono WAV, so nothing has to be cut by hand.

Minimal diff to upstream: new code in separate files, only registration in
shared ones. Afterwards update the owner's batch script and the
transcribe-video skill (outside this repository) so their `.txt` output
carries timecodes.

## 3. Manual text-length threshold for translation

A setting for how much text goes to the small translation model before the
large one is used.

## 4. handy-keys upstream

The Windows stuck-key fix lives in `src-tauri/vendor/handy-keys` (see
`SELTRANSLATE.md` there).

- Offer the fix upstream to `handy-computer/handy-keys` (branch
  `windows-key-release-follows-press` in the fork), after a live check in
  Photoshop.
- Move the vendored copy to handy-keys 0.3.6 (macOS fixes) with the same
  patch.
- Once upstream releases the fix: delete the vendored copy and its
  `[patch.crates-io]` line.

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
