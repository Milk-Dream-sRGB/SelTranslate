//! Media decoding for headless CLI transcription: decodes any audio or video
//! container supported by Handy's built-in `symphonia` + `libopus` + `rubato`
//! pipeline, with an optional automatic fallback to `ffmpeg` from `PATH`.

use std::io::ErrorKind;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use crate::audio_toolkit::decode_audio_file;
use crate::managers::transcription::panic_payload_message;

/// Which decoder produced the 16 kHz mono PCM samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaDecoder {
    Symphonia,
    Ffmpeg,
}

impl MediaDecoder {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Symphonia => "symphonia",
            Self::Ffmpeg => "ffmpeg",
        }
    }
}

/// Decoded 16 kHz mono PCM audio plus decode telemetry.
#[derive(Debug)]
pub struct DecodedMedia {
    pub samples: Vec<f32>,
    pub decoder: MediaDecoder,
    pub decode_ms: u64,
}

/// Structured media decoding error with a machine-readable code and actionable hint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaDecodeError {
    pub code: &'static str,
    pub message: String,
    pub suggestion: String,
}

impl MediaDecodeError {
    fn not_found(path: &Path) -> Self {
        Self {
            code: "file_not_found",
            message: format!("Input file does not exist: {}", path.display()),
            suggestion: "Check the file path and ensure the file is readable.".to_string(),
        }
    }

    fn unsupported(message: String, suggestion: String) -> Self {
        Self {
            code: "unsupported_media",
            message,
            suggestion,
        }
    }

    fn decode_failed(message: String, suggestion: String) -> Self {
        Self {
            code: "decode_failed",
            message,
            suggestion,
        }
    }
}

/// Decode `path` into 16 kHz mono `f32` PCM samples.
///
/// Tries Handy's built-in `decode_audio_file` (Symphonia + libopus + Rubato)
/// first. When that fails and `allow_ffmpeg` is `true`, falls back to invoking
/// `ffmpeg` from `PATH`.
pub fn decode_media(path: &Path, allow_ffmpeg: bool) -> Result<DecodedMedia, MediaDecodeError> {
    if !path.exists() {
        return Err(MediaDecodeError::not_found(path));
    }

    let started = Instant::now();
    let builtin = catch_unwind(AssertUnwindSafe(|| decode_audio_file(path))).unwrap_or_else(
        |payload| {
            Err(anyhow::anyhow!(
                "built-in decoder panicked: {}",
                panic_payload_message(&*payload)
            ))
        },
    );

    match builtin {
        Ok(samples) => {
            if samples.is_empty() {
                return Err(MediaDecodeError::decode_failed(
                    format!("No audio samples decoded from {}", path.display()),
                    "Verify the file contains a non-empty audio track.".to_string(),
                ));
            }
            Ok(DecodedMedia {
                samples,
                decoder: MediaDecoder::Symphonia,
                decode_ms: started.elapsed().as_millis() as u64,
            })
        }
        Err(builtin_err) => {
            if !allow_ffmpeg {
                return Err(MediaDecodeError::unsupported(
                    format!("Built-in decoder failed for {}: {}", path.display(), builtin_err),
                    "Remove --no-ffmpeg to allow automatic ffmpeg fallback, or convert the input to WAV/MP4/MP3/FLAC/OGG.".to_string(),
                ));
            }
            decode_via_ffmpeg(path, &builtin_err.to_string(), started)
        }
    }
}

fn decode_via_ffmpeg(
    path: &Path,
    builtin_error: &str,
    started: Instant,
) -> Result<DecodedMedia, MediaDecodeError> {
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-v")
        .arg("error")
        .arg("-nostdin")
        .arg("-i")
        .arg(path)
        .arg("-vn")
        .arg("-ac")
        .arg("1")
        .arg("-ar")
        .arg("16000")
        .arg("-f")
        .arg("s16le")
        .arg("pipe:1");

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = match cmd.output() {
        Ok(out) => out,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Err(MediaDecodeError::unsupported(
                format!(
                    "Built-in decoder could not read {} ({}); fallback `ffmpeg` was not found on PATH.",
                    path.display(),
                    builtin_error
                ),
                "Install ffmpeg and add it to PATH, or convert the input to a format supported natively (WAV, MP3, FLAC, OGG/Opus, M4A, MP4, MOV, WebM, MKV).".to_string(),
            ));
        }
        Err(e) => {
            return Err(MediaDecodeError::decode_failed(
                format!("Failed to launch ffmpeg for {}: {}", path.display(), e),
                "Check that ffmpeg on PATH is executable and not blocked by security software."
                    .to_string(),
            ));
        }
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("exit status {}", output.status)
        } else {
            stderr
        };
        return Err(MediaDecodeError::decode_failed(
            format!(
                "Both built-in decoder ({}) and ffmpeg failed for {}: {}",
                builtin_error,
                path.display(),
                detail
            ),
            "Verify the file is not corrupted and contains a valid audio track.".to_string(),
        ));
    }

    let samples = s16le_bytes_to_f32(&output.stdout);
    if samples.is_empty() {
        return Err(MediaDecodeError::decode_failed(
            format!("ffmpeg produced no audio samples for {}", path.display()),
            "Verify the file contains a non-empty audio track.".to_string(),
        ));
    }

    Ok(DecodedMedia {
        samples,
        decoder: MediaDecoder::Ffmpeg,
        decode_ms: started.elapsed().as_millis() as u64,
    })
}

/// Convert signed 16-bit little-endian PCM bytes to normalized `f32` in `[-1.0, 1.0)`.
pub(crate) fn s16le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut samples = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let sample = i16::from_le_bytes([pair[0], pair[1]]);
        samples.push(sample as f32 / 32768.0);
    }
    samples
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s16le_bytes_to_f32_converts_extremes_and_ignores_trailing_byte() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&0i16.to_le_bytes());
        raw.extend_from_slice(&16384i16.to_le_bytes());
        raw.extend_from_slice(&i16::MIN.to_le_bytes());
        raw.push(0xFF); // odd trailing byte ignored

        let samples = s16le_bytes_to_f32(&raw);
        assert_eq!(samples.len(), 3);
        assert_eq!(samples[0], 0.0);
        assert!((samples[1] - 0.5).abs() < 1e-6);
        assert!((samples[2] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn decode_media_missing_file_returns_not_found() {
        let missing = Path::new("definitely_missing_seltranslate_media_12345.mp4");
        let err = decode_media(missing, false).expect_err("missing file must fail");
        assert_eq!(err.code, "file_not_found");
    }
}
