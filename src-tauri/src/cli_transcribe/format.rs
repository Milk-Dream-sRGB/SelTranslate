//! Subtitle formatting (SRT / WebVTT) and output path resolution for CLI
//! transcription.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::merge::TimedSegment;

/// Resolved output paths for optional subtitle files of one input media file.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SubtitleTargets {
    pub srt: Option<PathBuf>,
    pub vtt: Option<PathBuf>,
}

fn secs_to_ms(secs: f64) -> u64 {
    if !secs.is_finite() || secs <= 0.0 {
        return 0;
    }
    (secs * 1000.0).round() as u64
}

fn format_hms_ms(total_ms: u64, decimal_sep: char) -> String {
    let ms = total_ms % 1000;
    let total_secs = total_ms / 1000;
    let secs = total_secs % 60;
    let total_mins = total_secs / 60;
    let mins = total_mins % 60;
    let hours = total_mins / 60;
    format!(
        "{:02}:{:02}:{:02}{}{:03}",
        hours, mins, secs, decimal_sep, ms
    )
}

fn normalize_cue_text(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Format segments as SubRip (`.srt`).
pub fn format_srt(segments: &[TimedSegment]) -> String {
    let mut out = String::new();
    let mut idx = 1usize;
    for seg in segments {
        let text = normalize_cue_text(&seg.text);
        if text.is_empty() {
            continue;
        }
        let start_ms = secs_to_ms(seg.start);
        let end_ms = secs_to_ms(seg.end).max(start_ms + 1);
        if idx > 1 {
            out.push('\n');
        }
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n",
            idx,
            format_hms_ms(start_ms, ','),
            format_hms_ms(end_ms, ','),
            text
        ));
        idx += 1;
    }
    out
}

/// Format segments as WebVTT (`.vtt`).
pub fn format_vtt(segments: &[TimedSegment]) -> String {
    let mut out = String::from("WEBVTT\n");
    for seg in segments {
        let text = normalize_cue_text(&seg.text);
        if text.is_empty() {
            continue;
        }
        let start_ms = secs_to_ms(seg.start);
        let end_ms = secs_to_ms(seg.end).max(start_ms + 1);
        out.push_str(&format!(
            "\n{} --> {}\n{}\n",
            format_hms_ms(start_ms, '.'),
            format_hms_ms(end_ms, '.'),
            text
        ));
    }
    out
}

/// Compact timestamp for human-readable plain-text `--timestamps` output.
pub fn format_plain_timestamp(secs: f64) -> String {
    let total_ms = secs_to_ms(secs);
    let ms = total_ms % 1000;
    let total_secs = total_ms / 1000;
    let s = total_secs % 60;
    let total_mins = total_secs / 60;
    let m = total_mins % 60;
    let h = total_mins / 60;
    if h > 0 {
        format!("{:02}:{:02}:{:02}.{:03}", h, m, s, ms)
    } else {
        format!("{:02}:{:02}.{:03}", m, s, ms)
    }
}

fn looks_like_dir(path: &Path) -> bool {
    if path.is_dir() {
        return true;
    }
    let s = path.to_string_lossy();
    s.ends_with('/') || s.ends_with('\\')
}

fn deduplicated_stem(dir: &Path, base_stem: &str, used_stems: &mut HashMap<PathBuf, usize>) -> String {
    let key = dir.join(base_stem);
    let count = used_stems.entry(key).or_insert(0);
    *count += 1;
    if *count == 1 {
        base_stem.to_string()
    } else {
        format!("{}_{}", base_stem, *count)
    }
}

/// Resolve `.srt` / `.vtt` output paths for one input file.
pub fn resolve_subtitle_paths(
    input: &Path,
    want_srt: bool,
    want_vtt: bool,
    out: Option<&Path>,
    out_dir: Option<&Path>,
    is_batch: bool,
    used_stems: &mut HashMap<PathBuf, usize>,
) -> Result<SubtitleTargets, String> {
    if !want_srt && !want_vtt {
        return Ok(SubtitleTargets::default());
    }

    let base_stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("transcript");

    let target_dir: Option<&Path> = if let Some(dir) = out_dir {
        Some(dir)
    } else if let Some(out_path) = out {
        if is_batch {
            if out_path.is_file() {
                return Err(format!(
                    "--out '{}' points to an existing file, which cannot be used in batch mode. Pass a directory or use --out-dir.",
                    out_path.display()
                ));
            }
            Some(out_path)
        } else if looks_like_dir(out_path) {
            Some(out_path)
        } else {
            // Single file with explicit file path.
            let srt = if want_srt {
                Some(if want_vtt {
                    out_path.with_extension("srt")
                } else {
                    out_path.to_path_buf()
                })
            } else {
                None
            };
            let vtt = if want_vtt {
                Some(if want_srt {
                    out_path.with_extension("vtt")
                } else {
                    out_path.to_path_buf()
                })
            } else {
                None
            };
            return Ok(SubtitleTargets { srt, vtt });
        }
    } else {
        None
    };

    if let Some(dir) = target_dir {
        let stem = deduplicated_stem(dir, base_stem, used_stems);
        return Ok(SubtitleTargets {
            srt: want_srt.then(|| dir.join(format!("{}.srt", stem))),
            vtt: want_vtt.then(|| dir.join(format!("{}.vtt", stem))),
        });
    }

    // Default: write next to the input file.
    Ok(SubtitleTargets {
        srt: want_srt.then(|| input.with_extension("srt")),
        vtt: want_vtt.then(|| input.with_extension("vtt")),
    })
}

/// Write UTF-8 subtitle content to disk, creating parent directories if needed.
pub fn write_subtitle_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create output directory '{}': {}",
                    parent.display(),
                    e
                )
            })?;
        }
    }
    fs::write(path, content)
        .map_err(|e| format!("Failed to write '{}': {}", path.display(), e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_srt_handles_hours_zero_duration_and_utf8() {
        let segments = vec![
            TimedSegment {
                start: 1.25,
                end: 1.25,
                text: "  Привет,\n   мир! ".to_string(),
            },
            TimedSegment {
                start: 3661.5,
                end: 3665.005,
                text: "Второй сегмент".to_string(),
            },
        ];

        let srt = format_srt(&segments);
        assert_eq!(
            srt,
            "1\n00:00:01,250 --> 00:00:01,251\nПривет, мир!\n\n2\n01:01:01,500 --> 01:01:05,005\nВторой сегмент\n"
        );
    }

    #[test]
    fn format_vtt_emits_header_and_dot_milliseconds() {
        let segments = vec![TimedSegment {
            start: 12.34,
            end: 15.8,
            text: "Hello world".to_string(),
        }];

        let vtt = format_vtt(&segments);
        assert_eq!(
            vtt,
            "WEBVTT\n\n00:00:12.340 --> 00:00:15.800\nHello world\n"
        );
    }

    #[test]
    fn resolve_subtitle_paths_covers_single_and_batch_modes() {
        let mut used = HashMap::new();

        // Default next to input
        let t = resolve_subtitle_paths(
            Path::new("/media/clip.mp4"),
            true,
            true,
            None,
            None,
            false,
            &mut used,
        )
        .unwrap();
        assert_eq!(t.srt, Some(PathBuf::from("/media/clip.srt")));
        assert_eq!(t.vtt, Some(PathBuf::from("/media/clip.vtt")));

        // Single file with explicit --out for single format
        let t = resolve_subtitle_paths(
            Path::new("/media/clip.mp4"),
            true,
            false,
            Some(Path::new("/out/custom_name.srt")),
            None,
            false,
            &mut used,
        )
        .unwrap();
        assert_eq!(t.srt, Some(PathBuf::from("/out/custom_name.srt")));
        assert_eq!(t.vtt, None);

        // Single file with explicit --out for both formats
        let t = resolve_subtitle_paths(
            Path::new("/media/clip.mp4"),
            true,
            true,
            Some(Path::new("/out/custom_base")),
            None,
            false,
            &mut used,
        )
        .unwrap();
        assert_eq!(t.srt, Some(PathBuf::from("/out/custom_base.srt")));
        assert_eq!(t.vtt, Some(PathBuf::from("/out/custom_base.vtt")));

        // Batch with --out-dir and colliding basenames
        let mut batch_used = HashMap::new();
        let t1 = resolve_subtitle_paths(
            Path::new("/a/take.mp4"),
            true,
            false,
            None,
            Some(Path::new("/subs")),
            true,
            &mut batch_used,
        )
        .unwrap();
        let t2 = resolve_subtitle_paths(
            Path::new("/b/take.mkv"),
            true,
            false,
            None,
            Some(Path::new("/subs")),
            true,
            &mut batch_used,
        )
        .unwrap();
        assert_eq!(t1.srt, Some(PathBuf::from("/subs/take.srt")));
        assert_eq!(t2.srt, Some(PathBuf::from("/subs/take_2.srt")));
    }
}
