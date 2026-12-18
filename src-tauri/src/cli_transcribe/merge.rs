//! Timestamp capability planning, chunk-offset shifting, token-to-word
//! reconstruction, and word-to-segment grouping for CLI transcription output.

use serde::Serialize;
use transcribe_cpp::{TimestampKind, Token, Transcript};

/// Timestamp granularity requested by the CLI user.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestedTimestamps {
    None,
    Segment,
    Word,
}

/// Non-fatal structured warning emitted to JSON and stderr.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CliWarning {
    pub code: String,
    pub message: String,
    pub suggestion: String,
}

/// One phrase/sentence segment with file-relative seconds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimedSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// One word with file-relative seconds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimedWord {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Merged timing data across all chunks of a file.
#[derive(Debug, Clone)]
pub struct MergedTimings {
    pub requested: RequestedTimestamps,
    pub actual: TimestampKind,
    pub segments: Vec<TimedSegment>,
    pub words: Vec<TimedWord>,
    pub warnings: Vec<CliWarning>,
    pub capability_mismatch: bool,
}

/// Human/JSON string name for `transcribe_cpp::TimestampKind`.
pub fn timestamp_kind_str(kind: TimestampKind) -> &'static str {
    match kind {
        TimestampKind::None => "none",
        TimestampKind::Auto => "auto",
        TimestampKind::Segment => "segment",
        TimestampKind::Word => "word",
        TimestampKind::Token => "token",
    }
}

fn timestamp_rank(kind: TimestampKind) -> u8 {
    match kind {
        TimestampKind::None => 0,
        TimestampKind::Auto => 0,
        TimestampKind::Segment => 1,
        TimestampKind::Word => 2,
        TimestampKind::Token => 3,
    }
}

fn ms_to_secs(ms: i64) -> f64 {
    let clamped = ms.max(0);
    (clamped as f64) / 1000.0
}

/// Decide what `TimestampKind` to ask `transcribe-cpp` for, given what the user
/// requested and what the loaded model advertises in `Capabilities::max_timestamp_kind`.
///
/// Returns `(run_timestamp_kind, warnings, capability_mismatch)`.
pub fn plan_timestamp_request(
    requested: RequestedTimestamps,
    max_supported: TimestampKind,
    model_id: &str,
) -> (TimestampKind, Vec<CliWarning>, bool) {
    match requested {
        RequestedTimestamps::None => (TimestampKind::Auto, Vec::new(), false),
        RequestedTimestamps::Segment => match max_supported {
            TimestampKind::None => (
                TimestampKind::Auto,
                vec![CliWarning {
                    code: "timestamps_unsupported".to_string(),
                    message: format!("Model '{}' does not support timestamps.", model_id),
                    suggestion: "Select a timestamp-capable model with --model (for example Whisper for segment timestamps, or Parakeet/GigaAM for word/token timestamps; run --list-models to see installed models), or omit --timestamps/--srt/--vtt.".to_string(),
                }],
                true,
            ),
            TimestampKind::Word | TimestampKind::Token => (TimestampKind::Word, Vec::new(), false),
            TimestampKind::Segment | TimestampKind::Auto => {
                (TimestampKind::Segment, Vec::new(), false)
            }
        },
        RequestedTimestamps::Word => match max_supported {
            TimestampKind::None => (
                TimestampKind::Auto,
                vec![CliWarning {
                    code: "timestamps_unsupported".to_string(),
                    message: format!("Model '{}' does not support timestamps.", model_id),
                    suggestion: "Select a word/token-capable model with --model (such as Parakeet or GigaAM; run --list-models to see installed models), or omit --word-timestamps.".to_string(),
                }],
                true,
            ),
            TimestampKind::Segment => (
                TimestampKind::Segment,
                vec![CliWarning {
                    code: "word_timestamps_unavailable".to_string(),
                    message: format!(
                        "Model '{}' supports segment-level timestamps only, not word-level timestamps.",
                        model_id
                    ),
                    suggestion: "Falling back to segment-level timestamps. For word-level timings use a word/token-capable model such as Parakeet or GigaAM (run --list-models), or pass --timestamps.".to_string(),
                }],
                true,
            ),
            TimestampKind::Word | TimestampKind::Token | TimestampKind::Auto => {
                (TimestampKind::Word, Vec::new(), false)
            }
        },
    }
}

/// Merge per-chunk `(chunk_offset_ms, Transcript)` outputs into file-relative
/// segments and words, synthesizing segments from words when a CTC/RNNT model
/// emits word/token timings without phrase segments.
pub fn merge_chunk_timings(
    chunks: &[(i64, Transcript)],
    requested: RequestedTimestamps,
    mut warnings: Vec<CliWarning>,
    mut capability_mismatch: bool,
    model_id: &str,
    final_text: &str,
) -> MergedTimings {
    let mut actual = TimestampKind::None;
    let mut segments: Vec<TimedSegment> = Vec::new();
    let mut words: Vec<TimedWord> = Vec::new();

    for (offset_ms, transcript) in chunks {
        if timestamp_rank(transcript.timestamp_kind) > timestamp_rank(actual) {
            actual = transcript.timestamp_kind;
        }

        for seg in &transcript.segments {
            let text = seg.text.trim();
            if text.is_empty() {
                continue;
            }
            let start_ms = (seg.t0_ms + *offset_ms).max(0);
            let end_ms = (seg.t1_ms + *offset_ms).max(start_ms);
            segments.push(TimedSegment {
                start: ms_to_secs(start_ms),
                end: ms_to_secs(end_ms),
                text: text.to_string(),
            });
        }

        if !transcript.words.is_empty() {
            for w in &transcript.words {
                let text = w.text.trim();
                if text.is_empty() {
                    continue;
                }
                let start_ms = (w.t0_ms + *offset_ms).max(0);
                let end_ms = (w.t1_ms + *offset_ms).max(start_ms);
                words.push(TimedWord {
                    start: ms_to_secs(start_ms),
                    end: ms_to_secs(end_ms),
                    text: text.to_string(),
                });
            }
        } else if requested != RequestedTimestamps::None && !transcript.tokens.is_empty() {
            words.extend(tokens_to_words(&transcript.tokens, *offset_ms));
        }
    }

    if segments.is_empty() && !words.is_empty() {
        segments = words_to_segments(&words);
    }

    // Refine `actual` when reconstructed or present timings exist even if the
    // backend left `timestamp_kind` as `Auto`/`None`.
    if actual == TimestampKind::None {
        if !words.is_empty() {
            actual = TimestampKind::Word;
        } else if !segments.is_empty() {
            actual = TimestampKind::Segment;
        }
    }

    let has_text = !final_text.trim().is_empty();
    let has_warning = |ws: &[CliWarning], code: &str| ws.iter().any(|w| w.code == code);

    if requested != RequestedTimestamps::None
        && has_text
        && segments.is_empty()
        && !has_warning(&warnings, "timestamps_unsupported")
    {
        capability_mismatch = true;
        warnings.push(CliWarning {
            code: "timestamps_unavailable_in_output".to_string(),
            message: format!(
                "Model '{}' produced text but returned no timestamp segments.",
                model_id
            ),
            suggestion: "Try another timestamp-capable model with --model (for example Whisper, Parakeet, or GigaAM; run --list-models), or omit --timestamps/--srt/--vtt.".to_string(),
        });
    } else if requested == RequestedTimestamps::Word
        && has_text
        && words.is_empty()
        && !segments.is_empty()
        && !has_warning(&warnings, "word_timestamps_unavailable")
        && !has_warning(&warnings, "timestamps_unsupported")
    {
        capability_mismatch = true;
        warnings.push(CliWarning {
            code: "word_timestamps_unavailable".to_string(),
            message: format!(
                "Model '{}' returned segment timestamps without word-level timings.",
                model_id
            ),
            suggestion: "Using segment-level timestamps instead. For word-level timings use a word/token-capable model such as Parakeet or GigaAM (run --list-models).".to_string(),
        });
    }

    MergedTimings {
        requested,
        actual,
        segments,
        words,
        warnings,
        capability_mismatch,
    }
}

fn is_special_token_text(raw: &str) -> bool {
    let t = raw.trim();
    t.is_empty()
        || (t.starts_with("<|") && t.ends_with("|>"))
        || (t.starts_with('[') && t.ends_with(']') && t.len() > 2)
}

/// Reconstruct whole words from timed subword tokens (SentencePiece `'▁'` or
/// whitespace-prefixed BPE tokens), adding `offset_ms` to each timestamp.
pub(crate) fn tokens_to_words(tokens: &[Token], offset_ms: i64) -> Vec<TimedWord> {
    let mut out: Vec<TimedWord> = Vec::new();
    let mut cur_text = String::new();
    let mut cur_start_ms: Option<i64> = None;
    let mut cur_end_ms: i64 = 0;

    let flush = |out: &mut Vec<TimedWord>,
                 cur_text: &mut String,
                 cur_start_ms: &mut Option<i64>,
                 cur_end_ms: i64| {
        if let Some(start_ms) = cur_start_ms.take() {
            let trimmed = cur_text.trim();
            if !trimmed.is_empty() {
                out.push(TimedWord {
                    start: ms_to_secs(start_ms),
                    end: ms_to_secs(cur_end_ms.max(start_ms)),
                    text: trimmed.to_string(),
                });
            }
            cur_text.clear();
        }
    };

    for tok in tokens {
        if is_special_token_text(&tok.text) {
            continue;
        }
        let starts_new_word = tok.text.starts_with(' ')
            || tok.text.starts_with('\t')
            || tok.text.starts_with('\n')
            || tok.text.starts_with('\u{2581}');
        let piece = tok.text.trim_start_matches([' ', '\t', '\n', '\u{2581}']);
        if piece.is_empty() {
            continue;
        }
        let start_ms = (tok.t0_ms + offset_ms).max(0);
        let end_ms = (tok.t1_ms + offset_ms).max(start_ms);

        if starts_new_word && cur_start_ms.is_some() {
            flush(&mut out, &mut cur_text, &mut cur_start_ms, cur_end_ms);
        }
        if cur_start_ms.is_none() {
            cur_start_ms = Some(start_ms);
            cur_end_ms = end_ms;
        } else {
            cur_end_ms = cur_end_ms.max(end_ms);
        }
        cur_text.push_str(piece);
    }

    flush(&mut out, &mut cur_text, &mut cur_start_ms, cur_end_ms);
    out
}

/// Group timed words into readable subtitle/phrase segments when a model emits
/// word/token timestamps without segment boundaries.
pub(crate) fn words_to_segments(words: &[TimedWord]) -> Vec<TimedSegment> {
    const PAUSE_SPLIT_SECS: f64 = 0.7;
    const MAX_WORDS_PER_SEGMENT: usize = 12;
    const MAX_CHARS_PER_SEGMENT: usize = 80;
    const MAX_DURATION_SECS: f64 = 6.0;

    let mut segments: Vec<TimedSegment> = Vec::new();
    let mut buf: Vec<&TimedWord> = Vec::new();
    let mut buf_chars: usize = 0;

    let flush = |segments: &mut Vec<TimedSegment>, buf: &mut Vec<&TimedWord>, buf_chars: &mut usize| {
        if buf.is_empty() {
            return;
        }
        let start = buf.first().unwrap().start;
        let end = buf.last().unwrap().end.max(start);
        let text = buf
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        segments.push(TimedSegment { start, end, text });
        buf.clear();
        *buf_chars = 0;
    };

    for word in words {
        if let Some(prev) = buf.last() {
            let gap = word.start - prev.end;
            let duration = word.end - buf[0].start;
            let projected_chars = buf_chars + 1 + word.text.chars().count();
            if gap >= PAUSE_SPLIT_SECS
                || buf.len() >= MAX_WORDS_PER_SEGMENT
                || projected_chars > MAX_CHARS_PER_SEGMENT
                || duration > MAX_DURATION_SECS
            {
                flush(&mut segments, &mut buf, &mut buf_chars);
            }
        }

        if !buf.is_empty() {
            buf_chars += 1;
        }
        buf_chars += word.text.chars().count();
        buf.push(word);

        if matches!(
            word.text.chars().last(),
            Some('.' | '!' | '?' | '…')
        ) {
            flush(&mut segments, &mut buf, &mut buf_chars);
        }
    }

    flush(&mut segments, &mut buf, &mut buf_chars);
    segments
}

#[cfg(test)]
mod tests {
    use super::*;
    use transcribe_cpp::{Segment, Word};

    fn make_seg(t0_ms: i64, t1_ms: i64, text: &str) -> Segment {
        Segment {
            t0_ms,
            t1_ms,
            text: text.to_string(),
            ..Default::default()
        }
    }

    fn make_word(t0_ms: i64, t1_ms: i64, text: &str) -> Word {
        Word {
            t0_ms,
            t1_ms,
            text: text.to_string(),
            ..Default::default()
        }
    }

    fn make_token(t0_ms: i64, t1_ms: i64, text: &str) -> Token {
        Token {
            t0_ms,
            t1_ms,
            text: text.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn plan_timestamp_request_warns_on_unsupported_and_segment_only() {
        let (_, w_none, mismatch) =
            plan_timestamp_request(RequestedTimestamps::Segment, TimestampKind::None, "moonshine");
        assert!(mismatch);
        assert_eq!(w_none.len(), 1);
        assert_eq!(w_none[0].code, "timestamps_unsupported");

        let (kind, w_seg, mismatch) =
            plan_timestamp_request(RequestedTimestamps::Word, TimestampKind::Segment, "whisper");
        assert!(mismatch);
        assert_eq!(kind, TimestampKind::Segment);
        assert_eq!(w_seg.len(), 1);
        assert_eq!(w_seg[0].code, "word_timestamps_unavailable");

        let (kind, w_tok, mismatch) =
            plan_timestamp_request(RequestedTimestamps::Word, TimestampKind::Token, "parakeet");
        assert!(!mismatch);
        assert_eq!(kind, TimestampKind::Word);
        assert!(w_tok.is_empty());
    }

    #[test]
    fn merge_chunk_timings_shifts_segments_and_words_by_chunk_offsets() {
        let c0 = Transcript {
            text: "Hello world".to_string(),
            timestamp_kind: TimestampKind::Word,
            segments: vec![make_seg(500, 1800, " Hello world ")],
            words: vec![make_word(500, 1100, "Hello"), make_word(1150, 1800, "world")],
            ..Default::default()
        };
        let c1 = Transcript {
            text: "Next chunk".to_string(),
            timestamp_kind: TimestampKind::Word,
            segments: vec![make_seg(250, 1500, "Next chunk")],
            words: vec![make_word(250, 800, "Next"), make_word(850, 1500, "chunk")],
            ..Default::default()
        };

        let merged = merge_chunk_timings(
            &[(0, c0), (30_000, c1)],
            RequestedTimestamps::Word,
            Vec::new(),
            false,
            "parakeet",
            "Hello world Next chunk",
        );

        assert!(!merged.capability_mismatch);
        assert!(merged.warnings.is_empty());
        assert_eq!(merged.segments.len(), 2);
        assert_eq!(merged.segments[0].start, 0.5);
        assert_eq!(merged.segments[0].end, 1.8);
        assert_eq!(merged.segments[1].start, 30.25);
        assert_eq!(merged.segments[1].end, 31.5);
        assert_eq!(merged.words.len(), 4);
        assert_eq!(merged.words[2].start, 30.25);
        assert_eq!(merged.words[3].end, 31.5);
    }

    #[test]
    fn tokens_to_words_merges_subwords_and_skips_special_tokens() {
        let tokens = vec![
            make_token(0, 100, "<|startoftranscript|>"),
            make_token(100, 300, "\u{2581}При"),
            make_token(300, 500, "вет"),
            make_token(600, 900, " мир!"),
            make_token(900, 1000, "[BLANK_AUDIO]"),
        ];
        let words = tokens_to_words(&tokens, 10_000);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "Привет");
        assert_eq!(words[0].start, 10.1);
        assert_eq!(words[0].end, 10.5);
        assert_eq!(words[1].text, "мир!");
        assert_eq!(words[1].start, 10.6);
        assert_eq!(words[1].end, 10.9);
    }

    #[test]
    fn words_to_segments_splits_on_punctuation_and_pauses() {
        let words = vec![
            TimedWord {
                start: 0.0,
                end: 0.4,
                text: "Привет.".to_string(),
            },
            TimedWord {
                start: 0.5,
                end: 0.9,
                text: "Как".to_string(),
            },
            TimedWord {
                start: 0.95,
                end: 1.3,
                text: "дела".to_string(),
            },
            TimedWord {
                start: 2.5,
                end: 3.0,
                text: "Отлично".to_string(),
            },
        ];
        let segs = words_to_segments(&words);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].text, "Привет.");
        assert_eq!(segs[1].text, "Как дела");
        assert_eq!(segs[2].text, "Отлично");
    }

    #[test]
    fn merge_warns_when_text_has_no_segments() {
        let c0 = Transcript {
            text: "Some text".to_string(),
            timestamp_kind: TimestampKind::None,
            ..Default::default()
        };
        let merged = merge_chunk_timings(
            &[(0, c0)],
            RequestedTimestamps::Segment,
            Vec::new(),
            false,
            "unknown-model",
            "Some text",
        );
        assert!(merged.capability_mismatch);
        assert_eq!(merged.warnings.len(), 1);
        assert_eq!(merged.warnings[0].code, "timestamps_unavailable_in_output");
    }
}
