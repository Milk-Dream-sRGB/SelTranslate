//! SelTranslate: dedicated model selection for file transcription, including
//! per-language overrides, remembered batch selection, and optional CPU
//! spoken-language detection reusing Handy's `LanguageDetector`.

pub mod settings;

use std::path::PathBuf;
use std::sync::Arc;

use log::{info, warn};
use tauri::{AppHandle, Manager, State};

use crate::language_detection::UNSURE_RATIO;
use crate::managers::history::HistoryEntry;
use crate::managers::model::{canonical_language_code, ModelManager};
use crate::managers::transcription::TranscriptionManager;
use crate::managers::transcription_jobs::TranscriptionJobManager;

pub use settings::FileTranscriptionSettings;

/// Minimum top-1 probability over all 107 VoxLingua107 classes required to
/// treat a detected file language as confident enough to trigger an override.
const MIN_CONFIDENCE: f32 = 0.45;

/// Extracts a confident canonical language code from ranked detector
/// candidates, returning `None` when the prediction is weak or ambiguous.
pub fn pick_confident_language(candidates: &[(String, f32)]) -> Option<String> {
    let (top_label, top_p) = candidates.first()?;
    if !top_p.is_finite() || *top_p < MIN_CONFIDENCE {
        return None;
    }
    if let Some((_, second_p)) = candidates.get(1) {
        if second_p.is_finite() && *top_p < UNSURE_RATIO * *second_p {
            return None;
        }
    }
    let canonical = canonical_language_code(&top_label.trim().to_ascii_lowercase()).to_string();
    (!canonical.is_empty()).then_some(canonical)
}

/// Resolves which downloaded speech model should transcribe a file job.
/// Runs spoken-language detection only when `auto_select_by_language` is on,
/// no explicit per-file model was requested, and at least one language
/// override is configured.
pub fn resolve_model_for_job(
    app: &AppHandle,
    tm: &TranscriptionManager,
    samples: &[f32],
    explicit_model: Option<&str>,
) -> Option<String> {
    let file_settings = settings::load(app);
    let app_settings = crate::settings::get_settings(app);
    let mm = app.state::<Arc<ModelManager>>();

    let detected_language = if settings::needs_language_detection(&file_settings, explicit_model) {
        match tm.detect_spoken_language_all(samples) {
            Ok(Some(identified)) => {
                let picked = pick_confident_language(&identified.candidates);
                let top_summary = identified
                    .candidates
                    .iter()
                    .take(3)
                    .map(|(label, p)| format!("{label} {:.1}%", p * 100.0))
                    .collect::<Vec<_>>()
                    .join(", ");
                info!(
                    "File language detection: {} ({top_summary}; {} ms)",
                    picked.as_deref().unwrap_or("uncertain"),
                    identified.elapsed.as_millis()
                );
                picked
            }
            Ok(None) => {
                info!("File language detection: skipped (detector not downloaded or too little speech)");
                None
            }
            Err(e) => {
                warn!("File language detection failed: {e:#}; falling back to default file model");
                None
            }
        }
    } else {
        None
    };

    let resolved = settings::resolve_file_model(
        &file_settings,
        explicit_model,
        &app_settings.selected_language,
        &app_settings.selected_model,
        detected_language.as_deref(),
        |id| mm.get_model_info(id).is_some_and(|m| m.is_downloaded),
    )?;

    info!(
        "File transcription model: {} ({:?})",
        resolved.model_id, resolved.reason
    );
    Some(resolved.model_id)
}

#[tauri::command]
#[specta::specta]
pub fn get_file_transcription_settings(app: AppHandle) -> FileTranscriptionSettings {
    settings::load(&app)
}

#[tauri::command]
#[specta::specta]
pub fn set_file_transcription_settings(
    app: AppHandle,
    settings: FileTranscriptionSettings,
) -> Result<FileTranscriptionSettings, String> {
    settings::save(&app, &settings)
}

/// Adds an audio or video file to History and queues its transcription with an
/// optional explicit model ID (leaving `commands::history::transcribe_file`
/// untouched for upstream compatibility).
#[tauri::command]
#[specta::specta]
pub async fn transcribe_file_with_model(
    jobs: State<'_, Arc<TranscriptionJobManager>>,
    path: String,
    model_id: Option<String>,
) -> Result<HistoryEntry, String> {
    let jobs = Arc::clone(&jobs);
    tauri::async_runtime::spawn_blocking(move || {
        jobs.transcribe_file_with_model(PathBuf::from(path), model_id)
    })
    .await
    .map_err(|e| format!("Failed to read the file: {}", e))?
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cands(list: &[(&str, f32)]) -> Vec<(String, f32)> {
        list.iter().map(|(l, p)| ((*l).to_string(), *p)).collect()
    }

    #[test]
    fn pick_confident_language_accepts_clear_winner_and_canonicalizes() {
        assert_eq!(
            pick_confident_language(&cands(&[("iw", 0.85), ("en", 0.10)])),
            Some("he".to_string())
        );
        assert_eq!(
            pick_confident_language(&cands(&[("ru", 0.92), ("uk", 0.04)])),
            Some("ru".to_string())
        );
        assert_eq!(
            pick_confident_language(&cands(&[("no", 0.70)])),
            Some("nb".to_string())
        );
    }

    #[test]
    fn pick_confident_language_rejects_low_confidence_or_close_runner_up() {
        assert_eq!(
            pick_confident_language(&cands(&[("ru", 0.40), ("en", 0.10)])),
            None
        );
        assert_eq!(
            pick_confident_language(&cands(&[("ru", 0.52), ("uk", 0.40)])),
            None
        );
        assert_eq!(pick_confident_language(&cands(&[("ru", f32::NAN)])), None);
        assert_eq!(pick_confident_language(&[]), None);
    }
}
