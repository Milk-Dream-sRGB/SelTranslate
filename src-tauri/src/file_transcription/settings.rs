//! SelTranslate: settings and pure model-resolution rules for file
//! transcription, kept in their own `"seltranslate_file_transcription"` key of
//! Handy's settings store so Handy's `AppSettings` stays untouched.

use std::collections::BTreeMap;

use log::warn;
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri::AppHandle;
use tauri_plugin_store::StoreExt;

use crate::managers::model::canonical_language_code;

const STORE_KEY: &str = "seltranslate_file_transcription";

/// Dedicated file-transcription model configuration.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Default, Type)]
#[serde(default)]
pub struct FileTranscriptionSettings {
    /// Default speech model ID for file transcription.
    /// Empty string means "follow the dictation model".
    pub default_model: String,
    /// Per-language model overrides: canonical ISO language code (e.g. `"ru"`)
    /// mapped to a speech model ID.
    pub language_overrides: BTreeMap<String, String>,
    /// Last model chosen in History for a file or batch of files.
    /// Empty string means "use default / language rules".
    pub last_selected_model: String,
    /// When true, detect each file's spoken language and map it through
    /// `language_overrides`, falling back to `default_model` (then dictation)
    /// when uncertain or unmapped. Off by default.
    pub auto_select_by_language: bool,
}

impl FileTranscriptionSettings {
    /// Trims values, canonicalizes language keys (`iw -> he`, `no -> nb`, ...),
    /// and drops empty or `"auto"` override entries.
    pub fn sanitized(mut self) -> Self {
        self.default_model = self.default_model.trim().to_string();
        self.last_selected_model = self.last_selected_model.trim().to_string();
        let mut cleaned = BTreeMap::new();
        for (lang, model_id) in self.language_overrides {
            let trimmed_lang = lang.trim().to_ascii_lowercase();
            let trimmed_model = model_id.trim();
            if trimmed_lang.is_empty() || trimmed_lang == "auto" || trimmed_model.is_empty() {
                continue;
            }
            let canonical = canonical_language_code(&trimmed_lang).to_string();
            cleaned.insert(canonical, trimmed_model.to_string());
        }
        self.language_overrides = cleaned;
        self
    }

    /// Builds settings field-by-field from stored JSON: a missing or corrupt
    /// field gets its default instead of discarding the rest. The boolean says
    /// whether the stored value differed and should be written back.
    fn from_stored(value: &serde_json::Value) -> (Self, bool) {
        if let Ok(settings) = serde_json::from_value::<Self>(value.clone()) {
            let sanitized = settings.sanitized();
            let unchanged = serde_json::to_value(&sanitized).ok().as_ref() == Some(value);
            return (sanitized, !unchanged);
        }
        let mut merged = serde_json::to_value(Self::default()).expect("settings serialize");
        if let (Some(stored), Some(target)) = (value.as_object(), merged.as_object_mut()) {
            for (key, field) in stored {
                if !target.contains_key(key) {
                    continue;
                }
                let mut probe = target.clone();
                probe.insert(key.clone(), field.clone());
                if serde_json::from_value::<Self>(serde_json::Value::Object(probe)).is_ok() {
                    target.insert(key.clone(), field.clone());
                } else {
                    warn!("File transcription settings: invalid '{key}', using the default");
                }
            }
        }
        let settings = serde_json::from_value::<Self>(merged)
            .unwrap_or_default()
            .sanitized();
        (settings, true)
    }
}

/// Loads file transcription settings from Handy's settings store.
pub fn load(app: &AppHandle) -> FileTranscriptionSettings {
    let Ok(store) = app.store(crate::portable::store_path(
        crate::settings::SETTINGS_STORE_PATH,
    )) else {
        warn!("File transcription settings: store unavailable, using defaults");
        return FileTranscriptionSettings::default();
    };
    let (settings, write_back) = match store.get(STORE_KEY) {
        Some(value) => FileTranscriptionSettings::from_stored(&value),
        None => (FileTranscriptionSettings::default(), true),
    };
    if write_back {
        if let Ok(value) = serde_json::to_value(&settings) {
            store.set(STORE_KEY, value);
        }
    }
    settings
}

/// Sanitizes and persists file transcription settings.
pub fn save(
    app: &AppHandle,
    settings: &FileTranscriptionSettings,
) -> Result<FileTranscriptionSettings, String> {
    let sanitized = settings.clone().sanitized();
    let store = app
        .store(crate::portable::store_path(
            crate::settings::SETTINGS_STORE_PATH,
        ))
        .map_err(|e| format!("Failed to open the settings store: {e}"))?;
    let value = serde_json::to_value(&sanitized).map_err(|e| e.to_string())?;
    store.set(STORE_KEY, value);
    Ok(sanitized)
}

/// Why a particular model was chosen for a file transcription job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionReason {
    Explicit,
    LastSelected,
    DetectedLanguageOverride,
    SettingsLanguageOverride,
    DefaultFileModel,
    DictationFallback,
}

/// The resolved model ID and why it was selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedFileModel {
    pub model_id: String,
    pub reason: ResolutionReason,
}

/// Whether spoken-language detection should run before picking a model.
/// Skipped when an explicit model is requested, when auto-select is off, or
/// when no per-language overrides exist (detection could not change the pick).
pub fn needs_language_detection(
    settings: &FileTranscriptionSettings,
    explicit_model: Option<&str>,
) -> bool {
    explicit_model.map(str::trim).unwrap_or("").is_empty()
        && settings.auto_select_by_language
        && !settings.language_overrides.is_empty()
}

/// Picks the downloaded model to use for a file transcription job.
pub fn resolve_file_model(
    settings: &FileTranscriptionSettings,
    explicit_model: Option<&str>,
    app_selected_language: &str,
    app_dictation_model: &str,
    detected_language: Option<&str>,
    is_available: impl Fn(&str) -> bool,
) -> Option<ResolvedFileModel> {
    let available = |id: &str| -> Option<String> {
        let trimmed = id.trim();
        (!trimmed.is_empty() && is_available(trimmed)).then(|| trimmed.to_string())
    };
    let override_for = |lang: &str| -> Option<String> {
        let canonical = canonical_language_code(&lang.trim().to_ascii_lowercase()).to_string();
        settings
            .language_overrides
            .get(&canonical)
            .and_then(|model_id| available(model_id))
    };
    let default_or_dictation = || -> Option<ResolvedFileModel> {
        if let Some(model_id) = available(&settings.default_model) {
            return Some(ResolvedFileModel {
                model_id,
                reason: ResolutionReason::DefaultFileModel,
            });
        }
        available(app_dictation_model).map(|model_id| ResolvedFileModel {
            model_id,
            reason: ResolutionReason::DictationFallback,
        })
    };

    if let Some(model_id) = explicit_model.and_then(&available) {
        return Some(ResolvedFileModel {
            model_id,
            reason: ResolutionReason::Explicit,
        });
    }

    if settings.auto_select_by_language {
        if let Some(model_id) = detected_language.and_then(&override_for) {
            return Some(ResolvedFileModel {
                model_id,
                reason: ResolutionReason::DetectedLanguageOverride,
            });
        }
        return default_or_dictation();
    }

    if let Some(model_id) = available(&settings.last_selected_model) {
        return Some(ResolvedFileModel {
            model_id,
            reason: ResolutionReason::LastSelected,
        });
    }

    let lang = app_selected_language.trim();
    if !lang.is_empty() && !lang.eq_ignore_ascii_case("auto") {
        if let Some(model_id) = override_for(lang) {
            return Some(ResolvedFileModel {
                model_id,
                reason: ResolutionReason::SettingsLanguageOverride,
            });
        }
    }

    default_or_dictation()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn overrides(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    #[test]
    fn defaults_are_safe_and_auto_select_is_off() {
        let s = FileTranscriptionSettings::default();
        assert!(s.default_model.is_empty());
        assert!(s.language_overrides.is_empty());
        assert!(s.last_selected_model.is_empty());
        assert!(!s.auto_select_by_language);
    }

    #[test]
    fn from_stored_salvages_partial_and_corrupt_fields() {
        let stored = json!({
            "default_model": "whisper-large",
            "language_overrides": { "ru": "gigaam-v4" },
            "auto_select_by_language": "not-a-bool",
            "unknown_field": 42
        });
        let (s, write_back) = FileTranscriptionSettings::from_stored(&stored);
        assert!(write_back);
        assert_eq!(s.default_model, "whisper-large");
        assert_eq!(s.language_overrides, overrides(&[("ru", "gigaam-v4")]));
        assert!(!s.auto_select_by_language);
        assert!(s.last_selected_model.is_empty());

        let complete = serde_json::to_value(&s).unwrap();
        let (round_trip, write_back) = FileTranscriptionSettings::from_stored(&complete);
        assert_eq!(round_trip, s);
        assert!(!write_back);
    }

    #[test]
    fn sanitizes_override_keys_with_canonical_codes_and_drops_empty() {
        let s = FileTranscriptionSettings {
            default_model: "  whisper-turbo  ".into(),
            language_overrides: overrides(&[
                (" IW ", "whisper-he"),
                ("NO", "whisper-nb"),
                ("auto", "should-drop"),
                ("", "should-drop"),
                ("ru", "   "),
                (" RU ", " gigaam-v4 "),
            ]),
            last_selected_model: "  parakeet  ".into(),
            auto_select_by_language: false,
        }
        .sanitized();

        assert_eq!(s.default_model, "whisper-turbo");
        assert_eq!(s.last_selected_model, "parakeet");
        assert_eq!(
            s.language_overrides,
            overrides(&[
                ("he", "whisper-he"),
                ("nb", "whisper-nb"),
                ("ru", "gigaam-v4"),
            ])
        );
    }

    #[test]
    fn explicit_model_wins_over_everything_when_available_and_falls_through_when_missing() {
        let s = FileTranscriptionSettings {
            default_model: "whisper-large".into(),
            language_overrides: overrides(&[("ru", "gigaam-v4")]),
            last_selected_model: "parakeet".into(),
            auto_select_by_language: true,
        };
        let all_ok = |_: &str| true;
        let picked = resolve_file_model(&s, Some("custom-model"), "ru", "dictation", Some("ru"), all_ok);
        assert_eq!(
            picked,
            Some(ResolvedFileModel {
                model_id: "custom-model".into(),
                reason: ResolutionReason::Explicit,
            })
        );

        let missing_explicit = |id: &str| id != "custom-model";
        let fallback = resolve_file_model(
            &s,
            Some("custom-model"),
            "ru",
            "dictation",
            Some("ru"),
            missing_explicit,
        );
        assert_eq!(
            fallback,
            Some(ResolvedFileModel {
                model_id: "gigaam-v4".into(),
                reason: ResolutionReason::DetectedLanguageOverride,
            })
        );
    }

    #[test]
    fn last_selected_model_is_used_when_auto_select_is_off() {
        let s = FileTranscriptionSettings {
            default_model: "whisper-large".into(),
            language_overrides: overrides(&[("ru", "gigaam-v4")]),
            last_selected_model: "parakeet".into(),
            auto_select_by_language: false,
        };
        let picked = resolve_file_model(&s, None, "ru", "dictation", None, |_| true);
        assert_eq!(
            picked,
            Some(ResolvedFileModel {
                model_id: "parakeet".into(),
                reason: ResolutionReason::LastSelected,
            })
        );
    }

    #[test]
    fn settings_language_override_applies_when_explicit_language_configured() {
        let s = FileTranscriptionSettings {
            default_model: "whisper-large".into(),
            language_overrides: overrides(&[("ru", "gigaam-v4"), ("he", "whisper-he")]),
            last_selected_model: String::new(),
            auto_select_by_language: false,
        };
        // Explicit Russian in settings -> Russian override.
        assert_eq!(
            resolve_file_model(&s, None, "ru", "dictation", None, |_| true),
            Some(ResolvedFileModel {
                model_id: "gigaam-v4".into(),
                reason: ResolutionReason::SettingsLanguageOverride,
            })
        );
        // Legacy alias in settings -> canonical override.
        assert_eq!(
            resolve_file_model(&s, None, "iw", "dictation", None, |_| true),
            Some(ResolvedFileModel {
                model_id: "whisper-he".into(),
                reason: ResolutionReason::SettingsLanguageOverride,
            })
        );
        // Language without override -> default file model.
        assert_eq!(
            resolve_file_model(&s, None, "en", "dictation", None, |_| true),
            Some(ResolvedFileModel {
                model_id: "whisper-large".into(),
                reason: ResolutionReason::DefaultFileModel,
            })
        );
        // Auto in settings with auto_select_by_language off -> default file model.
        assert_eq!(
            resolve_file_model(&s, None, "auto", "dictation", None, |_| true),
            Some(ResolvedFileModel {
                model_id: "whisper-large".into(),
                reason: ResolutionReason::DefaultFileModel,
            })
        );
    }

    #[test]
    fn auto_select_uses_detected_language_override_and_falls_back_when_uncertain_or_unmapped() {
        let s = FileTranscriptionSettings {
            default_model: "whisper-large".into(),
            language_overrides: overrides(&[("ru", "gigaam-v4")]),
            last_selected_model: "parakeet".into(),
            auto_select_by_language: true,
        };
        // Confident Russian detection -> override (ignores last_selected_model).
        assert_eq!(
            resolve_file_model(&s, None, "en", "dictation", Some("ru"), |_| true),
            Some(ResolvedFileModel {
                model_id: "gigaam-v4".into(),
                reason: ResolutionReason::DetectedLanguageOverride,
            })
        );
        // Detected language without override -> default file model.
        assert_eq!(
            resolve_file_model(&s, None, "ru", "dictation", Some("en"), |_| true),
            Some(ResolvedFileModel {
                model_id: "whisper-large".into(),
                reason: ResolutionReason::DefaultFileModel,
            })
        );
        // Uncertain or missing detector (None) -> default file model.
        assert_eq!(
            resolve_file_model(&s, None, "ru", "dictation", None, |_| true),
            Some(ResolvedFileModel {
                model_id: "whisper-large".into(),
                reason: ResolutionReason::DefaultFileModel,
            })
        );
    }

    #[test]
    fn deleted_override_or_default_falls_back_to_default_then_dictation() {
        let s = FileTranscriptionSettings {
            default_model: "whisper-large".into(),
            language_overrides: overrides(&[("ru", "gigaam-v4")]),
            last_selected_model: String::new(),
            auto_select_by_language: false,
        };
        // Override deleted -> default file model.
        assert_eq!(
            resolve_file_model(&s, None, "ru", "dictation", None, |id| id != "gigaam-v4"),
            Some(ResolvedFileModel {
                model_id: "whisper-large".into(),
                reason: ResolutionReason::DefaultFileModel,
            })
        );
        // Both override and default deleted -> dictation model.
        assert_eq!(
            resolve_file_model(&s, None, "ru", "dictation", None, |id| id == "dictation"),
            Some(ResolvedFileModel {
                model_id: "dictation".into(),
                reason: ResolutionReason::DictationFallback,
            })
        );
        // Nothing downloaded -> None.
        assert_eq!(resolve_file_model(&s, None, "ru", "dictation", None, |_| false), None);
    }

    #[test]
    fn needs_language_detection_skips_when_explicit_or_off_or_no_overrides() {
        let with_overrides = FileTranscriptionSettings {
            default_model: "whisper-large".into(),
            language_overrides: overrides(&[("ru", "gigaam-v4")]),
            last_selected_model: String::new(),
            auto_select_by_language: true,
        };
        assert!(needs_language_detection(&with_overrides, None));
        assert!(needs_language_detection(&with_overrides, Some("   ")));
        assert!(!needs_language_detection(&with_overrides, Some("parakeet")));

        let off = FileTranscriptionSettings {
            auto_select_by_language: false,
            ..with_overrides.clone()
        };
        assert!(!needs_language_detection(&off, None));

        let empty_overrides = FileTranscriptionSettings {
            language_overrides: BTreeMap::new(),
            ..with_overrides
        };
        assert!(!needs_language_detection(&empty_overrides, None));
    }
}
