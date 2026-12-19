//! SelTranslate: Vision CLI & Settings configuration, stored in its own
//! `"seltranslate_vision"` key of Handy's settings store so Handy's
//! `AppSettings` stays untouched.

use log::warn;
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri::AppHandle;
use tauri_plugin_store::StoreExt;

const STORE_KEY: &str = "seltranslate_vision";

pub const DEFAULT_MAX_TOKENS: u32 = 1024;
pub const DEFAULT_PARALLEL_SLOTS: u32 = 1;

/// Configuration for local Vision GGUF models (`--describe-image` and Settings UI).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Type)]
#[serde(default)]
pub struct VisionSettings {
    /// Default Vision GGUF model path (e.g. `Qwen3.5-9B-Q8_0.gguf`).
    pub model_path: String,
    /// Multimodal projector GGUF path (`mmproj-*.gguf`). Empty means auto-discover next to the model.
    pub mmproj_path: String,
    /// Keep the multimodal projector on CPU (`--no-mmproj-offload`) to save VRAM for large models.
    pub no_mmproj_offload: bool,
    /// Quantize KV cache to Q8_0 with Flash Attention (`-ctk q8_0 -ctv q8_0 -fa on`).
    pub quant_kv_cache: bool,
    /// Default max output tokens per image (`-n`, default: 1024).
    pub max_tokens: u32,
    /// Optional image token cap (`--image-max-tokens`); 0 means model default.
    pub image_max_tokens: u32,
    /// Parallel request slots (`-np`, default: 1).
    pub parallel_slots: u32,
}

impl Default for VisionSettings {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            mmproj_path: String::new(),
            no_mmproj_offload: false,
            quant_kv_cache: false,
            max_tokens: DEFAULT_MAX_TOKENS,
            image_max_tokens: 0,
            parallel_slots: DEFAULT_PARALLEL_SLOTS,
        }
    }
}

impl VisionSettings {
    /// Trims file paths and clamps numeric parameters to safe bounds.
    pub fn sanitized(mut self) -> Self {
        self.model_path = self.model_path.trim().to_string();
        self.mmproj_path = self.mmproj_path.trim().to_string();
        self.max_tokens = if self.max_tokens == 0 {
            DEFAULT_MAX_TOKENS
        } else {
            self.max_tokens.clamp(64, 16384)
        };
        self.image_max_tokens = if self.image_max_tokens == 0 {
            0
        } else {
            self.image_max_tokens.clamp(128, 16384)
        };
        self.parallel_slots = if self.parallel_slots == 0 {
            DEFAULT_PARALLEL_SLOTS
        } else {
            self.parallel_slots.clamp(1, 8)
        };
        self
    }

    /// Builds settings field-by-field from stored JSON: a missing or corrupt
    /// field falls back to its default instead of discarding the rest.
    fn from_stored(value: &serde_json::Value) -> (Self, bool) {
        if let Ok(settings) = serde_json::from_value::<Self>(value.clone()) {
            let sanitized = settings.sanitized();
            let unchanged = serde_json::to_value(&sanitized).ok().as_ref() == Some(value);
            return (sanitized, !unchanged);
        }
        let mut merged = serde_json::to_value(Self::default()).expect("vision settings serialize");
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
                    warn!("Vision settings: invalid '{key}', using the default");
                }
            }
        }
        let settings = serde_json::from_value::<Self>(merged)
            .unwrap_or_default()
            .sanitized();
        (settings, true)
    }
}

/// Loads Vision settings from Handy's settings store.
pub fn load(app: &AppHandle) -> VisionSettings {
    let Ok(store) = app.store(crate::portable::store_path(
        crate::settings::SETTINGS_STORE_PATH,
    )) else {
        warn!("Vision settings: store unavailable, using defaults");
        return VisionSettings::default();
    };
    let (settings, write_back) = match store.get(STORE_KEY) {
        Some(value) => VisionSettings::from_stored(&value),
        None => (VisionSettings::default(), true),
    };
    if write_back {
        if let Ok(value) = serde_json::to_value(&settings) {
            store.set(STORE_KEY, value);
        }
    }
    settings
}

/// Sanitizes and persists Vision settings.
pub fn save(app: &AppHandle, settings: &VisionSettings) -> Result<VisionSettings, String> {
    let sanitized = settings.clone().sanitized();
    let store = app
        .store(crate::portable::store_path(
            crate::settings::SETTINGS_STORE_PATH,
        ))
        .map_err(|e| format!("Failed to open the settings store: {e}"))?;
    let value = serde_json::to_value(&sanitized).map_err(|e| e.to_string())?;
    store.set(STORE_KEY, value);
    store
        .save()
        .map_err(|e| format!("Failed to persist vision settings: {e}"))?;
    Ok(sanitized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_benchmark_recommendations() {
        let s = VisionSettings::default();
        assert_eq!(s.max_tokens, 1024);
        assert_eq!(s.image_max_tokens, 0);
        assert_eq!(s.parallel_slots, 1);
        assert!(!s.no_mmproj_offload);
        assert!(!s.quant_kv_cache);
    }

    #[test]
    fn sanitized_clamps_and_trims() {
        let s = VisionSettings {
            model_path: "  E:\\models\\vision\\Qwen3.5-9B.gguf  ".into(),
            mmproj_path: "  ".into(),
            no_mmproj_offload: true,
            quant_kv_cache: true,
            max_tokens: 0,
            image_max_tokens: 32,
            parallel_slots: 99,
        }
        .sanitized();
        assert_eq!(s.model_path, r"E:\models\vision\Qwen3.5-9B.gguf");
        assert_eq!(s.mmproj_path, "");
        assert_eq!(s.max_tokens, 1024);
        assert_eq!(s.image_max_tokens, 128);
        assert_eq!(s.parallel_slots, 8);
    }

    #[test]
    fn from_stored_recovers_partial_corrupt_fields() {
        let raw = serde_json::json!({
            "model_path": "model.gguf",
            "max_tokens": "bad-type",
            "quant_kv_cache": true
        });
        let (parsed, dirty) = VisionSettings::from_stored(&raw);
        assert!(dirty);
        assert_eq!(parsed.model_path, "model.gguf");
        assert_eq!(parsed.max_tokens, 1024);
        assert!(parsed.quant_kv_cache);
    }
}
