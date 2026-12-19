//! SelTranslate: Vision model settings and Tauri commands for Settings UI.

pub mod settings;

use std::path::Path;
use tauri::AppHandle;

use settings::VisionSettings;

#[tauri::command]
#[specta::specta]
pub fn get_vision_settings(app: AppHandle) -> VisionSettings {
    settings::load(&app)
}

#[tauri::command]
#[specta::specta]
pub fn set_vision_settings(
    app: AppHandle,
    settings: VisionSettings,
) -> Result<VisionSettings, String> {
    settings::save(&app, &settings)
}

/// Auto-detect a matching `mmproj*.gguf` next to `model_path`.
#[tauri::command]
#[specta::specta]
pub fn vision_detect_mmproj(model_path: String) -> Option<String> {
    let trimmed = model_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = Path::new(trimmed);
    if !path.is_file() {
        return None;
    }
    crate::cli_vision::find_mmproj_for_model(path).map(|p| p.to_string_lossy().into_owned())
}
