//! Default prompt and JSON Schema preset for Vision CLI (`--describe-image`).
//!
//! Kept intentionally general-purpose (description, visible text OCR, tags).
//! Callers with domain-specific taxonomies can override via `--prompt` /
//! `--prompt-file` and `--schema`.

use serde_json::{json, Value};

pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a precise visual analysis assistant. \
Describe images accurately based only on what is visible. \
Extract any visible text verbatim in its original language without inventing missing text. \
Do not speculate beyond visual evidence.";

pub const DEFAULT_USER_PROMPT: &str =
    "Describe this image concisely, extract any visible text (OCR), and provide descriptive tags.";

/// Default structured output schema used when `--json` / `--jsonl` is active
/// and the caller did not supply a custom `--prompt` / `--prompt-file` or `--schema`.
pub fn default_response_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["description", "ocr_text", "tags"],
        "properties": {
            "description": {
                "type": "string",
                "description": "Concise, accurate description of what is shown in the image."
            },
            "ocr_text": {
                "type": "string",
                "description": "All legible text visible in the image, verbatim in its original language. Empty string if none."
            },
            "tags": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Short descriptive keywords or tags for the image."
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_schema_has_expected_required_fields() {
        let schema = default_response_schema();
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], false);
        let required = schema["required"].as_array().unwrap();
        assert!(required.iter().any(|v| v == "description"));
        assert!(required.iter().any(|v| v == "ocr_text"));
        assert!(required.iter().any(|v| v == "tags"));
    }
}
