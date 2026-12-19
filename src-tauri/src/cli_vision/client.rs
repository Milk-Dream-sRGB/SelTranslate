//! Multimodal HTTP client for local `llama-server` `/v1/chat/completions`.
//!
//! Kept separate from `crate::llm_client` (which is text-only for translation
//! and post-processing) so Vision support adds zero diff to upstream callers.

use std::path::Path;
use std::time::Duration;

use base64::Engine;
use serde::Deserialize;
use serde_json::{json, Value};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone)]
pub struct VisionRequest {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    pub system_prompt: Option<String>,
    pub user_prompt: String,
    pub image_data_url: String,
    pub max_tokens: u32,
    pub json_schema: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct VisionResponse {
    pub raw_text: String,
    pub parsed: Option<Value>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ApiChatResponse {
    choices: Vec<ApiChoice>,
    #[serde(default)]
    usage: Option<ApiUsage>,
}

#[derive(Debug, Deserialize)]
struct ApiChoice {
    message: ApiMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiMessage {
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
}

/// Build a dedicated loopback HTTP client that bypasses system proxies.
pub fn build_http_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(REQUEST_TIMEOUT)
        .build()
        .map_err(|e| format!("Failed to build HTTP client: {e}"))
}

/// Detect image MIME type from magic bytes, falling back to file extension.
pub fn detect_mime_type(path: &Path, bytes: &[u8]) -> Result<&'static str, String> {
    if bytes.is_empty() {
        return Err(format!("Image file is empty: {}", path.display()));
    }
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return Ok("image/jpeg");
    }
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return Ok("image/png");
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Ok("image/webp");
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return Ok("image/gif");
    }
    if bytes.len() >= 2 && &bytes[..2] == b"BM" {
        return Ok("image/bmp");
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "jpg" | "jpeg" => Ok("image/jpeg"),
        "png" => Ok("image/png"),
        "webp" => Ok("image/webp"),
        "gif" => Ok("image/gif"),
        "bmp" => Ok("image/bmp"),
        _ => Err(format!(
            "Unsupported or unrecognized image format: {}",
            path.display()
        )),
    }
}

/// Encode raw image bytes as a base64 `data:<mime>;base64,...` URL.
pub fn encode_image_data_url(path: &Path, bytes: &[u8]) -> Result<String, String> {
    let mime = detect_mime_type(path, bytes)?;
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    Ok(format!("data:{mime};base64,{encoded}"))
}

/// Build the OpenAI-compatible `/v1/chat/completions` JSON request body.
pub fn build_request_body(req: &VisionRequest) -> Value {
    let mut messages = Vec::new();
    if let Some(ref sys) = req.system_prompt {
        if !sys.trim().is_empty() {
            messages.push(json!({
                "role": "system",
                "content": sys,
            }));
        }
    }
    messages.push(json!({
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {
                    "url": req.image_data_url,
                }
            },
            {
                "type": "text",
                "text": req.user_prompt,
            }
        ]
    }));

    let mut body = json!({
        "model": req.model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": req.max_tokens,
    });

    if let Some(ref schema) = req.json_schema {
        body["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "vision_output",
                "strict": true,
                "schema": schema,
            }
        });
    }

    body
}

/// Strip optional ```json ... ``` markdown code fences around a JSON response.
fn strip_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest
            .split_once('\n')
            .map(|(_, body)| body)
            .unwrap_or(rest);
        if let Some(inner) = after_lang.strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}

fn parse_chat_response(
    text: &str,
    json_schema: Option<&Value>,
) -> Result<VisionResponse, String> {
    let parsed_api: ApiChatResponse = serde_json::from_str(text)
        .map_err(|e| format!("Failed to parse llama-server response JSON: {e}"))?;

    let choice = parsed_api
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| "llama-server returned no choices in Vision response".to_string())?;

    if choice.finish_reason.as_deref() == Some("length") {
        return Err(
            "Vision response was truncated (finish_reason=length); increase --max-tokens"
                .to_string(),
        );
    }

    let raw_text = choice
        .message
        .content
        .unwrap_or_default()
        .trim()
        .to_string();

    if raw_text.is_empty() {
        return Err("llama-server returned an empty Vision response".to_string());
    }

    let parsed = if json_schema.is_some() {
        let candidate = strip_json_fence(&raw_text);
        let value = serde_json::from_str::<Value>(candidate)
            .map_err(|e| format!("Model response is not valid JSON for requested schema: {e}"))?;
        Some(value)
    } else {
        let candidate = strip_json_fence(&raw_text);
        serde_json::from_str::<Value>(candidate)
            .ok()
            .filter(|v| v.is_object() || v.is_array())
    };

    Ok(VisionResponse {
        raw_text,
        parsed,
        prompt_tokens: parsed_api.usage.as_ref().and_then(|u| u.prompt_tokens),
        completion_tokens: parsed_api.usage.as_ref().and_then(|u| u.completion_tokens),
    })
}

/// Send one multimodal chat completion request to `llama-server`.
pub async fn send_vision_request(
    client: &reqwest::Client,
    req: &VisionRequest,
) -> Result<VisionResponse, String> {
    let url = format!("{}/chat/completions", req.base_url.trim_end_matches('/'));
    let body = build_request_body(req);

    let mut builder = client.post(&url).json(&body);
    if !req.api_key.is_empty() {
        builder = builder.bearer_auth(&req.api_key);
    }

    let response = builder
        .send()
        .await
        .map_err(|e| format!("Vision HTTP request failed: {e}"))?;

    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|e| format!("Failed to read Vision HTTP response: {e}"))?;

    if !status.is_success() {
        let snippet: String = text.chars().take(400).collect();
        return Err(format!("llama-server returned HTTP {status}: {snippet}"));
    }

    parse_chat_response(&text, req.json_schema.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_mime_from_magic_bytes_and_extension() {
        assert_eq!(
            detect_mime_type(Path::new("a.bin"), &[0xFF, 0xD8, 0xFF, 0xE0]).unwrap(),
            "image/jpeg"
        );
        assert_eq!(
            detect_mime_type(Path::new("a.bin"), b"\x89PNG\r\n\x1a\nrest").unwrap(),
            "image/png"
        );
        assert_eq!(
            detect_mime_type(Path::new("a.bin"), b"RIFF1234WEBPdata").unwrap(),
            "image/webp"
        );
        assert_eq!(
            detect_mime_type(Path::new("photo.jpg"), b"fallback").unwrap(),
            "image/jpeg"
        );
        assert!(detect_mime_type(Path::new("empty.jpg"), &[]).is_err());
        assert!(detect_mime_type(Path::new("unknown.xyz"), b"hello").is_err());
    }

    #[test]
    fn builds_multimodal_payload_with_and_without_schema() {
        let req = VisionRequest {
            base_url: "http://127.0.0.1:8123/v1".into(),
            api_key: "secret".into(),
            model: "Qwen3.5-9B".into(),
            system_prompt: Some("Be concise.".into()),
            user_prompt: "Describe.".into(),
            image_data_url: "data:image/png;base64,AAAA".into(),
            max_tokens: 1024,
            json_schema: None,
        };
        let body = build_request_body(&req);
        assert_eq!(body["max_tokens"], 1024);
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(body["messages"][1]["content"][0]["type"], "image_url");
        assert!(body.get("response_format").is_none());

        let with_schema = VisionRequest {
            json_schema: Some(json!({"type": "object"})),
            ..req
        };
        let body2 = build_request_body(&with_schema);
        assert_eq!(body2["response_format"]["type"], "json_schema");
        assert_eq!(body2["response_format"]["json_schema"]["strict"], true);
    }

    #[test]
    fn strips_markdown_json_fence() {
        assert_eq!(strip_json_fence("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_json_fence("  {\"a\":1}  "), "{\"a\":1}");
    }

    #[test]
    fn parse_chat_response_rejects_empty_and_truncated() {
        assert!(parse_chat_response(r#"{"choices":[]}"#, None).is_err());
        assert!(
            parse_chat_response(r#"{"choices":[{"message":{"content":""}}]}"#, None).is_err()
        );
        assert!(
            parse_chat_response(
                r#"{"choices":[{"message":{"content":"partial"},"finish_reason":"length"}]}"#,
                None
            )
            .is_err()
        );
        let ok = parse_chat_response(
            r#"{"choices":[{"message":{"content":"A photo of a cat."},"finish_reason":"stop"}]}"#,
            None,
        )
        .unwrap();
        assert_eq!(ok.raw_text, "A photo of a cat.");
    }
}
