//! Shared HTTP image passthrough for vision models (DeepSeek V4.1 1214 first, Qwen can reuse it).
//!
//! With `RouteConfig::image_passthrough` on, Anthropic `image` blocks (base64 or URL source) and
//! OpenAI `image_url` parts (data URL or http(s) URL) become ordered `image_url` parts whose URL is
//! always a `data:` URL by the time the engine sees them: URL images are fetched here with a timeout,
//! and every image is checked against [`ImageLimits`] (count, decoded bytes, total bytes, pixels).
//! Off, images stay text notes, as before.

use std::io::Cursor;
use std::time::Duration;

use base64::Engine as _;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;

pub const MAX_IMAGES_PER_REQUEST: usize = 16;
pub const MAX_IMAGE_BYTES: usize = 20 << 20;
pub const MAX_TOTAL_IMAGE_BYTES: usize = 64 << 20;
pub const MAX_IMAGE_PIXELS: u64 = 50_000_000;
pub const IMAGE_FETCH_TIMEOUT: Duration = Duration::from_secs(20);

/// Per request image limits; a request past any of them is refused with 400.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLimits {
    pub max_images: usize,
    pub max_image_bytes: usize,
    pub max_total_bytes: usize,
    pub max_pixels: u64,
    pub fetch_timeout: Duration,
}

impl Default for ImageLimits {
    fn default() -> Self {
        Self {
            max_images: MAX_IMAGES_PER_REQUEST,
            max_image_bytes: MAX_IMAGE_BYTES,
            max_total_bytes: MAX_TOTAL_IMAGE_BYTES,
            max_pixels: MAX_IMAGE_PIXELS,
            fetch_timeout: IMAGE_FETCH_TIMEOUT,
        }
    }
}

fn url_part(url: &str) -> Result<Value, String> {
    let ok = url.starts_with("data:") || url.starts_with("http://") || url.starts_with("https://");
    if !ok {
        return Err(format!("image URL must start with data:, http:// or https://, got {:.40}", url));
    }
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// Anthropic `image` block or OpenAI `image_url` part to one `image_url` part.
pub fn image_part(block: &Value) -> Result<Value, String> {
    if block.get("type").and_then(Value::as_str) == Some("image_url") {
        let url = block["image_url"].get("url").unwrap_or(&block["image_url"]);
        return url.as_str().ok_or("image_url part needs a url".to_owned()).and_then(url_part);
    }
    let source = &block["source"];
    match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let media = source["media_type"].as_str().filter(|m| m.starts_with("image/"));
            let media = media.ok_or("image source needs an image/* media_type")?;
            let data = source["data"].as_str().ok_or("base64 image source needs data")?;
            url_part(&format!("data:{media};base64,{data}"))
        }
        Some("url") => source["url"].as_str().ok_or("url image source needs a url".to_owned()).and_then(url_part),
        _ => Err("image source type must be base64 or url".into()),
    }
}

/// Text note for an image while passthrough is off (same wording as the Anthropic path).
pub fn off_note(block: &Value) -> String {
    let media = block["source"]["media_type"].as_str().filter(|m| !m.is_empty());
    match media {
        Some(mt) => format!("[image ({mt}) omitted: active backend is text-only]"),
        None => "[image omitted: active backend is text-only]".to_owned(),
    }
}

fn image_parts_mut(messages: &mut [Value]) -> impl Iterator<Item = &mut Value> {
    messages
        .iter_mut()
        .filter_map(|m| m.get_mut("content").and_then(Value::as_array_mut))
        .flatten()
        .filter(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
}

/// Passthrough off: OpenAI `image_url` parts become text notes.
pub fn images_to_notes(messages: &mut [Value]) {
    for part in image_parts_mut(messages) {
        *part = json!({"type": "text", "text": off_note(part)});
    }
}

fn decode_data_url(url: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let (head, payload) = url.split_once(',').ok_or("data URL has no comma")?;
    if !head.ends_with(";base64") {
        return Err("data URL must be base64 encoded".into());
    }
    if payload.len() / 4 * 3 > max_bytes + 2 {
        return Err(format!("image is larger than {max_bytes} bytes"));
    }
    base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| format!("image data is not valid base64: {e}"))
}

async fn read_capped(child: &mut tokio::process::Child, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = child.stdout.take().ok_or("image fetch has no output pipe")?;
    let mut buf = Vec::new();
    (&mut out).take(max_bytes as u64 + 1).read_to_end(&mut buf).await.map_err(|e| e.to_string())?;
    Ok(buf)
}

/// GET `url` through `curl` (http and https, 3 redirects) within the timeout and byte limit.
pub async fn fetch_url(url: &str, max_bytes: usize, timeout: Duration) -> Result<Vec<u8>, String> {
    let mut child = tokio::process::Command::new("curl")
        .args(["-sS", "-f", "-L", "--max-redirs", "3", "--proto", "=http,https", "--max-time"])
        .arg(timeout.as_secs().max(1).to_string())
        .args(["--max-filesize", &max_bytes.to_string(), "--", url])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("could not fetch {url:.80}: curl is missing ({e}); send the image as base64"))?;
    let body = tokio::time::timeout(timeout, read_capped(&mut child, max_bytes))
        .await
        .map_err(|_| format!("could not fetch {url:.80}: timed out after {}s", timeout.as_secs()))??;
    if body.len() > max_bytes {
        return Err(format!("image at {url:.80} is larger than {max_bytes} bytes"));
    }
    let done = tokio::time::timeout(Duration::from_secs(2), child.wait_with_output()).await;
    match done {
        Ok(Ok(out)) if out.status.success() => Ok(body),
        Ok(Ok(out)) if out.status.code() == Some(63) => Err(format!("image at {url:.80} is larger than {max_bytes} bytes")),
        Ok(Ok(out)) => Err(format!("could not fetch {url:.80}: {}", String::from_utf8_lossy(&out.stderr).trim())),
        _ => Err(format!("could not fetch {url:.80}: curl did not finish")),
    }
}

fn check_pixels(bytes: &[u8], max_pixels: u64) -> Result<&'static str, String> {
    let reader = image::ImageReader::new(Cursor::new(bytes)).with_guessed_format().map_err(|e| e.to_string())?;
    let format = reader.format().ok_or("image format is not recognized")?;
    let (w, h) = reader.into_dimensions().map_err(|e| format!("image header is unreadable: {e}"))?;
    if u64::from(w) * u64::from(h) > max_pixels {
        return Err(format!("image is {w}x{h}, more than {max_pixels} pixels"));
    }
    Ok(format.to_mime_type())
}

async fn image_bytes(url: &str, limits: &ImageLimits) -> Result<Vec<u8>, String> {
    let bytes = if url.starts_with("data:") {
        decode_data_url(url, limits.max_image_bytes)?
    } else {
        fetch_url(url, limits.max_image_bytes, limits.fetch_timeout).await?
    };
    if bytes.len() > limits.max_image_bytes {
        return Err(format!("image is {} bytes, more than {} bytes", bytes.len(), limits.max_image_bytes));
    }
    Ok(bytes)
}

/// Passthrough on: checks every `image_url` part and rewrites it to a `data:` URL of its bytes.
pub async fn resolve_images(messages: &mut [Value], limits: &ImageLimits) -> Result<(), String> {
    let count = image_parts_mut(messages).count();
    if count > limits.max_images {
        return Err(format!("{count} images in one request; at most {} images are allowed", limits.max_images));
    }
    let mut total = 0usize;
    for (index, part) in image_parts_mut(messages).enumerate() {
        let tag = |e: String| format!("image {} of {count}: {e}", index + 1);
        let url = image_part(part).map_err(tag)?["image_url"]["url"].as_str().unwrap_or_default().to_owned();
        let bytes = image_bytes(&url, limits).await.map_err(tag)?;
        total += bytes.len();
        if total > limits.max_total_bytes {
            return Err(tag(format!("images together pass {} bytes", limits.max_total_bytes)));
        }
        let mime = check_pixels(&bytes, limits.max_pixels).map_err(tag)?;
        let data = base64::engine::general_purpose::STANDARD.encode(&bytes);
        *part = json!({"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{data}")}});
    }
    Ok(())
}
