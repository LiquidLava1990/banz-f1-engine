//! DeepSeek V4.1 1214 image requests to the runner (flag `BANZ_DSV41_VISION=1`, off by default).
//!
//! The HTTP layer (`resin_http::media_passthrough`) hands over user `image_url` parts as `data:`
//! URLs. Here each placeholder id is expanded (`dsv41_vision::expand`), the runner hand-off file
//! (`dsv41_vision::stage_bytes`) is written beside the request, and the runner request gets
//! `vision_stage` (that file) and `token_types` (one type per prompt position). Every image
//! position carries the same token id, so all four prefix reuse tiers stop at the first image:
//! the radix checkpoint, `cached_prefix_tokens`, `prefix_block_hashes` and `sys_ckpt_ends`.

use std::path::{Path, PathBuf};

use resin_http::ConversationRequest;
use resin_recipe::Encoder;
use resin_recipe::media::{ImageSource, Source};
use serde_json::Value;

use crate::dsv41_vision::{self as vision, Dsv41VisionInput, IMAGE_TOKEN_ID, TEXT};
use crate::model_registry::ModelSpec;
use crate::runner_bridge::RunnerGenerateRequest;

/// Folder for the per request hand-off files (`BANZ_DSV41_VISION_STAGE_DIR`, else the temp dir).
pub fn stage_dir() -> PathBuf {
    std::env::var_os("BANZ_DSV41_VISION_STAGE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("banz_dsv41_vision"))
}

/// One request's hand-off file; removed when the request ends.
#[derive(Debug)]
pub struct VisionStage {
    pub path: PathBuf,
    pub token_types: Vec<i8>,
    pub first_image: usize,
}

impl Drop for VisionStage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The image marker is all the 1214 media recipe asks of the tokenizer.
struct ImageMarker;

impl Encoder for ImageMarker {
    fn encode_text(&self, _text: &str) -> Result<Vec<u32>, resin_recipe::Error> {
        Err(resin_recipe::Error::new("image preparation encodes no text"))
    }

    fn special_id(&self, spelling: &str) -> Result<u32, resin_recipe::Error> {
        if spelling == resin_recipe::deepseek::IMAGE {
            Ok(IMAGE_TOKEN_ID)
        } else {
            Err(resin_recipe::Error::new(format!("unexpected special token {spelling}")))
        }
    }
}

/// User `image_url` URLs in prompt order (the template places images in user turns only).
pub fn request_image_urls(req: &ConversationRequest) -> Vec<&str> {
    req.messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .filter_map(|m| m.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
        .filter_map(|p| p["image_url"]["url"].as_str())
        .collect()
}

/// Expanded ids and types for an image request; `None` without images.
pub fn expand_request(req: &ConversationRequest, prompt_ids: &[u32], vision_on: bool) -> Result<Option<Dsv41VisionInput>, String> {
    let urls = request_image_urls(req);
    if urls.is_empty() {
        return Ok(None);
    }
    if !vision_on {
        return Err(vision::off_error());
    }
    let sources = urls
        .iter()
        .map(|url| ImageSource::data_url(url).map(Source::Image).map_err(|e| format!("image could not be decoded: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let pixels = vision::prepare_pixels(sources, &ImageMarker)?;
    vision::expand(prompt_ids, &pixels).map(Some)
}

/// Writes the hand-off file for request `req_num` under `dir`.
pub fn write_stage(input: &Dsv41VisionInput, dir: &Path, req_num: u64) -> Result<VisionStage, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("vision stage folder {}: {e}", dir.display()))?;
    let path = dir.join(format!("req_{}_{req_num}.dsv41vl", std::process::id()));
    std::fs::write(&path, vision::stage_bytes(input)).map_err(|e| format!("vision stage file {}: {e}", path.display()))?;
    let first_image = input.token_types.iter().position(|&t| t != TEXT).unwrap_or(input.tokens.len());
    Ok(VisionStage { path, token_types: input.token_types.clone(), first_image })
}

/// Server hook after tokenizing: 1214 image requests get expanded ids and a stage file.
pub async fn attach(spec: &ModelSpec, req: &ConversationRequest, prompt_ids: Vec<u32>, req_num: u64) -> Result<(Vec<u32>, Option<VisionStage>), String> {
    if !crate::dsv41_serve::is_dsv41_spec(spec) || request_image_urls(req).is_empty() {
        return Ok((prompt_ids, None));
    }
    let req = req.clone();
    tokio::task::spawn_blocking(move || {
        let Some(input) = expand_request(&req, &prompt_ids, vision::enabled())? else {
            return Ok((prompt_ids, None));
        };
        let stage = write_stage(&input, &stage_dir(), req_num)?;
        Ok((input.tokens, Some(stage)))
    })
    .await
    .map_err(|e| format!("image preparation task failed: {e}"))?
}

/// Sets the hand-off fields and stops every prefix reuse tier at the first image position.
pub fn apply_to_runner_request(runner_req: &mut RunnerGenerateRequest, stage: Option<&VisionStage>) {
    let Some(stage) = stage else { return };
    let limit = stage.first_image;
    runner_req.vision_stage = Some(stage.path.display().to_string());
    runner_req.token_types = stage.token_types.clone();
    runner_req.cached_prefix_tokens = runner_req.cached_prefix_tokens.min(limit);
    if runner_req.checkpoint_tokens.is_some_and(|t| t > limit) {
        runner_req.checkpoint_id = None;
        runner_req.checkpoint_tokens = None;
        runner_req.slot_affinity = None;
    }
    runner_req.prefix_block_hashes.truncate(limit / crate::PREFIX_BLOCK_GRAIN_TOKENS);
    runner_req.sys_ckpt_ends.retain(|&end| end <= limit);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn png_data_url(width: u32, height: u32) -> String {
        use base64::Engine as _;
        let mut out = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(width, height, image::Rgb([30, 120, 200]))
            .write_to(&mut out, image::ImageFormat::Png)
            .unwrap();
        format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(out.into_inner()))
    }

    fn request(content: Value) -> ConversationRequest {
        serde_json::from_value(json!({
            "id": "t", "model": "m", "messages": [
                {"role": "system", "content": "s"}, {"role": "user", "content": content}
            ], "tools": [], "max_output_tokens": null, "temperature": 0.0, "top_p": 1.0, "top_k": null,
            "seed": null, "logprobs": false, "top_logprobs": 0, "prompt_logprobs": false,
            "routed_dp_rank": null, "stop": [], "reasoning_effort": null, "extra": {}
        }))
        .unwrap()
    }

    fn image_request() -> ConversationRequest {
        request(json!([
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": png_data_url(600, 600)}}
        ]))
    }

    #[test]
    fn text_only_requests_are_untouched_and_images_need_the_flag() {
        assert_eq!(expand_request(&request(json!("hi")), &[1, 2], false).unwrap(), None);
        let err = expand_request(&image_request(), &[1, IMAGE_TOKEN_ID, 2], false).unwrap_err();
        assert!(err.contains("BANZ_DSV41_VISION=1"), "{err}");
    }

    #[test]
    fn image_positions_and_types_reach_the_runner_request_json() {
        let input = expand_request(&image_request(), &[7, 8, IMAGE_TOKEN_ID, 9], true).unwrap().unwrap();
        assert_eq!(input.token_types[..3], [TEXT, TEXT, vision::IMAGE_START]);
        assert_eq!(*input.token_types.last().unwrap(), TEXT);
        assert_eq!(input.tokens.len(), input.token_types.len());
        let dir = std::env::temp_dir().join(format!("dsv41_media_test_{}", std::process::id()));
        let stage = write_stage(&input, &dir, 1).unwrap();
        assert_eq!(stage.first_image, 2);
        assert_eq!(&std::fs::read(&stage.path).unwrap()[..8], vision::STAGE_MAGIC);
        let mut req = RunnerGenerateRequest { prompt_ids: input.tokens.clone(), ..RunnerGenerateRequest::default() };
        apply_to_runner_request(&mut req, Some(&stage));
        let wire: Value = serde_json::to_value(&req).unwrap();
        assert_eq!(wire["vision_stage"], json!(stage.path.display().to_string()));
        let types: Vec<i8> = serde_json::from_value(wire["token_types"].clone()).unwrap();
        assert_eq!(types, input.token_types);
        let path = stage.path.clone();
        drop(stage);
        assert!(!path.exists(), "stage file is removed when the request ends");
        let _ = std::fs::remove_dir(&dir);
        let plain: Value = serde_json::to_value(RunnerGenerateRequest::default()).unwrap();
        assert!(plain.get("vision_stage").is_none() && plain.get("token_types").is_none());
    }

    #[test]
    fn every_prefix_tier_stops_at_the_first_image() {
        let grain = crate::PREFIX_BLOCK_GRAIN_TOKENS;
        let stage = VisionStage { path: PathBuf::from("/nonexistent/dsv41_stage"), token_types: vec![TEXT; 4], first_image: 2 * grain + 5 };
        let base = RunnerGenerateRequest {
            cached_prefix_tokens: 5 * grain,
            checkpoint_id: Some(9),
            checkpoint_tokens: Some(4 * grain),
            slot_affinity: Some(1),
            prefix_block_hashes: (0..5).map(|i| format!("h{i}")).collect(),
            sys_ckpt_ends: vec![grain, 3 * grain],
            ..RunnerGenerateRequest::default()
        };
        let mut req = base.clone();
        apply_to_runner_request(&mut req, Some(&stage));
        assert_eq!(req.cached_prefix_tokens, 2 * grain + 5);
        assert_eq!((req.checkpoint_id, req.checkpoint_tokens, req.slot_affinity), (None, None, None));
        assert_eq!(req.prefix_block_hashes, ["h0", "h1"]);
        assert_eq!(req.sys_ckpt_ends, [grain]);
        let mut early = RunnerGenerateRequest { checkpoint_tokens: Some(grain), ..base.clone() };
        apply_to_runner_request(&mut early, Some(&stage));
        assert_eq!((early.checkpoint_id, early.checkpoint_tokens), (Some(9), Some(grain)));
        let mut text_only = base.clone();
        apply_to_runner_request(&mut text_only, None);
        assert_eq!(text_only.cached_prefix_tokens, base.cached_prefix_tokens);
        assert_eq!(text_only.prefix_block_hashes, base.prefix_block_hashes);
    }
}
