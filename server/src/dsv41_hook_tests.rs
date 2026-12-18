//! Hook-point tests for the DeepSeek V4.1 1214 serve path: the chat render branch, the DSML stream
//! hook in `StreamingTagParser`, and the image input against the checkpoint's image_processor.py
//! (reference made by the P3 lane's `golden/vision_ref.py`; `DSV41_VISION_REF` names its folder).

use std::sync::Arc;

use resin_http::ConversationRequest;
use resin_recipe::media::{ImageSource, Source};
use resin_recipe::{Tokenizer, TokenizerEncoder};
use serde_json::{Value, json};

use crate::dsv41_vision as vision;
use crate::http_server::render_chat_prompt;
use crate::model_registry::ModelSpec;
use crate::runner_bridge::{ParsedStreamDelta, StreamingTagParser, ToolCallFormat};

const MODEL_DIR: &str = "/mnt/data2/models/DeepSeek-V4.1-Flash-1214";

fn spec() -> ModelSpec {
    ModelSpec::from_json_str(include_str!("../../models/deepseek_v4_1_flash_1214.json")).expect("1214 spec parses")
}

fn request(messages: Value, tools: Value) -> ConversationRequest {
    serde_json::from_value(json!({
        "id": "t", "model": "deepseek-v4.1-flash", "messages": messages, "tools": tools,
        "max_output_tokens": null, "temperature": 0.0, "top_p": 1.0, "top_k": null, "seed": null,
        "logprobs": false, "top_logprobs": 0, "prompt_logprobs": false, "routed_dp_rank": null,
        "stop": [], "reasoning_effort": null, "extra": {}
    }))
    .expect("conversation request")
}

#[test]
fn render_branch_uses_the_1214_template_with_thinking_and_dsml_tools() {
    assert!(crate::dsv41_serve::is_dsv41_spec(&spec()));
    let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    let text = render_chat_prompt(&spec(), &request(json!([{"role": "user", "content": "hi"}]), tools))
        .expect("render")
        .rendered_text();
    assert!(text.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75"));
    assert!(text.contains("<｜DSML｜ calls>"));
    assert!(text.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
}

#[test]
fn stream_hook_turns_dsml_into_tool_call_events() {
    let mut parser = StreamingTagParser::with_tools(Vec::new(), ToolCallFormat::Json);
    parser.enable_dsml();
    let text = "Sure.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let mut events = Vec::new();
    for ch in text.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    let name = events.iter().find_map(|e| match e {
        ParsedStreamDelta::ToolCallStart { name, .. } | ParsedStreamDelta::ToolCall { name, .. } => Some(name.clone()),
        _ => None,
    });
    assert_eq!(name.as_deref(), Some("get_weather"), "events: {events:?}");
    let visible: String = events.iter().filter_map(|e| match e {
        ParsedStreamDelta::Text(t) => Some(t.as_str()),
        _ => None,
    }).collect();
    assert!(!visible.contains("DSML"), "raw DSML leaked: {visible:?}");
}

#[test]
fn vision_types_and_expansion_follow_the_1214_layout() {
    assert_eq!(vision::image_token_types(1, 2), vec![0, 1, 1, 2, 3]);
    let pixels = resin_recipe::media::Tensor::new(vec![28, 42, 3], vec![0.0; 28 * 42 * 3]).unwrap();
    let input = vision::expand(&[7, vision::IMAGE_TOKEN_ID, 8], &[pixels]).unwrap();
    assert_eq!(input.token_types, vec![-1, 0, 1, 2, 3, -1]);
    assert_eq!((input.images[0].start, input.images[0].n_vit_h, input.images[0].n_vit_w), (1, 2, 3));
    assert_eq!(input.images[0].patches.len(), 2 * 3 * 3 * 14 * 14);
    assert!(vision::expand(&[vision::IMAGE_TOKEN_ID], &[]).is_err());
    assert_eq!(&vision::stage_bytes(&input)[..8], vision::STAGE_MAGIC);
}

fn ref_dir() -> Option<std::path::PathBuf> {
    let dir = std::path::PathBuf::from(std::env::var("DSV41_VISION_REF").ok()?);
    dir.join("vision_ref.json").exists().then_some(dir)
}

fn bf16_bits(path: &std::path::Path) -> Vec<u16> {
    std::fs::read(path).unwrap().chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

fn bf16_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[test]
fn example_images_match_the_checkpoint_image_processor() {
    let Some(dir) = ref_dir() else { return eprintln!("SKIP: DSV41_VISION_REF not set") };
    let tok = Tokenizer::from_file(format!("{MODEL_DIR}/tokenizer.json")).unwrap();
    let enc = TokenizerEncoder::new(Arc::new(tok)).unwrap();
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("vision_ref.json")).unwrap()).unwrap();
    for image in reference["images"].as_array().unwrap() {
        let file = image["file"].as_str().unwrap();
        let source = ImageSource::decode(&std::fs::read(file).unwrap(), "image/jpeg").unwrap();
        let pixels = vision::prepare_pixels(vec![Source::Image(source)], &enc).unwrap();
        let input = vision::expand(&[vision::IMAGE_TOKEN_ID], &pixels).unwrap();
        let got = &input.images[0];
        assert_eq!((got.n_vit_h as u64, got.n_vit_w as u64), (image["n_vit_h"].as_u64().unwrap(), image["n_vit_w"].as_u64().unwrap()), "{file}");
        assert_eq!(input.tokens.len() as u64, image["tokens"].as_u64().unwrap(), "{file}");
        let name = std::path::Path::new(file).file_name().unwrap().to_string_lossy().to_string();
        let want = bf16_bits(&dir.join(format!("{name}.patches.bf16")));
        let diffs: Vec<f32> = got.patches.iter().zip(&want).map(|(a, b)| (bf16_f32(*a) - bf16_f32(*b)).abs()).collect();
        let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
        let max = diffs.iter().cloned().fold(0.0, f32::max);
        eprintln!("{name}: {} values, mean abs diff {mean:.5}, max {max:.4}", diffs.len());
        assert_eq!(got.patches.len(), want.len());
        assert!(mean < 0.02, "{name} pixels drift from image_processor.py: mean {mean}");
    }
}
