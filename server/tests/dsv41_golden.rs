//! 1214 chat template golden test: 53 conversations rendered by the HF tokenizer and template
//! (`tests/fixtures/dsv41_1214_golden.jsonl`, made by the P3 lane's `golden/gen_golden.py`) must give
//! the same token ids when the OpenAI and Anthropic bodies go through the real HTTP parsers and
//! `dsv41_serve::render`. Needs the 1214 tokenizer (`DSV41_TOKENIZER`, default the checkpoint copy).

use std::sync::Arc;

use axum::{body::Body, http::Request};
use banz_f1_server::dsv41_serve;
use resin_http::{ConversationRequest, FinishReason, GenerationEvent, GenerationJob, RouteConfig, router};
use resin_recipe::{Tokenizer, TokenizerEncoder};
use serde_json::Value;
use tokio::sync::mpsc;
use tower::ServiceExt;

const MODEL: &str = "deepseek-v4.1-flash";
const DEFAULT_TOKENIZER: &str = "/mnt/data2/models/DeepSeek-V4.1-Flash-1214/tokenizer.json";

fn cases() -> Vec<Value> {
    include_str!("fixtures/dsv41_1214_golden.jsonl")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("golden line is JSON"))
        .collect()
}

fn encoder() -> Option<TokenizerEncoder> {
    let path = std::env::var("DSV41_TOKENIZER").unwrap_or_else(|_| DEFAULT_TOKENIZER.into());
    if !std::path::Path::new(&path).exists() {
        eprintln!("SKIP dsv41 golden: tokenizer {path} not found (set DSV41_TOKENIZER)");
        return None;
    }
    let tok = Tokenizer::from_file(&path).expect("1214 tokenizer loads");
    Some(TokenizerEncoder::new(Arc::new(tok)).expect("encoder"))
}

fn finished() -> GenerationEvent {
    GenerationEvent::Finished {
        reason: FinishReason::Stop,
        input_tokens: 1,
        cached_tokens: 0,
        output_tokens: 0,
        elapsed_ms: 1.0,
        generation_elapsed_ms: 1.0,
        time_to_first_token_ms: 1.0,
    }
}

/// Sends one body through the real router and returns the parsed request the engine would get.
async fn captured(path: &str, body: &Value) -> ConversationRequest {
    let (jobs, mut rx) = mpsc::channel::<GenerationJob>(4);
    let app = router(MODEL, jobs, None, RouteConfig::default(), None);
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let call = tokio::spawn(app.oneshot(request));
    let job = rx.recv().await.unwrap_or_else(|| panic!("no job for {path}: {body}"));
    let req = job.request.clone();
    let _ = job.events.send(finished()).await;
    drop(job);
    let _ = call.await;
    req
}

fn ids_of(req: &ConversationRequest, enc: &TokenizerEncoder) -> Vec<u32> {
    dsv41_serve::render(req)
        .expect("1214 render")
        .encode(enc)
        .expect("1214 encode")
}

fn expected(case: &Value, key: &str) -> Vec<u32> {
    case[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect()
}

fn literal_control_text(case: &Value) -> bool {
    case["openai"]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["role"] == "user" && m["content"].as_str().is_some_and(|t| t.contains("<think>")))
}

async fn mismatches(enc: &TokenizerEncoder) -> (usize, Vec<String>) {
    let mut checked = 0;
    let mut bad = Vec::new();
    for case in cases().iter().filter(|c| c["image"] != true) {
        let name = case["name"].as_str().unwrap();
        let shapes = [("/v1/chat/completions", "openai", "ids"), ("/v1/messages", "anthropic", "anthropic_ids")];
        for (path, shape, key) in shapes {
            if case[shape].is_null() {
                continue;
            }
            checked += 1;
            let req = captured(path, &case[shape]).await;
            if literal_control_text(case) {
                // HF turns a user-typed `<think>` into the control token; the server keeps user text
                // literal (no prompt injection), so only the rendered text must match here.
                let text_key = if shape == "openai" { "text" } else { "anthropic_text" };
                let got = dsv41_serve::render(&req).expect("1214 render").rendered_text();
                if got != case[text_key].as_str().unwrap() {
                    bad.push(format!("{name} {shape}: rendered text differs"));
                }
                continue;
            }
            let got = ids_of(&req, enc);
            if got != expected(case, key) {
                bad.push(format!("{name} {shape}: got {} ids, want {}", got.len(), expected(case, key).len()));
            }
        }
    }
    (checked, bad)
}

#[tokio::test]
async fn hf_golden_conversations_match_on_both_request_shapes() {
    let Some(enc) = encoder() else { return };
    let (checked, bad) = mismatches(&enc).await;
    assert!(checked >= 80, "only {checked} shape checks ran");
    assert!(bad.is_empty(), "{} of {checked} differ from HF:\n{}", bad.len(), bad.join("\n"));
}
