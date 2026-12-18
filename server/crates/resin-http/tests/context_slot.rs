//! Context limit with one long-context slot: 400 past the hard limit, 429 while the slot is busy,
//! the slot freed when its chat finishes, errors or is cancelled, and `/v1/models` reporting both.

use std::sync::Arc;
use std::time::Duration;

use axum::{
    body::Body,
    http::{Request, StatusCode, header},
};
use http_body_util::BodyExt;
use resin_http::{ContextLimit, FinishReason, GenerationEvent, GenerationJob, RouteConfig, TokenCounter, router};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

const LIMITS: ContextLimit = ContextLimit { max_tokens: 1_000, long_slot_max: Some(2_000) };

/// The engine reads a mode from the prompt: "finish", "error", or "hold" (runs until the client goes).
fn engine(job: GenerationJob) {
    tokio::spawn(async move {
        // Move the whole job in (a real engine owns it to the end), not only the fields used.
        let job = job;
        let text = job.request.messages[0]["content"].as_str().unwrap_or("").to_owned();
        let _ = job.events.send(GenerationEvent::Started { input_tokens: 1, cached_tokens: 0 }).await;
        if text.starts_with("hold") {
            job.events.closed().await;
        } else if text.starts_with("error") {
            let _ = job.events.send(GenerationEvent::Error { message: "boom".into() }).await;
        } else {
            let _ = job.events.send(GenerationEvent::Finished {
                reason: FinishReason::Stop,
                input_tokens: 1,
                cached_tokens: 0,
                output_tokens: 0,
                elapsed_ms: 1.0,
                generation_elapsed_ms: 1.0,
                time_to_first_token_ms: 1.0,
            }).await;
        }
    });
}

/// Prompt tokens are the first message's length, so a test picks its size by padding.
fn app(limit: Option<ContextLimit>) -> axum::Router {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(8);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            engine(job);
        }
    });
    let counter: TokenCounter = Arc::new(|request, reply| {
        let _ = reply.send(Ok(request.messages[0]["content"].as_str().map_or(0, str::len)));
    });
    let routes = RouteConfig { context_length: 1_000, context_limit: limit, ..RouteConfig::default() };
    router("m", jobs, Some(counter), routes, None)
}

fn prompt(mode: &str, tokens: usize) -> String {
    format!("{mode}{}", "x".repeat(tokens - mode.len()))
}

async fn send(app: &axum::Router, openai: bool, content: String) -> (StatusCode, Option<String>, Value) {
    let (path, body) = if openai {
        ("/v1/chat/completions", json!({"model": "m", "messages": [{"role": "user", "content": content}]}))
    } else {
        ("/v1/messages", json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": content}]}))
    };
    let request = Request::post(path).header(header::CONTENT_TYPE, "application/json").body(Body::from(body.to_string())).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let retry = response.headers().get(header::RETRY_AFTER).map(|v| v.to_str().unwrap().to_owned());
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, retry, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

/// Holds a long chat open on the slot until the returned task is aborted (client cancel).
async fn hold_slot(app: &axum::Router) -> tokio::task::JoinHandle<()> {
    let held = app.clone();
    let task = tokio::spawn(async move {
        let _ = send(&held, false, prompt("hold", 1_500)).await;
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    task
}

async fn eventually_ok(app: &axum::Router, content: String) {
    for _ in 0..50 {
        if send(app, true, content.clone()).await.0 == StatusCode::OK {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the long slot was never released");
}

#[tokio::test]
async fn over_the_hard_limit_is_400_on_both_apis() {
    let app = app(Some(LIMITS));
    for openai in [true, false] {
        let (status, _, reply) = send(&app, openai, prompt("finish", 2_001)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
        assert!(reply.to_string().contains("2001 tokens") && reply.to_string().contains("2000"), "{reply}");
    }
    let no_slot = app_without_slot();
    let (status, _, reply) = send(&no_slot, true, prompt("finish", 1_001)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert!(reply.to_string().contains("1000"), "{reply}");
}

fn app_without_slot() -> axum::Router {
    app(Some(ContextLimit { long_slot_max: None, ..LIMITS }))
}

#[tokio::test]
async fn second_long_chat_gets_429_while_short_chats_run_alongside() {
    let app = app(Some(LIMITS));
    let held = hold_slot(&app).await;
    let (status, retry, reply) = send(&app, true, prompt("finish", 1_500)).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{reply}");
    assert!(retry.is_some_and(|s| s.parse::<u32>().is_ok()));
    assert!(reply.to_string().contains("long-context slot"), "{reply}");
    let (status, _, reply) = send(&app, false, prompt("finish", 1_500)).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{reply}");
    assert_eq!(send(&app, true, prompt("finish", 1_000)).await.0, StatusCode::OK);
    held.abort();
    eventually_ok(&app, prompt("finish", 1_500)).await;
}

#[tokio::test]
async fn slot_is_released_on_finish_error_and_cancel() {
    let app = app(Some(LIMITS));
    assert_eq!(send(&app, true, prompt("finish", 1_500)).await.0, StatusCode::OK);
    eventually_ok(&app, prompt("finish", 1_500)).await;
    let _ = send(&app, true, prompt("error", 1_500)).await;
    eventually_ok(&app, prompt("finish", 1_500)).await;
    hold_slot(&app).await.abort();
    eventually_ok(&app, prompt("finish", 1_500)).await;
}

#[tokio::test]
async fn models_report_the_normal_limit_and_the_long_slot() {
    for (limit, want) in [(Some(LIMITS), json!(2_000)), (None, Value::Null)] {
        let request = Request::get("/v1/models").body(Body::empty()).unwrap();
        let response = app(limit).oneshot(request).await.unwrap();
        let body: Value = serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["data"][0]["context_length"], 1_000);
        assert_eq!(body["data"][0]["long_slot_max"], want);
    }
}
