//! Image passthrough on both APIs: base64 and URL images, limits, the off switch and model aliases.

use std::io::Cursor;
use std::time::Duration;

use axum::{
    body::Body,
    http::{Request, StatusCode, header},
};
use base64::Engine as _;
use http_body_util::BodyExt;
use resin_http::{FinishReason, GenerationEvent, GenerationJob, ImageLimits, RouteConfig, router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;
use tower::ServiceExt;

fn png(width: u32, height: u32) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    image::RgbImage::from_pixel(width, height, image::Rgb([200, 10, 10]))
        .write_to(&mut out, image::ImageFormat::Png)
        .unwrap();
    out.into_inner()
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", b64(bytes))
}

/// Router whose engine reports each request's messages and model back to the test.
fn capture_router(routes: RouteConfig) -> (axum::Router, mpsc::UnboundedReceiver<(String, Vec<Value>)>) {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(8);
    let (seen_tx, seen_rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            let _ = seen_tx.send((job.request.model.clone(), job.request.messages.clone()));
            let _ = job.events.try_send(GenerationEvent::Started { input_tokens: 1, cached_tokens: 0 });
            let _ = job.events.try_send(GenerationEvent::Finished {
                reason: FinishReason::Stop,
                input_tokens: 1,
                cached_tokens: 0,
                output_tokens: 0,
                elapsed_ms: 1.0,
                generation_elapsed_ms: 1.0,
                time_to_first_token_ms: 1.0,
            });
        }
    });
    (router("deepseek_v4.1_flash_1214", jobs, None, routes, None), seen_rx)
}

fn vision_routes(limits: ImageLimits) -> RouteConfig {
    RouteConfig { image_passthrough: true, image_limits: limits, ..RouteConfig::default() }
}

async fn post(app: &axum::Router, path: &str, body: Value) -> (StatusCode, Value) {
    let request = Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn anthropic(model: &str, blocks: Value) -> Value {
    json!({"model": model, "max_tokens": 8, "messages": [{"role": "user", "content": blocks}]})
}

fn openai(model: &str, parts: Value) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": parts}]})
}

/// One-shot local HTTP server: `/img.png` serves `body`, anything else is 404.
async fn image_server(body: Vec<u8>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let mut head = vec![0u8; 4096];
            let n = sock.read(&mut head).await.unwrap_or(0);
            let found = String::from_utf8_lossy(&head[..n]).starts_with("GET /img.png ");
            let (status, payload) = if found { ("200 OK", body.as_slice()) } else { ("404 Not Found", &b"no"[..]) };
            let reply = format!("HTTP/1.1 {status}\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", payload.len());
            let _ = sock.write_all(reply.as_bytes()).await;
            let _ = sock.write_all(payload).await;
        }
    });
    format!("http://{addr}")
}

fn image_urls(messages: &[Value]) -> Vec<String> {
    messages
        .iter()
        .filter_map(|m| m["content"].as_array())
        .flatten()
        .filter(|p| p["type"] == "image_url")
        .map(|p| p["image_url"]["url"].as_str().unwrap().to_owned())
        .collect()
}

const MODEL: &str = "deepseek_v4.1_flash_1214";

#[tokio::test]
async fn anthropic_base64_and_url_images_reach_the_engine_in_order() {
    let (small, other) = (png(4, 4), png(6, 2));
    let base = image_server(other.clone()).await;
    let (app, mut seen) = capture_router(vision_routes(ImageLimits::default()));
    let blocks = json!([
        {"type": "text", "text": "compare"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(&small)}},
        {"type": "image", "source": {"type": "url", "url": format!("{base}/img.png")}},
        {"type": "text", "text": "done"}
    ]);
    let (status, reply) = post(&app, "/v1/messages", anthropic(MODEL, blocks)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let (_, messages) = seen.recv().await.unwrap();
    let parts = messages[0]["content"].as_array().unwrap();
    let kinds: Vec<_> = parts.iter().map(|p| p["type"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["text", "image_url", "image_url", "text"]);
    assert_eq!(image_urls(&messages), [data_url(&small), data_url(&other)]);
}

#[tokio::test]
async fn openai_data_and_url_images_reach_the_engine_in_order() {
    let (small, other) = (png(3, 3), png(5, 5));
    let base = image_server(other.clone()).await;
    let (app, mut seen) = capture_router(vision_routes(ImageLimits::default()));
    let parts = json!([
        {"type": "image_url", "image_url": {"url": data_url(&small)}},
        {"type": "text", "text": "and"},
        {"type": "image_url", "image_url": format!("{base}/img.png")}
    ]);
    let (status, reply) = post(&app, "/v1/chat/completions", openai(MODEL, parts)).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let (_, messages) = seen.recv().await.unwrap();
    assert_eq!(image_urls(&messages), [data_url(&small), data_url(&other)]);
}

#[tokio::test]
async fn count_byte_total_and_pixel_limits_refuse_with_400() {
    let img = png(10, 10);
    let limits = ImageLimits { max_images: 2, max_image_bytes: img.len() + 1, max_total_bytes: 2 * img.len() + 1, max_pixels: 100, ..ImageLimits::default() };
    let (app, _seen) = capture_router(vision_routes(limits));
    let part = |bytes: &[u8]| json!({"type": "image_url", "image_url": {"url": data_url(bytes)}});
    let cases = [
        (json!([part(&img), part(&img), part(&img)]), "at most 2 images"),
        (json!([part(&png(40, 40))]), "bytes"),
        (json!([part(&png(11, 10))]), "pixels"),
        (json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!"}}]), "base64"),
        (json!([{"type": "image_url", "image_url": {"url": "ftp://x/y.png"}}]), "data:, http:// or https://"),
    ];
    for (parts, needle) in cases {
        let (status, reply) = post(&app, "/v1/chat/completions", openai(MODEL, parts)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{needle}: {reply}");
        assert!(reply.to_string().contains(needle), "{needle}: {reply}");
    }
    let total = ImageLimits { max_total_bytes: img.len() + 1, ..limits };
    let (app, _seen) = capture_router(vision_routes(total));
    let blocks = json!([
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(&img)}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(&img)}}
    ]);
    let (status, reply) = post(&app, "/v1/messages", anthropic(MODEL, blocks)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{reply}");
    assert!(reply.to_string().contains("together"), "{reply}");
}

#[tokio::test]
async fn url_fetch_refuses_missing_and_oversized_images() {
    let big = png(60, 60);
    let base = image_server(big.clone()).await;
    let limits = ImageLimits { max_image_bytes: big.len() - 1, fetch_timeout: Duration::from_secs(10), ..ImageLimits::default() };
    let (app, _seen) = capture_router(vision_routes(limits));
    for (path, needle) in [("/missing.png", "could not fetch"), ("/img.png", "bytes")] {
        let blocks = json!([{"type": "image", "source": {"type": "url", "url": format!("{base}{path}")}}]);
        let (status, reply) = post(&app, "/v1/messages", anthropic(MODEL, blocks)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {reply}");
        assert!(reply.to_string().contains(needle), "{path}: {reply}");
    }
}

#[tokio::test]
async fn passthrough_off_keeps_text_notes_on_both_apis() {
    let (app, mut seen) = capture_router(RouteConfig::default());
    let img = png(2, 2);
    let blocks = json!([{"type": "text", "text": "look"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(&img)}}]);
    assert_eq!(post(&app, "/v1/messages", anthropic(MODEL, blocks)).await.0, StatusCode::OK);
    let (_, messages) = seen.recv().await.unwrap();
    assert_eq!(messages[0]["content"], "look\n[image (image/png) omitted: active backend is text-only]");
    let parts = json!([{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": data_url(&img)}}]);
    assert_eq!(post(&app, "/v1/chat/completions", openai(MODEL, parts)).await.0, StatusCode::OK);
    let (_, messages) = seen.recv().await.unwrap();
    assert!(image_urls(&messages).is_empty());
    assert_eq!(messages[0]["content"][1], json!({"type": "text", "text": "[image omitted: active backend is text-only]"}));
}

#[tokio::test]
async fn model_aliases_are_served_under_the_name_the_client_sent() {
    let routes = RouteConfig { model_aliases: vec!["glm53_flash".into()], ..RouteConfig::default() };
    let (app, mut seen) = capture_router(routes);
    let (status, reply) = post(&app, "/v1/messages", anthropic("glm53_flash", json!("hi"))).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["model"], "glm53_flash");
    assert_eq!(seen.recv().await.unwrap().0, "glm53_flash");
    let (status, _) = post(&app, "/v1/chat/completions", openai("glm53_flash", json!("hi"))).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = post(&app, "/v1/chat/completions", openai("other", json!("hi"))).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[test]
fn default_limits_match_the_plan() {
    let d = ImageLimits::default();
    assert_eq!((d.max_images, d.max_image_bytes, d.max_total_bytes, d.max_pixels), (16, 20 << 20, 64 << 20, 50_000_000));
}
