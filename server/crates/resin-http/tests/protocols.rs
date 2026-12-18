use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode, header},
};
use http_body_util::BodyExt;
use resin_http::{
    FinishReason, GeneratedTokenLogprob, GenerationEvent, GenerationJob, RouteConfig, TokenCounter,
    TokenLogprob, router,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

fn test_router() -> axum::Router {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(32);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            let _ = job
                .events
                .try_send(GenerationEvent::Started {
                    input_tokens: 3,
                    cached_tokens: 0,
                });
            let _ = job.events.try_send(GenerationEvent::FirstToken);
            let _ = job
                .events
                .try_send(GenerationEvent::ReasoningDelta("brief thought".to_owned()));
            let _ = job.events.try_send(GenerationEvent::TextDelta {
                delta: "hello".to_owned(),
                logprobs: vec![],
            });
            let _ = job.events.try_send(GenerationEvent::Finished {
                reason: FinishReason::Stop,
                input_tokens: 3,
                cached_tokens: 2,
                output_tokens: 2,
                elapsed_ms: 20.0,
                generation_elapsed_ms: 10.0,
                time_to_first_token_ms: 10.0,
            });
        }
    });
    router("test-model", jobs, None, RouteConfig::default(), None)
}

/// A chat can outlive a server restart, or move to another card's server. Clients merge two replies
/// that share an id, which rewrites the old message, loses the tool result and rereads the whole chat.
#[tokio::test]
async fn reply_ids_do_not_repeat_across_servers_or_restarts() {
    let body = json!({"model": "test-model", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]});
    let mut seen = std::collections::HashSet::new();
    for _server in 0..3 {
        let app = test_router();
        for _reply in 0..4 {
            let request = Request::post("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let (status, reply) = json_response(app.clone(), request).await;
            assert_eq!(status, StatusCode::OK);
            let id = reply["id"].as_str().unwrap().to_owned();
            assert_eq!(id.len(), "msg_".len() + 16, "id shape changed: {id}");
            assert!(seen.insert(id.clone()), "{id} was already used by another server");
        }
    }
}

#[tokio::test]
async fn token_count_routes_normalize_prompts_without_generation_limits() {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(2);
    let counter: TokenCounter = Arc::new(|request, result| {
        assert_eq!(request.messages[0]["content"], "Be concise");
        assert_eq!(request.messages[1]["content"], "hi");
        assert_eq!(request.tools[0]["name"], "weather");
        let _ = result.send(Ok(17));
    });
    let app = router(
        "test-model",
        jobs,
        Some(counter),
        RouteConfig::default(),
        None,
    );
    for (path, body, expected) in [
        (
            "/v1/responses/input_tokens",
            json!({"model": "test-model", "input": "hi", "instructions": "Be concise", "tools": [{"type": "function", "name": "weather", "parameters": {"type": "object"}}]}),
            json!({"object": "response.input_tokens", "input_tokens": 17}),
        ),
        (
            "/v1/messages/count_tokens",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "system": "Be concise", "tools": [{"name": "weather", "input_schema": {"type": "object"}}]}),
            json!({"input_tokens": 17}),
        ),
    ] {
        let request = Request::post(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let (status, value) = json_response(app.clone(), request).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value, expected);
    }
    assert!(receiver.try_recv().is_err());
}

#[tokio::test]
async fn token_count_routes_follow_protocol_flags_and_bypass_generation_queue() {
    for (path, body) in [
        (
            "/v1/responses/input_tokens",
            json!({"model": "test-model", "input": "hi"}),
        ),
        (
            "/v1/messages/count_tokens",
            json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}),
        ),
    ] {
        let request = || {
            Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        let (jobs, _receiver) = mpsc::channel::<GenerationJob>(1);
        let permit = jobs.reserve().await.unwrap();
        let counter: TokenCounter = Arc::new(|_, result| {
            let _ = result.send(Ok(17));
        });
        let app = router(
            "test-model",
            jobs.clone(),
            Some(counter),
            RouteConfig::default(),
            None,
        );
        let (status, body) = json_response(app, request()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["input_tokens"], 17);
        drop(permit);
        let app = router(
            "test-model",
            jobs.clone(),
            None,
            RouteConfig::default(),
            None,
        );
        let (status, _) = json_response(app, request()).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let app = router(
            "test-model",
            jobs,
            None,
            RouteConfig {
                enable_openai: false,
                enable_anthropic: false,
                enable_demo: false,
                ..RouteConfig::default()
            },
            None,
        );
        assert_eq!(
            app.oneshot(request()).await.unwrap().status(),
            StatusCode::NOT_FOUND
        );
    }
}

fn tool_router() -> axum::Router {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(32);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            let _ = job
                .events
                .try_send(GenerationEvent::Started {
                    input_tokens: 7,
                    cached_tokens: 0,
                });
            let _ = job.events.try_send(GenerationEvent::FirstToken);
            let _ = job
                .events
                .try_send(GenerationEvent::ReasoningDelta("check weather".to_owned()));
            let _ = job.events.try_send(GenerationEvent::ToolCallStart {
                index: 0,
                id: "call_weather".to_owned(),
                name: "weather".to_owned(),
            });
            let _ = job
                .events
                .try_send(GenerationEvent::ToolCallArgumentsDelta {
                    index: 0,
                    delta: r#"{"city":"Paris"}"#.to_owned(),
                });
            let _ = job.events.try_send(GenerationEvent::Finished {
                reason: FinishReason::Stop,
                input_tokens: 7,
                cached_tokens: 4,
                output_tokens: 4,
                elapsed_ms: 30.0,
                generation_elapsed_ms: 20.0,
                time_to_first_token_ms: 10.0,
            });
        }
    });
    router("test-model", jobs, None, RouteConfig::default(), None)
}

async fn json_response(app: axum::Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

fn scored_token(index: usize, text: &str, channel: Option<&str>) -> GeneratedTokenLogprob {
    GeneratedTokenLogprob {
        token: TokenLogprob {
            token_id: index as u32,
            token: text.to_owned(),
            bytes: Some(text.as_bytes().to_owned()),
            logprob: -0.25,
        },
        token_index: index,
        channel: channel.map(str::to_owned),
        top_logprobs: vec![],
    }
}

fn scored_router() -> axum::Router {
    // Raw events can precede/follow visible text; only the text event identifies
    // which scores belong to that delta. Raw channel hints are not sufficient.
    let first = scored_token(1, "α", None);
    let last = scored_token(3, "β", Some("content"));
    let events = vec![
        GenerationEvent::Started {
            input_tokens: 3,
            cached_tokens: 0,
        },
        GenerationEvent::Logprobs(vec![scored_token(0, "hidden", Some("content"))]),
        GenerationEvent::TextDelta {
            delta: "α".to_owned(),
            logprobs: vec![first.clone()],
        },
        GenerationEvent::Logprobs(vec![first, scored_token(2, "!", None)]),
        GenerationEvent::TextDelta {
            delta: "!".to_owned(),
            logprobs: vec![],
        },
        GenerationEvent::TextDelta {
            delta: "β".to_owned(),
            logprobs: vec![last.clone()],
        },
        GenerationEvent::Logprobs(vec![last]),
        GenerationEvent::Finished {
            reason: FinishReason::Stop,
            input_tokens: 3,
            cached_tokens: 0,
            output_tokens: 4,
            elapsed_ms: 20.0,
            generation_elapsed_ms: 10.0,
            time_to_first_token_ms: 10.0,
        },
    ];
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(32);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            for event in &events {
                if job.events.send(event.clone()).await.is_err() {
                    break;
                }
            }
        }
    });
    router("test-model", jobs, None, RouteConfig::default(), None)
}

#[tokio::test]
async fn cache_salts_are_typed_and_forwarded_by_every_protocol() {
    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        let request = |salt| {
            let body = json!({
                "model": "test-model", "input": "hi", "max_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}],
                "cache_salt": salt, "stream": true,
            });
            Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        for salt in [Value::Null, json!(""), json!("alice"), json!("λ")] {
            let (jobs, mut receiver) = mpsc::channel(1);
            let app = router("test-model", jobs, None, RouteConfig::default(), None);
            let response = app.oneshot(request(salt.clone())).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let job = receiver.try_recv().unwrap();
            assert_eq!(job.request.cache_salt.as_deref(), salt.as_str());
            assert!(!job.request.extra.contains_key("cache_salt"));
            // The distributed ingress serializes this same request type.
            let encoded = serde_json::to_vec(&job.request).unwrap();
            let restored: resin_http::ConversationRequest =
                serde_json::from_slice(&encoded).unwrap();
            assert_eq!(restored.cache_salt, job.request.cache_salt);
        }
        for salt in [json!(1), json!(true), json!([]), json!({})] {
            let response = test_router().oneshot(request(salt)).await.unwrap();
            assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        }
    }
}

fn scored_request(path: &str, stream: bool) -> Request<Body> {
    let mut body = json!({"model": "test-model", "stream": stream, "logprobs": true});
    if path == "/v1/responses" {
        body["input"] = json!("hi");
    } else {
        body["messages"] = json!([{"role": "user", "content": "hi"}]);
        body["max_tokens"] = json!(16);
    }
    Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn stream_events(app: axum::Router, request: Request<Body>) -> Vec<Value> {
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    std::str::from_utf8(&body)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

#[test]
fn text_score_transport_defaults_empty_and_preserves_attached_scores() {
    let value = json!({"type": "text_delta", "data": {"delta": "plain"}});
    let event: GenerationEvent = serde_json::from_value(value.clone()).unwrap();
    assert!(matches!(&event, GenerationEvent::TextDelta { logprobs, .. } if logprobs.is_empty()));
    assert_eq!(serde_json::to_value(event).unwrap(), value);

    let mut token = scored_token(1, "α", None);
    token.token.logprob = f32::NEG_INFINITY;
    let event = GenerationEvent::TextDelta {
        delta: "α".to_owned(),
        logprobs: vec![token],
    };
    let restored: GenerationEvent =
        serde_json::from_str(&serde_json::to_string(&event).unwrap()).unwrap();
    let GenerationEvent::TextDelta { delta, logprobs } = restored else {
        panic!("wrong event")
    };
    assert_eq!(delta, "α");
    assert_eq!(logprobs[0].token.logprob, f32::NEG_INFINITY);
    assert_eq!(logprobs[0].token.bytes, Some("α".as_bytes().to_vec()));
}

#[tokio::test]
async fn chat_stream_attaches_canonical_scores_to_the_matching_text_chunk() {
    let events = stream_events(
        scored_router(),
        scored_request("/v1/chat/completions", true),
    )
    .await;
    let mut visible = Vec::new();
    let mut raw = Vec::new();
    for event in &events {
        let choice = &event["choices"][0];
        if let Some(delta) = choice["delta"]["content"]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            let scores = choice["logprobs"]["content"].as_array().unwrap();
            let expected: &[u64] = match delta {
                "α" => &[1],
                "!" => &[],
                "β" => &[3],
                _ => panic!("unexpected text delta"),
            };
            assert_eq!(
                scores
                    .iter()
                    .map(|s| s["token_index"].as_u64().unwrap())
                    .collect::<Vec<_>>(),
                expected
            );
            visible.extend_from_slice(scores);
        }
        if let Some(scores) = event["resin"]["generation_logprobs"].as_array() {
            assert_eq!(choice["delta"], json!({}));
            assert!(choice["logprobs"].is_null());
            raw.extend_from_slice(scores);
        }
    }
    assert_eq!(
        raw.iter()
            .map(|s| s["token_index"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    let (_, full) = json_response(
        scored_router(),
        scored_request("/v1/chat/completions", false),
    )
    .await;
    assert_eq!(full["choices"][0]["message"]["content"], "α!β");
    assert_eq!(full["choices"][0]["logprobs"]["content"], json!(visible));
    assert_eq!(full["resin"]["generation_logprobs"], json!(raw));
}

#[tokio::test]
async fn responses_live_and_final_content_scores_have_the_same_provenance() {
    let events = stream_events(scored_router(), scored_request("/v1/responses", true)).await;
    let deltas = events
        .iter()
        .filter(|event| event["type"] == "response.output_text.delta")
        .collect::<Vec<_>>();
    assert_eq!(deltas.len(), 3);
    assert_eq!(deltas[0]["delta"], "α");
    assert_eq!(deltas[0]["logprobs"][0]["token_index"], 1);
    assert_eq!(deltas[1]["delta"], "!");
    assert_eq!(deltas[1]["logprobs"], json!([]));
    assert_eq!(deltas[2]["delta"], "β");
    assert_eq!(deltas[2]["logprobs"][0]["token_index"], 3);
    let visible = deltas
        .iter()
        .flat_map(|event| event["logprobs"].as_array().unwrap().iter().cloned())
        .collect::<Vec<_>>();
    let raw = events
        .iter()
        .filter(|event| event["type"] == "resin.generation_logprobs.delta")
        .flat_map(|event| event["logprobs"].as_array().unwrap().iter().cloned())
        .collect::<Vec<_>>();
    assert_eq!(raw.len(), 4);
    for event in &events {
        match event["type"].as_str().unwrap() {
            "response.output_text.done" => assert_eq!(event["logprobs"], json!(visible)),
            "response.content_part.done" => assert_eq!(event["part"]["logprobs"], json!(visible)),
            "response.output_item.done" => {
                assert_eq!(event["item"]["content"][0]["logprobs"], json!(visible))
            }
            "response.completed" => {
                assert_eq!(
                    event["response"]["output"][0]["content"][0]["logprobs"],
                    json!(visible)
                );
                assert_eq!(
                    event["response"]["resin"]["generation_logprobs"],
                    json!(raw)
                );
            }
            _ => {}
        }
    }
    let (_, full) = json_response(scored_router(), scored_request("/v1/responses", false)).await;
    assert_eq!(full["output"][0]["content"][0]["text"], "α!β");
    assert_eq!(full["output"][0]["content"][0]["logprobs"], json!(visible));
    assert_eq!(full["resin"]["generation_logprobs"], json!(raw));
}

#[tokio::test]
async fn anthropic_preserves_text_and_ignores_attached_and_raw_scores() {
    let events = stream_events(scored_router(), scored_request("/v1/messages", true)).await;
    let text = events
        .iter()
        .filter_map(|event| event["delta"]["text"].as_str())
        .collect::<String>();
    assert_eq!(text, "α!β");
    assert!(
        events
            .iter()
            .all(|event| !event.to_string().contains("logprobs"))
    );
    let (_, full) = json_response(scored_router(), scored_request("/v1/messages", false)).await;
    assert_eq!(full["content"], json!([{"type": "text", "text": "α!β"}]));
}

#[test]
fn coordinator_score_transport_preserves_valid_negative_infinity() {
    let event = GenerationEvent::Logprobs(vec![resin_http::GeneratedTokenLogprob {
        token: resin_http::TokenLogprob {
            token_id: 42,
            token: "x".to_owned(),
            bytes: Some(vec![b'x']),
            logprob: f32::NEG_INFINITY,
        },
        token_index: 0,
        channel: Some("content".to_owned()),
        top_logprobs: vec![],
    }]);
    let wire = serde_json::to_string(&vec![("global-id", event)]).unwrap();
    let restored: Vec<(String, GenerationEvent)> = serde_json::from_str(&wire).unwrap();
    assert_eq!(restored[0].0, "global-id");
    let GenerationEvent::Logprobs(tokens) = &restored[0].1 else {
        panic!("wrong event")
    };
    assert_eq!(tokens[0].token.logprob, f32::NEG_INFINITY);
    assert_eq!(tokens[0].token.bytes, Some(vec![b'x']));
}

fn recording_router(ranks: usize) -> axum::Router {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(32);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            let request = serde_json::to_string(&job.request).unwrap();
            let _ = job
                .events
                .send(GenerationEvent::TextDelta {
                    delta: request,
                    logprobs: vec![],
                })
                .await;
            let _ = job
                .events
                .send(GenerationEvent::Finished {
                    reason: FinishReason::Stop,
                    input_tokens: 1,
                    cached_tokens: 0,
                    output_tokens: 1,
                    elapsed_ms: 1.0,
                    generation_elapsed_ms: 1.0,
                    time_to_first_token_ms: 0.0,
                })
                .await;
        }
    });
    router(
        "test-model",
        jobs,
        None,
        RouteConfig {
            routed_dp_size: ranks,
            ..RouteConfig::default()
        },
        None,
    )
}

#[tokio::test]
async fn demo_exposes_attention_replica_count() {
    for ranks in [1, 4] {
        let response = recording_router(ranks)
            .oneshot(Request::get("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let html = std::str::from_utf8(&body).unwrap();
        assert!(html.contains(&format!("name=\"resin-dp-size\" content=\"{ranks}\"")));
    }
}

#[tokio::test]
async fn output_token_limits_preserve_omission_and_explicit_values() {
    for (path, input, cases) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
            vec![
                (json!({}), Value::Null),
                (
                    json!({"max_completion_tokens": null, "max_tokens": null}),
                    Value::Null,
                ),
                (json!({"max_tokens": 7}), json!(7)),
                (json!({"max_completion_tokens": 5}), json!(5)),
                (
                    json!({"max_completion_tokens": 5, "max_tokens": 7}),
                    json!(5),
                ),
                (
                    json!({"max_completion_tokens": null, "max_tokens": 7}),
                    json!(7),
                ),
            ],
        ),
        (
            "/v1/responses",
            json!({"input": "hi"}),
            vec![
                (json!({}), Value::Null),
                (json!({"max_output_tokens": null}), Value::Null),
                (json!({"max_output_tokens": 9}), json!(9)),
            ],
        ),
        (
            "/v1/messages",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
            vec![(json!({"max_tokens": 11}), json!(11))],
        ),
    ] {
        for (limits, expected) in cases {
            let mut body = input.clone();
            body["model"] = json!("test-model");
            body.as_object_mut()
                .unwrap()
                .extend(limits.as_object().unwrap().clone());
            let (status, response) = json_response(
                recording_router(1),
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{path}: {body}");
            let content = match path {
                "/v1/chat/completions" => &response["choices"][0]["message"]["content"],
                "/v1/responses" => &response["output"][0]["content"][0]["text"],
                _ => &response["content"][0]["text"],
            };
            let normalized: Value = serde_json::from_str(content.as_str().unwrap()).unwrap();
            assert_eq!(normalized["max_output_tokens"], expected, "{path}: {body}");
        }
    }
}

#[tokio::test]
async fn explicit_zero_output_limit_requires_prompt_logprobs() {
    for (path, input, limits) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
            json!({"max_tokens": 0}),
        ),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
            json!({"max_completion_tokens": 0, "max_tokens": 7}),
        ),
        (
            "/v1/responses",
            json!({"input": "hi"}),
            json!({"max_output_tokens": 0}),
        ),
    ] {
        for prompt_logprobs in [false, true] {
            let mut body = input.clone();
            body["model"] = json!("test-model");
            body["prompt_logprobs"] = json!(prompt_logprobs);
            body.as_object_mut()
                .unwrap()
                .extend(limits.as_object().unwrap().clone());
            let (status, _) = json_response(
                recording_router(1),
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(
                status,
                if prompt_logprobs {
                    StatusCode::OK
                } else {
                    StatusCode::BAD_REQUEST
                },
                "{path}: {body}"
            );
        }
    }
}

#[tokio::test]
async fn routing_metadata_uses_only_explicit_body_or_resin_header() {
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role":"user","content":"hi"}]}),
        ),
        ("/v1/responses", json!({"input":"hi"})),
        (
            "/v1/messages",
            json!({"messages": [{"role":"user","content":"hi"}], "max_tokens":1}),
        ),
    ] {
        for (body_rank, header_rank, expected) in [
            (Value::Null, None, Value::Null),
            (json!(2), None, json!(2)),
            (json!(2), Some("1"), json!(1)),
            (
                json!("invalid body overridden by header"),
                Some("0"),
                json!(0),
            ),
        ] {
            let mut body = body.clone();
            body["model"] = json!("test-model");
            body["routed_dp_rank"] = body_rank;
            let mut request = Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .header("X-Data-Parallel-Rank", "3")
                .header("routed-dp-rank", "3")
                .header("data-parallel-rank", "3");
            if let Some(rank) = header_rank {
                request = request.header("resin-routed-dp-rank", rank);
            }
            let (status, response) = json_response(
                recording_router(4),
                request.body(Body::from(body.to_string())).unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{path}: {response}");
            let content = match path {
                "/v1/chat/completions" => &response["choices"][0]["message"]["content"],
                "/v1/responses" => &response["output"][0]["content"][0]["text"],
                _ => &response["content"][0]["text"],
            };
            let normalized: Value = serde_json::from_str(content.as_str().unwrap()).unwrap();
            assert_eq!(normalized["routed_dp_rank"], expected);
        }
        for rank in [json!(-1), json!(4), json!(1.5), json!(true), json!("1")] {
            let mut body = body.clone();
            body["model"] = json!("test-model");
            body["routed_dp_rank"] = rank;
            let (status, _) = json_response(
                recording_router(4),
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
        }
        for rank in ["-1", "4", "1.5", "banana", ""] {
            let mut body = body.clone();
            body["model"] = json!("test-model");
            let (status, _) = json_response(
                recording_router(4),
                Request::post(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .header("resin-routed-dp-rank", rank)
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {rank}");
        }
    }
}

#[tokio::test]
async fn score_options_are_explicit_normalized_request_fields() {
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role":"user","content":"hi"}], "logprobs":true}),
        ),
        (
            "/v1/responses",
            json!({"input":"hi", "include":["message.output_text.logprobs"]}),
        ),
    ] {
        let mut body = body;
        body["model"] = json!("test-model");
        body["top_logprobs"] = json!(3);
        body["prompt_logprobs"] = json!(true);
        let (status, response) = json_response(
            recording_router(1),
            Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let content = if path.ends_with("completions") {
            &response["choices"][0]["message"]["content"]
        } else {
            &response["output"][0]["content"][0]["text"]
        };
        let normalized: Value = serde_json::from_str(content.as_str().unwrap()).unwrap();
        assert_eq!(normalized["logprobs"], true);
        assert_eq!(normalized["top_logprobs"], 3);
        assert_eq!(normalized["prompt_logprobs"], true);
        body["top_logprobs"] = json!(33);
        let (status, _) = json_response(
            recording_router(1),
            Request::post(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
}

#[tokio::test]
async fn token_counting_enforces_configured_top_logprob_limits_without_generation() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    for (maximum, count, accepted) in [
        (0_u32, 0_u32, true),
        (0, 1, false),
        (2, 2, true),
        (2, 3, false),
        (u32::MAX, u32::MAX, true),
    ] {
        let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(1);
        let counted = Arc::new(AtomicUsize::new(0));
        let calls = Arc::clone(&counted);
        let counter: TokenCounter = Arc::new(move |request, result| {
            calls.fetch_add(1, Ordering::Relaxed);
            assert!(request.logprobs);
            assert_eq!(request.top_logprobs, count);
            let _ = result.send(Ok(17));
        });
        let app = router(
            "test-model",
            jobs,
            Some(counter),
            RouteConfig {
                max_top_logprobs: maximum,
                ..RouteConfig::default()
            },
            None,
        );
        let (status, body) = json_response(
            app,
            Request::post("/v1/responses/input_tokens")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model", "input": "hi",
                        "logprobs": true, "top_logprobs": count,
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(
            status,
            if accepted {
                StatusCode::OK
            } else {
                StatusCode::BAD_REQUEST
            }
        );
        if accepted {
            assert_eq!(body["input_tokens"], 17);
        } else {
            assert_eq!(
                body["error"]["message"],
                format!("top_logprobs must be between 0 and {maximum}")
            );
        }
        assert_eq!(counted.load(Ordering::Relaxed), usize::from(accepted));
        assert!(receiver.try_recv().is_err());
    }
}

#[tokio::test]
async fn chat_completions_returns_reasoning_text_and_usage() {
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
            })
            .to_string(),
        ))
        .unwrap();

    let (status, body) = json_response(test_router(), request).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["choices"][0]["message"]["content"], "hello");
    assert!(body["choices"][0]["logprobs"].is_null());
    assert!(body["resin"].get("generation_logprobs").is_none());
    assert_eq!(
        body["choices"][0]["message"]["reasoning_content"],
        "brief thought"
    );
    assert_eq!(body["usage"]["total_tokens"], 5);
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
}

#[tokio::test]
async fn responses_api_returns_reasoning_and_message_items() {
    let request = Request::post("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({"model": "test-model", "input": "hi"}).to_string(),
        ))
        .unwrap();

    let (status, body) = json_response(test_router(), request).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["object"], "response");
    assert_eq!(body["output"][0]["type"], "reasoning");
    assert_eq!(body["output"][1]["type"], "message");
    assert_eq!(body["output"][1]["content"][0]["text"], "hello");
    assert_eq!(body["output"][1]["content"][0]["logprobs"], json!([]));
    assert!(body["resin"].get("generation_logprobs").is_none());
    assert_eq!(body["usage"]["input_tokens_details"]["cached_tokens"], 2);
}

#[tokio::test]
async fn responses_report_token_limit_endings() {
    for (reason, expected_status, details, terminal_event) in [
        (
            FinishReason::Stop,
            "completed",
            Value::Null,
            "response.completed",
        ),
        (
            FinishReason::Length,
            "incomplete",
            json!({"reason": "max_output_tokens"}),
            "response.incomplete",
        ),
    ] {
        for tool_call in [false, true] {
            let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(2);
            tokio::spawn(async move {
                while let Some(job) = receiver.recv().await {
                    let mut events = vec![GenerationEvent::Started {
                        input_tokens: 3,
                        cached_tokens: 0,
                    }];
                    if tool_call {
                        events.extend([
                            GenerationEvent::ToolCallStart {
                                index: 0,
                                id: "call_weather".into(),
                                name: "weather".into(),
                            },
                            GenerationEvent::ToolCallArgumentsDelta {
                                index: 0,
                                delta: r#"{"city":"Pa"#.into(),
                            },
                        ]);
                    } else {
                        events.push(GenerationEvent::TextDelta {
                            delta: "partial output".into(),
                            logprobs: vec![],
                        });
                    }
                    events.push(GenerationEvent::Finished {
                        reason,
                        input_tokens: 3,
                        cached_tokens: 1,
                        output_tokens: 2,
                        elapsed_ms: 2.0,
                        generation_elapsed_ms: 1.0,
                        time_to_first_token_ms: 1.0,
                    });
                    for event in events {
                        if job.events.send(event).await.is_err() {
                            break;
                        }
                    }
                }
            });
            let app = router("test-model", jobs, None, RouteConfig::default(), None);
            // The engine can hit its context limit even without an explicit output limit.
            for limit in [None, Some(2)] {
                for stream in [false, true] {
                    let mut body = json!({
                        "model": "test-model", "input": "hi", "stream": stream,
                    });
                    if let Some(limit) = limit {
                        body["max_output_tokens"] = json!(limit);
                    }
                    let request = Request::post("/v1/responses")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap();
                    let response = if stream {
                        let events = stream_events(app.clone(), request).await;
                        assert_eq!(events.last().unwrap()["type"], terminal_event);
                        assert_eq!(
                            events
                                .iter()
                                .filter(|event| matches!(
                                    event["type"].as_str(),
                                    Some("response.completed" | "response.incomplete")
                                ))
                                .count(),
                            1
                        );
                        events.last().unwrap()["response"].clone()
                    } else {
                        let (status, response) = json_response(app.clone(), request).await;
                        assert_eq!(status, StatusCode::OK);
                        response
                    };
                    assert_eq!(response["status"], expected_status);
                    assert_eq!(response["incomplete_details"], details);
                    assert!(response["error"].is_null());
                    assert_eq!(response["max_output_tokens"], json!(limit));
                    assert_eq!(response["usage"]["output_tokens"], 2);
                    assert_eq!(response["usage"]["total_tokens"], 5);
                    if tool_call {
                        assert_eq!(response["output"][0]["arguments"], r#"{"city":"Pa"#);
                    } else {
                        assert_eq!(
                            response["output"][0]["content"][0]["text"],
                            "partial output"
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn anthropic_messages_returns_thinking_and_text_blocks() {
    let request = Request::post("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
            })
            .to_string(),
        ))
        .unwrap();

    let (status, body) = json_response(test_router(), request).await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["type"], "message");
    assert_eq!(body["content"][0]["type"], "thinking");
    assert_eq!(body["content"][1], json!({"type": "text", "text": "hello"}));
    assert_eq!(body["usage"]["output_tokens"], 2);
}

#[tokio::test]
async fn route_flags_remove_disabled_apis_and_demo() {
    let (jobs, _receiver) = mpsc::channel(32);
    let app = router(
        "test-model",
        jobs,
        None,
        RouteConfig {
            enable_openai: false,
            enable_anthropic: false,
            enable_demo: false,
            ..RouteConfig::default()
        },
        None,
    );
    for path in ["/", "/v1/models", "/v1/chat/completions", "/v1/messages"] {
        let response = app
            .clone()
            .oneshot(Request::get(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
    }
    let response = app
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn chat_completions_streams_tool_calls_and_resin_metrics() {
    let request = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "weather?"}],
                "stream": true,
                "stream_options": {"include_usage": true},
            })
            .to_string(),
        ))
        .unwrap();

    let response = tool_router().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let events = std::str::from_utf8(&body).unwrap();
    assert!(events.contains(r#""reasoning_content":"check weather""#));
    assert!(events.contains(r#""name":"weather""#));
    assert!(events.contains(r#""finish_reason":"tool_calls""#));
    assert!(events.contains(r#""generation_elapsed_ms":20.0"#));
    assert!(events.contains(r#""cached_tokens":4"#));
    assert!(events.contains(r#""tokens_per_second":200.0"#));
    assert!(events.contains("data: [DONE]"));
}

#[tokio::test]
async fn tool_calls_map_to_responses_and_anthropic_shapes() {
    let responses_request = Request::post("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({"model": "test-model", "input": "weather?"}).to_string(),
        ))
        .unwrap();
    let (status, response) = json_response(tool_router(), responses_request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(response["output"][1]["type"], "function_call");
    assert_eq!(response["output"][1]["name"], "weather");
    assert_eq!(response["output"][1]["arguments"], r#"{"city":"Paris"}"#);

    let messages_request = Request::post("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "weather?"}],
            })
            .to_string(),
        ))
        .unwrap();
    let (status, message) = json_response(tool_router(), messages_request).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(message["content"][1]["type"], "tool_use");
    assert_eq!(message["content"][1]["input"], json!({"city": "Paris"}));
    assert_eq!(message["stop_reason"], "tool_use");
}

#[tokio::test]
async fn responses_and_anthropic_streams_emit_protocol_events() {
    let responses_request = Request::post("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({"model": "test-model", "input": "hi", "stream": true}).to_string(),
        ))
        .unwrap();
    let response = test_router().oneshot(responses_request).await.unwrap();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let events = std::str::from_utf8(&body).unwrap();
    assert!(events.contains(r#""type":"response.reasoning_summary_text.delta""#));
    assert!(events.contains(r#""type":"response.output_text.delta""#));
    assert!(events.contains(r#""type":"response.completed""#));

    let messages_request = Request::post("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
            })
            .to_string(),
        ))
        .unwrap();
    let response = test_router().oneshot(messages_request).await.unwrap();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let events = std::str::from_utf8(&body).unwrap();
    assert!(events.contains("event: message_start"));
    assert!(events.contains(r#""type":"thinking_delta""#));
    assert!(events.contains(r#""type":"text_delta""#));
    assert!(events.contains("event: message_stop"));
}

fn generation_request(path: &str, stream: bool) -> Request<Body> {
    let body = if path == "/v1/responses" {
        json!({"model": "test-model", "input": "hi", "stream": stream})
    } else {
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "stream": stream,
        })
    };
    Request::post(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

#[tokio::test]
async fn full_admission_queue_rejects_each_api_without_waiting() {
    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        let (jobs, receiver) = mpsc::channel(1);
        let app = router("test-model", jobs, None, RouteConfig::default(), None);
        let first = app
            .clone()
            .oneshot(generation_request(path, true))
            .await
            .unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        let (status, body) = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            json_response(app, generation_request(path, false)),
        )
        .await
        .expect("overload must be rejected immediately");
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("queue is full")
        );
        assert_eq!(receiver.len(), 1);
    }
}

#[tokio::test]
async fn stopped_actor_fails_health_and_generation_admission() {
    let (jobs, receiver) = mpsc::channel(1);
    let app = router("test-model", jobs, None, RouteConfig::default(), None);
    drop(receiver);
    let (status, _) = json_response(
        app.clone(),
        Request::get("/health").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let (status, _) = json_response(app, generation_request("/v1/responses", false)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn slow_stream_has_a_bounded_queue_and_does_not_block_another_response() {
    let (jobs, mut receiver) = mpsc::channel(2);
    let app = router("test-model", jobs, None, RouteConfig::default(), None);
    let slow = app
        .clone()
        .oneshot(generation_request("/v1/chat/completions", true))
        .await
        .unwrap();
    let slow_job = receiver.recv().await.unwrap();
    for _ in 0..resin_http::EVENT_QUEUE_CAPACITY {
        slow_job
            .events
            .try_send(GenerationEvent::TextDelta {
                delta: "x".to_owned(),
                logprobs: vec![],
            })
            .unwrap();
    }
    assert!(matches!(
        slow_job.events.try_send(GenerationEvent::TextDelta {
            delta: "overflow".to_owned(),
            logprobs: vec![]
        }),
        Err(mpsc::error::TrySendError::Full(_)),
    ));
    drop(slow_job);

    let fast = tokio::spawn(json_response(
        app,
        generation_request("/v1/responses", false),
    ));
    let fast_job = receiver.recv().await.unwrap();
    fast_job
        .events
        .try_send(GenerationEvent::TextDelta {
            delta: "finished".to_owned(),
            logprobs: vec![],
        })
        .unwrap();
    fast_job
        .events
        .try_send(GenerationEvent::Finished {
            reason: FinishReason::Stop,
            input_tokens: 1,
            cached_tokens: 0,
            output_tokens: 1,
            elapsed_ms: 1.0,
            generation_elapsed_ms: 1.0,
            time_to_first_token_ms: 0.0,
        })
        .unwrap();
    let (status, _) = tokio::time::timeout(std::time::Duration::from_secs(1), fast)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(status, StatusCode::OK);

    let bytes = slow.into_body().collect().await.unwrap().to_bytes();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.contains("ended before completion"));
    assert!(!text.contains("overflow"));
}

#[tokio::test]
async fn failed_requests_never_return_partial_success() {
    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        for streaming in [false, true] {
            for explicit_error in [false, true] {
                let (jobs, mut receiver) = mpsc::channel(1);
                let app = router("test-model", jobs, None, RouteConfig::default(), None);
                let pending = tokio::spawn(app.oneshot(generation_request(path, streaming)));
                let job = receiver.recv().await.unwrap();
                job.events
                    .try_send(GenerationEvent::TextDelta {
                        delta: "partial".to_owned(),
                        logprobs: vec![],
                    })
                    .unwrap();
                if explicit_error {
                    job.events
                        .try_send(GenerationEvent::Error {
                            message: "model execution failed".to_owned(),
                        })
                        .unwrap();
                }
                drop(job);
                let response = pending.await.unwrap().unwrap();
                assert_eq!(
                    response.status(),
                    if streaming {
                        StatusCode::OK
                    } else {
                        StatusCode::INTERNAL_SERVER_ERROR
                    }
                );
                let bytes = response.into_body().collect().await.unwrap().to_bytes();
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(
                    text.contains(if explicit_error {
                        "model execution failed"
                    } else if streaming {
                        "ended before completion"
                    } else {
                        "ended the request without a result"
                    }),
                    "{path}"
                );
                if !streaming {
                    let body: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(
                        body["error"]["type"],
                        if path == "/v1/messages" {
                            "api_error"
                        } else {
                            "server_error"
                        }
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn programmatic_shutdown_closes_the_listener() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (jobs, _receiver) = mpsc::channel(1);
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(resin_http::serve_router_with_shutdown(
        listener,
        router("test-model", jobs, None, RouteConfig::default(), None),
        async {
            let _ = stopped.await;
        },
    ));
    stop.send(()).unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(1), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(tokio::net::TcpStream::connect(address).await.is_err());
}

#[tokio::test]
async fn priorities_are_opt_in_typed_and_separate_from_recipe_extras() {
    for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
        for (enabled, priority, expected_status) in [
            (false, Some(json!(0)), StatusCode::BAD_REQUEST),
            (false, None, StatusCode::OK),
            (false, Some(json!(null)), StatusCode::OK),
            (true, Some(json!(-5)), StatusCode::OK),
            (true, Some(json!(true)), StatusCode::UNPROCESSABLE_ENTITY),
            (
                true,
                Some(json!(2147483648u64)),
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
        ] {
            let (jobs, mut receiver) = mpsc::channel(1);
            let app = router(
                "test-model",
                jobs,
                None,
                RouteConfig {
                    enable_priority_scheduling: enabled,
                    ..RouteConfig::default()
                },
                None,
            );
            let mut body = json!({
                "model": "test-model", "input": "hi", "max_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}], "stream": true,
            });
            if let Some(priority) = &priority {
                body["priority"] = priority.clone();
            }
            let response = app
                .oneshot(
                    Request::post(path)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), expected_status, "{path}");
            if expected_status == StatusCode::OK {
                let request = receiver.try_recv().unwrap().request;
                assert_eq!(
                    request.priority,
                    priority.and_then(|p| p.as_i64()).map(|p| p as i32)
                );
                assert!(!request.extra.contains_key("priority"));
            } else {
                assert!(receiver.try_recv().is_err());
            }
        }
    }
}

#[tokio::test]
async fn responses_keep_output_indices_when_text_precedes_multiple_tool_calls() {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(2);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            for event in [
                GenerationEvent::TextDelta {
                    delta: "Checking ".into(),
                    logprobs: vec![],
                },
                GenerationEvent::ToolCallStart {
                    index: 0,
                    id: "call_first".into(),
                    name: "first".into(),
                },
                GenerationEvent::ToolCallArgumentsDelta {
                    index: 0,
                    delta: "{}".into(),
                },
                GenerationEvent::ToolCallStart {
                    index: 1,
                    id: "call_second".into(),
                    name: "second".into(),
                },
                GenerationEvent::ToolCallArgumentsDelta {
                    index: 1,
                    delta: "{}".into(),
                },
                GenerationEvent::TextDelta {
                    delta: "both".into(),
                    logprobs: vec![],
                },
                GenerationEvent::Finished {
                    reason: FinishReason::Stop,
                    input_tokens: 1,
                    cached_tokens: 0,
                    output_tokens: 6,
                    elapsed_ms: 1.0,
                    generation_elapsed_ms: 1.0,
                    time_to_first_token_ms: 0.0,
                },
            ] {
                if job.events.send(event).await.is_err() {
                    break;
                }
            }
        }
    });
    let app = router("test-model", jobs, None, RouteConfig::default(), None);
    let events = stream_events(app.clone(), generation_request("/v1/responses", true)).await;
    let added = events
        .iter()
        .filter(|event| event["type"] == "response.output_item.added")
        .collect::<Vec<_>>();
    assert_eq!(added.len(), 3);
    for (index, event) in added.iter().enumerate() {
        assert_eq!(event["output_index"], index);
    }
    let types = ["message", "function_call", "function_call"];
    for (event, kind) in added.iter().zip(types) {
        assert_eq!(event["item"]["type"], kind);
    }
    for event in &events {
        let expected = match event["type"].as_str().unwrap() {
            "response.output_text.delta"
            | "response.output_text.done"
            | "response.content_part.added"
            | "response.content_part.done" => Some(0),
            "response.function_call_arguments.delta" | "response.function_call_arguments.done" => {
                Some(if event["item_id"].as_str().unwrap().ends_with("_0") {
                    1
                } else {
                    2
                })
            }
            _ => None,
        };
        if let Some(index) = expected {
            assert_eq!(event["output_index"], index);
        }
    }
    let completed = &events.last().unwrap()["response"]["output"];
    assert_eq!(completed.as_array().unwrap().len(), 3);
    for (item, kind) in completed.as_array().unwrap().iter().zip(types) {
        assert_eq!(item["type"], kind);
    }
    assert_eq!(completed[0]["content"][0]["text"], "Checking both");
    let (_, full) = json_response(app, generation_request("/v1/responses", false)).await;
    for (item, kind) in full["output"].as_array().unwrap().iter().zip(types) {
        assert_eq!(item["type"], kind);
    }
}

#[tokio::test]
async fn anthropic_claude_code_compat_blocks_usage_signatures_and_errors() {
    // 1) Request normalization: redacted_thinking, mixed image/document tool_result,
    //    is_error preservation, empty text array preservation, and strict tool preservation.
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(4);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            let captured = serde_json::to_string(&json!({
                "messages": job.request.messages,
                "tools": job.request.tools,
            }))
            .unwrap();
            let _ = job
                .events
                .send(GenerationEvent::Started {
                    input_tokens: 42,
                    cached_tokens: 16,
                })
                .await;
            let _ = job
                .events
                .send(GenerationEvent::ReasoningDelta("step A".into()))
                .await;
            let _ = job
                .events
                .send(GenerationEvent::TextDelta {
                    delta: captured,
                    logprobs: vec![],
                })
                .await;
            let _ = job
                .events
                .send(GenerationEvent::Finished {
                    reason: FinishReason::Stop,
                    input_tokens: 42,
                    cached_tokens: 16,
                    output_tokens: 9,
                    elapsed_ms: 10.0,
                    generation_elapsed_ms: 5.0,
                    time_to_first_token_ms: 5.0,
                })
                .await;
        }
    });
    let app = router("test-model", jobs, None, RouteConfig::default(), None);

    let req_body = json!({
        "model": "test-model",
        "max_tokens": 64,
        "system": [{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "Read", "description": "read file", "strict": true, "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": ""}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "prior plan", "signature": "banz_sig_v1_deadbeef"},
                {"type": "redacted_thinking", "data": "opaque-encrypted-blob"},
                {"type": "tool_use", "id": "call_1", "name": "Read", "input": {"path": "screen.png"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "is_error": true, "content": [
                    {"type": "text", "text": "permission denied"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBOR"}}
                ]},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/"}},
                {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "inline doc"}}
            ]}
        ]
    });
    let (status, resp) = json_response(
        app.clone(),
        Request::post("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(req_body.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "resp={resp}");
    // Anthropic input_tokens excludes cache_read_input_tokens (42 - 16 = 26, P2-1).
    assert_eq!(resp["usage"]["input_tokens"], 26);
    assert_eq!(resp["usage"]["cache_read_input_tokens"], 16);
    assert_eq!(resp["usage"]["cache_creation_input_tokens"], 0);
    assert_eq!(resp["usage"]["output_tokens"], 9);
    assert_eq!(resp["content"][0]["type"], "thinking");
    assert!(
        resp["content"][0]["signature"]
            .as_str()
            .is_some_and(|s| s.starts_with("banz_sig_v1_") && s.len() > 16)
    );
    let captured: Value = serde_json::from_str(resp["content"][1]["text"].as_str().unwrap()).unwrap();
    assert_eq!(captured["tools"][0]["strict"], true);
    let msgs = captured["messages"].as_array().unwrap();
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[1], json!({"role": "user", "content": ""}));
    assert_eq!(msgs[2]["role"], "assistant");
    assert_eq!(msgs[2]["reasoning_content"], "prior plan");
    assert_eq!(msgs[3]["role"], "tool");
    assert_eq!(msgs[3]["is_error"], true);
    let tool_txt = msgs[3]["content"].as_str().unwrap();
    assert!(tool_txt.starts_with("[tool_error]\n"), "tool_txt={tool_txt}");
    assert!(tool_txt.contains("permission denied"));
    assert!(tool_txt.contains("image/png"));
    assert!(tool_txt.contains("text-only"));
    let user_tail = msgs[4]["content"].as_str().unwrap();
    assert!(user_tail.contains("image/jpeg"));
    assert!(user_tail.contains("inline doc"));

    // 2) Top-level "type": "error" on Anthropic 400 / 404 errors and count_tokens 503.
    let (bad_st, bad_body) = json_response(
        app.clone(),
        Request::post("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"model": "test-model", "messages": []}).to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(bad_st, StatusCode::BAD_REQUEST);
    assert_eq!(bad_body["type"], "error");
    assert_eq!(bad_body["error"]["type"], "invalid_request_error");

    let (nf_st, nf_body) = json_response(
        app.clone(),
        Request::post("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({"model": "wrong", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(nf_st, StatusCode::NOT_FOUND);
    assert_eq!(nf_body["type"], "error");
    assert_eq!(nf_body["error"]["type"], "not_found_error");

    let (ct_st, ct_body) = json_response(
        app,
        Request::post("/v1/messages/count_tokens")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]})
                    .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(ct_st, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(ct_body["type"], "error");
}

#[tokio::test]
async fn anthropic_sse_monotonic_block_indices_and_signature_delta() {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(2);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            for ev in [
                GenerationEvent::Started {
                    input_tokens: 10,
                    cached_tokens: 4,
                },
                GenerationEvent::TextDelta {
                    delta: "preface ".into(),
                    logprobs: vec![],
                },
                GenerationEvent::ReasoningDelta("interleaved thought".into()),
                GenerationEvent::ToolCallStart {
                    index: 0,
                    id: "call_a".into(),
                    name: "Bash".into(),
                },
                GenerationEvent::ToolCallArgumentsDelta {
                    index: 0,
                    delta: r#"{"command":"ls"}"#.into(),
                },
                // Non-contiguous logical tool index (5) must map to wire index 3, never usize::MAX!
                GenerationEvent::ToolCallStart {
                    index: 5,
                    id: "call_b".into(),
                    name: "Read".into(),
                },
                GenerationEvent::ToolCallArgumentsDelta {
                    index: 5,
                    delta: r#"{"path":"a.rs"}"#.into(),
                },
                GenerationEvent::Finished {
                    reason: FinishReason::Stop,
                    input_tokens: 10,
                    cached_tokens: 4,
                    output_tokens: 12,
                    elapsed_ms: 5.0,
                    generation_elapsed_ms: 3.0,
                    time_to_first_token_ms: 2.0,
                },
            ] {
                let _ = job.events.send(ev).await;
            }
        }
    });
    let app = router("test-model", jobs, None, RouteConfig::default(), None);
    let events = stream_events(app, generation_request("/v1/messages", true)).await;

    let mut open_block: Option<u64> = None;
    let mut expected_next = 0_u64;
    let mut saw_signature_delta = false;
    let mut stop_order = Vec::new();
    for ev in &events {
        match ev["type"].as_str().unwrap() {
            "message_start" => {
                // NIT 3: message_start.usage.input_tokens excludes cache_read_input_tokens (10 - 4 = 6).
                assert_eq!(ev["message"]["usage"]["input_tokens"], 6);
                assert_eq!(ev["message"]["usage"]["cache_read_input_tokens"], 4);
                assert_eq!(ev["message"]["usage"]["cache_creation_input_tokens"], 0);
            }
            "content_block_start" => {
                assert!(open_block.is_none(), "previous block must close before start: {ev}");
                let idx = ev["index"].as_u64().unwrap();
                assert_eq!(idx, expected_next, "non-monotonic block index: {ev}");
                expected_next += 1;
                open_block = Some(idx);
            }
            "content_block_delta" => {
                let idx = ev["index"].as_u64().unwrap();
                assert_eq!(open_block, Some(idx), "delta for non-open block: {ev}");
                if ev["delta"]["type"] == "signature_delta" {
                    assert_eq!(idx, 1);
                    assert!(
                        ev["delta"]["signature"]
                            .as_str()
                            .is_some_and(|s| s.starts_with("banz_sig_v1_"))
                    );
                    saw_signature_delta = true;
                }
            }
            "content_block_stop" => {
                let idx = ev["index"].as_u64().unwrap();
                assert_eq!(open_block, Some(idx), "stop without matching open block: {ev}");
                stop_order.push(idx);
                open_block = None;
            }
            "message_delta" => {
                assert!(open_block.is_none(), "block left open at message_delta");
                assert_eq!(ev["delta"]["stop_reason"], "tool_use");
                assert_eq!(ev["usage"]["input_tokens"], 6);
                assert_eq!(ev["usage"]["cache_read_input_tokens"], 4);
                assert_eq!(ev["usage"]["cache_creation_input_tokens"], 0);
            }
            _ => {}
        }
    }
    assert!(saw_signature_delta, "expected signature_delta on thinking close");
    assert_eq!(stop_order, vec![0, 1, 2, 3]);
}

#[tokio::test]
async fn r57_14_typed_openai_and_anthropic_sse_chunks_match_exact_json_schema() {
    let (jobs, mut receiver) = mpsc::channel::<GenerationJob>(8);
    tokio::spawn(async move {
        while let Some(job) = receiver.recv().await {
            let _ = job.events.try_send(GenerationEvent::Started {
                input_tokens: 12,
                cached_tokens: 4,
            });
            let _ = job.events.try_send(GenerationEvent::FirstToken);
            let _ = job
                .events
                .try_send(GenerationEvent::ReasoningDelta("plan ".to_owned()));
            let _ = job.events.try_send(GenerationEvent::TextDelta {
                delta: "hello 🦀".to_owned(),
                logprobs: vec![GeneratedTokenLogprob {
                    token: TokenLogprob {
                        token_id: 42,
                        token: "hello 🦀".to_owned(),
                        bytes: Some("hello 🦀".as_bytes().to_vec()),
                        logprob: -0.25,
                    },
                    token_index: 0,
                    channel: Some("content".to_owned()),
                    top_logprobs: vec![],
                }],
            });
            let _ = job.events.try_send(GenerationEvent::ToolCallStart {
                index: 0,
                id: "call_1".to_owned(),
                name: "lookup".to_owned(),
            });
            let _ = job.events.try_send(GenerationEvent::ToolCallArgumentsDelta {
                index: 0,
                delta: r#"{"k":"v"}"#.to_owned(),
            });
            let _ = job.events.try_send(GenerationEvent::Finished {
                reason: FinishReason::Stop,
                input_tokens: 12,
                cached_tokens: 4,
                output_tokens: 5,
                elapsed_ms: 25.0,
                generation_elapsed_ms: 20.0,
                time_to_first_token_ms: 5.0,
            });
        }
    });
    let app = router("test-model", jobs, None, RouteConfig::default(), None);

    // 1) OpenAI chat completions streaming (with logprobs + stream_options.include_usage).
    let oai_req = Request::post("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "test-model",
                "stream": true,
                "logprobs": true,
                "stream_options": {"include_usage": true},
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string(),
        ))
        .unwrap();
    let oai_resp = app.clone().oneshot(oai_req).await.unwrap();
    assert_eq!(oai_resp.status(), StatusCode::OK);
    let oai_body = String::from_utf8(
        oai_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let oai_datas: Vec<&str> = oai_body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(oai_datas.last(), Some(&"[DONE]"));
    assert_eq!(oai_datas.len(), 8, "expected 7 JSON chunks + [DONE]: {oai_datas:?}");

    let c0: Value = serde_json::from_str(oai_datas[0]).unwrap();
    let req_id = c0["id"].as_str().unwrap();
    let created = c0["created"].as_u64().unwrap();
    let expected_oai = [
        json!({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "test-model", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null, "logprobs": null}]}).to_string(),
        json!({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "test-model", "choices": [{"index": 0, "delta": {"reasoning_content": "plan "}, "finish_reason": null, "logprobs": null}]}).to_string(),
        json!({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "test-model", "choices": [{"index": 0, "delta": {"content": "hello 🦀"}, "finish_reason": null, "logprobs": {"content": [{"token_id": 42, "token": "hello 🦀", "bytes": "hello 🦀".as_bytes().to_vec(), "logprob": -0.25, "token_index": 0, "channel": "content", "top_logprobs": []}], "refusal": null}}]}).to_string(),
        json!({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "test-model", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": ""}}]}, "finish_reason": null, "logprobs": null}]}).to_string(),
        json!({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "test-model", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"k\":\"v\"}"}}]}, "finish_reason": null, "logprobs": null}]}).to_string(),
        json!({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "test-model", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls", "logprobs": null}], "resin": {"prompt_tokens": 12, "cached_tokens": 4, "completion_tokens": 5, "elapsed_ms": 25.0, "generation_elapsed_ms": 20.0, "time_to_first_token_ms": 5.0, "tokens_per_second": 250.0}}).to_string(),
        json!({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": "test-model", "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17, "prompt_tokens_details": {"cached_tokens": 4}, "completion_tokens_details": {"reasoning_tokens": 0}}}).to_string(),
    ];
    for (idx, exp) in expected_oai.iter().enumerate() {
        assert_eq!(
            oai_datas[idx],
            exp.as_str(),
            "OpenAI SSE chunk {idx} must be 100% byte-identical"
        );
    }

    // 2) Anthropic Messages streaming (message_start -> thinking + signature -> text -> tool_use -> message_delta -> message_stop).
    let ant_req = Request::post("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({
                "model": "test-model",
                "max_tokens": 32,
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}]
            })
            .to_string(),
        ))
        .unwrap();
    let ant_resp = app.oneshot(ant_req).await.unwrap();
    assert_eq!(ant_resp.status(), StatusCode::OK);
    let ant_body = String::from_utf8(
        ant_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let ant_datas: Vec<&str> = ant_body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(ant_datas.len(), 13, "expected 13 Anthropic SSE events: {ant_datas:?}");
    let m0: Value = serde_json::from_str(ant_datas[0]).unwrap();
    let msg_id = m0["message"]["id"].as_str().unwrap();
    let sig_ev: Value = serde_json::from_str(ant_datas[3]).unwrap();
    let sig = sig_ev["delta"]["signature"].as_str().unwrap();
    let expected_ant = [
        json!({"type": "message_start", "message": {"id": msg_id, "type": "message", "role": "assistant", "model": "test-model", "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 8, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 4, "output_tokens": 0}}}).to_string(),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}).to_string(),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "plan "}}).to_string(),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": sig}}).to_string(),
        json!({"type": "content_block_stop", "index": 0}).to_string(),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}).to_string(),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "hello 🦀"}}).to_string(),
        json!({"type": "content_block_stop", "index": 1}).to_string(),
        json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "call_1", "name": "lookup", "input": {}}}).to_string(),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"k\":\"v\"}"}}).to_string(),
        json!({"type": "content_block_stop", "index": 2}).to_string(),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null}, "usage": {"input_tokens": 8, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 4, "output_tokens": 5}}).to_string(),
        json!({"type": "message_stop"}).to_string(),
    ];
    for (idx, exp) in expected_ant.iter().enumerate() {
        assert_eq!(
            ant_datas[idx],
            exp.as_str(),
            "Anthropic SSE event {idx} must be 100% byte-identical"
        );
    }
}
