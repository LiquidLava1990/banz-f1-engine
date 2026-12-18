use std::{
    collections::BTreeMap,
    convert::Infallible,
    time::{SystemTime, UNIX_EPOCH},
};

use async_stream::stream;
use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{
        Html, IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::{
    AppState, RequestError, RequestResult, ResponseMetadata,
    protocol::{
        ConversationRequest, FIRST_USER_PREFIX_BYTES_KEY, FinishReason, GenerationEvent,
        ResponseAccumulator, ResponseOutput, json_error,
    },
    request_error,
    ui::index_html,
};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OneOrManyStrings {
    One(String),
    Many(Vec<String>),
}

impl OneOrManyStrings {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatRequest {
    model: String,
    priority: Option<i32>,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    max_completion_tokens: Option<usize>,
    max_tokens: Option<usize>,
    #[serde(default = "default_temperature")]
    temperature: f64,
    #[serde(default = "default_top_p")]
    top_p: f64,
    top_k: Option<u32>,
    seed: Option<i64>,
    logprobs: Option<bool>,
    top_logprobs: Option<u32>,
    #[serde(default)]
    prompt_logprobs: bool,
    routed_dp_rank: Option<Value>,
    stop: Option<OneOrManyStrings>,
    reasoning_effort: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: StreamOptions,
    n: Option<u32>,
    cache_salt: Option<String>,
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesRequest {
    model: String,
    priority: Option<i32>,
    input: Value,
    stop: Option<OneOrManyStrings>,
    #[serde(default)]
    include: Vec<String>,
    instructions: Option<String>,
    #[serde(default)]
    tools: Vec<Value>,
    max_output_tokens: Option<usize>,
    #[serde(default = "default_temperature")]
    temperature: f64,
    #[serde(default = "default_top_p")]
    top_p: f64,
    top_k: Option<u32>,
    seed: Option<i64>,
    logprobs: Option<bool>,
    top_logprobs: Option<u32>,
    #[serde(default)]
    prompt_logprobs: bool,
    routed_dp_rank: Option<Value>,
    reasoning: Option<Value>,
    #[serde(default)]
    stream: bool,
    cache_salt: Option<String>,
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

const fn default_temperature() -> f64 {
    1.0
}

const fn default_top_p() -> f64 {
    1.0
}

pub async fn index(State(state): State<AppState>) -> Html<String> {
    Html(index_html(state.routed_dp_size))
}

pub async fn health(State(state): State<AppState>) -> Response {
    if state.jobs.is_closed() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "unavailable"})),
        )
            .into_response()
    } else {
        Json(json!({"status": "ok"})).into_response()
    }
}

pub async fn models(State(state): State<AppState>) -> Json<Value> {
    let mut body = json!({
        "object": "list",
        "data": [{
            "id": state.model.as_ref(),
            "object": "model",
            "created": 0,
            "owned_by": "resin",
            "architecture": {
                "input_modalities": state.input_modalities.as_ref(),
                "output_modalities": ["text"]
            },
            "context_length": state.context_length
        }]
    });
    if let Some(long) = state.context_limit.and_then(|c| c.long_slot_max) {
        body["data"][0]["long_slot_max"] = json!(long);
    }
    Json(body)
}

pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ChatRequest>,
) -> RequestResult<Response> {
    let stream = body.stream;
    let include_usage = body.stream_options.include_usage;
    let mut request = chat_request(&state, &headers, body)?;
    state.pass_images(&mut request.messages).await?;
    let slot = match state.admit_context(&request, true).await {
        Ok(slot) => slot,
        Err(refused) => return Ok(refused),
    };
    let (metadata, receiver) = state.enqueue_with_slot(request, "server_error", slot)?;
    Ok(if stream {
        chat_stream(metadata, receiver, include_usage).into_response()
    } else {
        chat_response(metadata, receiver).await
    })
}

fn chat_request(
    state: &AppState,
    headers: &HeaderMap,
    mut body: ChatRequest,
) -> RequestResult<ConversationRequest> {
    body.extra.remove(FIRST_USER_PREFIX_BYTES_KEY);
    let routed_dp_rank = routed_rank(state, headers, body.routed_dp_rank)?;
    validate_model(state, &body.model, "invalid_request_error")?;
    validate_sampling(body.temperature, body.top_p, body.top_k, body.seed)?;
    validate_logprobs(body.top_logprobs, state.max_top_logprobs)?;
    validate_stops(body.stop.as_ref())?;
    if body.messages.is_empty() {
        return Err(invalid_request("messages must not be empty"));
    }
    if body.n.unwrap_or(1) != 1 {
        return Err(invalid_request("Resin currently supports only n=1"));
    }
    if !state.image_passthrough {
        crate::media_passthrough::images_to_notes(&mut body.messages);
    }
    let max_output_tokens = body.max_completion_tokens.or(body.max_tokens);
    if max_output_tokens == Some(0) && !body.prompt_logprobs {
        return Err(invalid_request(
            "max_completion_tokens must be positive unless prompt_logprobs is enabled",
        ));
    }
    Ok(ConversationRequest {
        id: state.request_id("chatcmpl"),
        priority: request_priority(state, body.priority)?,
        model: body.model,
        messages: body.messages,
        tools: function_tools(body.tools)?,
        max_output_tokens,
        temperature: body.temperature,
        top_p: body.top_p,
        top_k: body.top_k,
        seed: body.seed,
        logprobs: body.logprobs.unwrap_or(false) || body.top_logprobs.unwrap_or(0) > 0,
        top_logprobs: body.top_logprobs.unwrap_or(0),
        prompt_logprobs: body.prompt_logprobs,
        routed_dp_rank,
        stop: body.stop.map_or_else(Vec::new, OneOrManyStrings::into_vec),
        reasoning_effort: body.reasoning_effort,
        cache_salt: body.cache_salt,
        chat_template_kwargs: body.chat_template_kwargs,
        extra: body.extra,
    })
}

async fn chat_response(
    request: ResponseMetadata,
    receiver: mpsc::Receiver<GenerationEvent>,
) -> Response {
    let response = match ResponseAccumulator::collect(receiver).await {
        Ok(response) => response,
        Err(message) => return internal_error(message),
    };
    let reason = response.reason.expect("collector requires completion");
    let tool_calls = response
        .tool_calls
        .iter()
        .filter(|tool| {
            reason != FinishReason::Length
                || serde_json::from_str::<Value>(&tool.arguments)
                    .is_ok_and(|v| v.is_object())
        })
        .map(|tool| {
            json!({
                "id": tool.id,
                "type": "function",
                "function": {"name": tool.name, "arguments": tool.arguments},
            })
        })
        .collect::<Vec<_>>();
    let mut message = json!({"role": "assistant", "content": response.text});
    if !response.reasoning.is_empty() {
        message["reasoning_content"] = json!(response.reasoning);
    }
    if !tool_calls.is_empty() {
        message["tool_calls"] = json!(tool_calls);
    }
    let logprobs = chat_logprobs(&request, &response.content_logprobs);
    Json(json!({
        "id": request.id,
        "object": "chat.completion",
        "created": unix_seconds(),
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": reason.openai(!tool_calls.is_empty()),
            "logprobs": logprobs,
        }],
        "usage": usage(response.input_tokens, response.cached_tokens, response.output_tokens),
        "resin": raw_scores(&request, &response),
    }))
    .into_response()
}

fn chat_stream(
    request: ResponseMetadata,
    mut receiver: mpsc::Receiver<GenerationEvent>,
    include_usage: bool,
) -> Sse<impl futures_core::Stream<Item = Result<Event, Infallible>>> {
    let output = stream! {
        let mut terminated = false;
        let mut errored = false;
        let created = unix_seconds();
        let mut has_tool_calls = false;
        while let Some(event) = receiver.recv().await {
            let payload = match event {
                GenerationEvent::Started { .. } => serialize_chat_chunk(
                    &request,
                    created,
                    OpenAiRoleDelta {
                        role: "assistant",
                        content: "",
                    },
                    None,
                    None,
                    None,
                ),
                GenerationEvent::ReasoningDelta(delta) => serialize_chat_chunk(
                    &request,
                    created,
                    OpenAiReasoningDelta {
                        reasoning_content: &delta,
                    },
                    None,
                    None,
                    None,
                ),
                GenerationEvent::TextDelta { delta, logprobs } => {
                    let lp = request.logprobs.then_some(OpenAiChatLogprobs {
                        content: &logprobs,
                        refusal: None,
                    });
                    serialize_chat_chunk(
                        &request,
                        created,
                        OpenAiContentDelta { content: &delta },
                        None,
                        lp,
                        None,
                    )
                }
                GenerationEvent::ToolCallStart { index, id, name } => {
                    has_tool_calls = true;
                    serialize_chat_chunk(
                        &request,
                        created,
                        OpenAiToolCallStartDelta {
                            tool_calls: [OpenAiToolCallStartItem {
                                index,
                                id: &id,
                                kind: "function",
                                function: OpenAiToolCallStartFunction {
                                    name: &name,
                                    arguments: "",
                                },
                            }],
                        },
                        None,
                        None,
                        None,
                    )
                }
                GenerationEvent::ToolCallArgumentsDelta { index, delta } => serialize_chat_chunk(
                    &request,
                    created,
                    OpenAiToolCallArgsDelta {
                        tool_calls: [OpenAiToolCallArgsItem {
                            index,
                            function: OpenAiToolCallArgsFunction { arguments: &delta },
                        }],
                    },
                    None,
                    None,
                    None,
                ),
                GenerationEvent::Logprobs(tokens) => serialize_chat_chunk(
                    &request,
                    created,
                    OpenAiEmptyDelta {},
                    None,
                    None,
                    Some(OpenAiChatResin::GenerationLogprobs {
                        generation_logprobs: &tokens,
                    }),
                ),
                GenerationEvent::FirstToken | GenerationEvent::StopSequence(_) => continue,
                GenerationEvent::PromptLogprobs(tokens) => serialize_chat_chunk(
                    &request,
                    created,
                    OpenAiEmptyDelta {},
                    None,
                    None,
                    Some(OpenAiChatResin::PromptLogprobs {
                        prompt_logprobs: &tokens,
                    }),
                ),
                GenerationEvent::Finished { reason, input_tokens, cached_tokens, output_tokens, elapsed_ms, generation_elapsed_ms, time_to_first_token_ms } => {
                    terminated = true;
                    let tokens_per_second = if generation_elapsed_ms > 0.0 {
                        output_tokens as f64 * 1000.0 / generation_elapsed_ms
                    } else {
                        0.0
                    };
                    let finished = serialize_chat_chunk(
                        &request,
                        created,
                        OpenAiEmptyDelta {},
                        Some(reason.openai(has_tool_calls)),
                        None,
                        Some(OpenAiChatResin::Finished {
                            prompt_tokens: input_tokens,
                            cached_tokens,
                            completion_tokens: output_tokens,
                            elapsed_ms,
                            generation_elapsed_ms,
                            time_to_first_token_ms,
                            tokens_per_second,
                        }),
                    );
                    yield Ok(Event::default().data(finished));
                    if include_usage {
                        let usage_chunk = serialize_chat_usage_chunk(
                            &request,
                            created,
                            input_tokens,
                            cached_tokens,
                            output_tokens,
                        );
                        yield Ok(Event::default().data(usage_chunk));
                    }
                    break;
                }
                GenerationEvent::Error { message } => {
                    terminated = true;
                    errored = true;
                    yield Ok(Event::default().data(json_error(message, "server_error").to_string()));
                    break;
                }
            };
            yield Ok(Event::default().data(payload));
        }
        if !terminated {
            errored = true;
            yield Ok(Event::default().data(json_error("the inference stream ended before completion", "server_error").to_string()));
        }
        if !errored {
            yield Ok(Event::default().data("[DONE]"));
        }
    };
    Sse::new(output).keep_alive(KeepAlive::default())
}

#[derive(Serialize)]
struct OpenAiChatChunk<'a, D: Serialize> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [OpenAiChatChoice<'a, D>; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    resin: Option<OpenAiChatResin<'a>>,
}

#[derive(Serialize)]
struct OpenAiChatChoice<'a, D: Serialize> {
    index: u32,
    delta: D,
    finish_reason: Option<&'a str>,
    logprobs: Option<OpenAiChatLogprobs<'a>>,
}

#[derive(Serialize)]
struct OpenAiChatLogprobs<'a> {
    content: &'a [crate::GeneratedTokenLogprob],
    refusal: Option<()>,
}

#[derive(Serialize)]
struct OpenAiEmptyDelta {}

#[derive(Serialize)]
struct OpenAiRoleDelta {
    role: &'static str,
    content: &'static str,
}

#[derive(Serialize)]
struct OpenAiReasoningDelta<'a> {
    reasoning_content: &'a str,
}

#[derive(Serialize)]
struct OpenAiContentDelta<'a> {
    content: &'a str,
}

#[derive(Serialize)]
struct OpenAiToolCallStartDelta<'a> {
    tool_calls: [OpenAiToolCallStartItem<'a>; 1],
}

#[derive(Serialize)]
struct OpenAiToolCallStartItem<'a> {
    index: usize,
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolCallStartFunction<'a>,
}

#[derive(Serialize)]
struct OpenAiToolCallStartFunction<'a> {
    name: &'a str,
    arguments: &'static str,
}

#[derive(Serialize)]
struct OpenAiToolCallArgsDelta<'a> {
    tool_calls: [OpenAiToolCallArgsItem<'a>; 1],
}

#[derive(Serialize)]
struct OpenAiToolCallArgsItem<'a> {
    index: usize,
    function: OpenAiToolCallArgsFunction<'a>,
}

#[derive(Serialize)]
struct OpenAiToolCallArgsFunction<'a> {
    arguments: &'a str,
}

#[derive(Serialize)]
#[serde(untagged)]
enum OpenAiChatResin<'a> {
    GenerationLogprobs {
        generation_logprobs: &'a [crate::GeneratedTokenLogprob],
    },
    PromptLogprobs {
        prompt_logprobs: &'a [Option<crate::TokenLogprob>],
    },
    Finished {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        elapsed_ms: f64,
        generation_elapsed_ms: f64,
        time_to_first_token_ms: f64,
        tokens_per_second: f64,
    },
}

#[derive(Serialize)]
struct OpenAiChatUsageChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [(); 0],
    usage: OpenAiUsagePayload,
}

#[derive(Serialize)]
struct OpenAiUsagePayload {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: OpenAiPromptTokensDetails,
    completion_tokens_details: OpenAiCompletionTokensDetails,
}

#[derive(Serialize)]
struct OpenAiPromptTokensDetails {
    cached_tokens: usize,
}

#[derive(Serialize)]
struct OpenAiCompletionTokensDetails {
    reasoning_tokens: usize,
}

fn serialize_chat_chunk<D: Serialize>(
    request: &ResponseMetadata,
    created: u64,
    delta: D,
    finish_reason: Option<&str>,
    logprobs: Option<OpenAiChatLogprobs<'_>>,
    resin: Option<OpenAiChatResin<'_>>,
) -> String {
    let chunk = OpenAiChatChunk {
        id: &request.id,
        object: "chat.completion.chunk",
        created,
        model: &request.model,
        choices: [OpenAiChatChoice {
            index: 0,
            delta,
            finish_reason,
            logprobs,
        }],
        resin,
    };
    serde_json::to_string(&chunk).expect("typed OpenAI SSE chunk serialization cannot fail")
}

fn serialize_chat_usage_chunk(
    request: &ResponseMetadata,
    created: u64,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) -> String {
    let chunk = OpenAiChatUsageChunk {
        id: &request.id,
        object: "chat.completion.chunk",
        created,
        model: &request.model,
        choices: [],
        usage: OpenAiUsagePayload {
            prompt_tokens: input_tokens,
            completion_tokens: output_tokens,
            total_tokens: input_tokens + output_tokens,
            prompt_tokens_details: OpenAiPromptTokensDetails { cached_tokens },
            completion_tokens_details: OpenAiCompletionTokensDetails {
                reasoning_tokens: 0,
            },
        },
    };
    serde_json::to_string(&chunk).expect("typed OpenAI usage SSE chunk serialization cannot fail")
}

pub async fn responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ResponsesRequest>,
) -> RequestResult<Response> {
    let stream = body.stream;
    let request = responses_request(&state, &headers, body)?;
    let (metadata, receiver) = state.enqueue(request, "server_error")?;
    Ok(if stream {
        responses_stream(metadata, receiver).into_response()
    } else {
        responses_response(metadata, receiver).await
    })
}

pub async fn input_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut body): Json<ResponsesRequest>,
) -> RequestResult<Response> {
    body.max_output_tokens = None;
    let request = responses_request(&state, &headers, body)?;
    Ok(token_count_response(&state, request, true).await)
}

pub(crate) async fn token_count_response(
    state: &AppState,
    request: ConversationRequest,
    openai: bool,
) -> Response {
    let Some(counter) = &state.token_counter else {
        let body = if openai {
            json_error("token counting is unavailable", "server_error")
        } else {
            crate::protocol::anthropic_json_error("token counting is unavailable", "api_error")
        };
        return (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
    };
    let (result, receiver) = oneshot::channel();
    counter(request, result);
    match receiver.await {
        Ok(Ok(input_tokens)) => {
            let mut body = json!({"input_tokens": input_tokens});
            if openai {
                body["object"] = json!("response.input_tokens");
            }
            Json(body).into_response()
        }
        Ok(Err(message)) => {
            if openai {
                internal_error(message)
            } else {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(crate::protocol::anthropic_json_error(message, "api_error")),
                )
                    .into_response()
            }
        }
        Err(_) => {
            let msg = "token counting ended without a result".to_owned();
            if openai {
                internal_error(msg)
            } else {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(crate::protocol::anthropic_json_error(msg, "api_error")),
                )
                    .into_response()
            }
        }
    }
}

fn responses_request(
    state: &AppState,
    headers: &HeaderMap,
    mut body: ResponsesRequest,
) -> RequestResult<ConversationRequest> {
    let routed_dp_rank = routed_rank(state, headers, body.routed_dp_rank)?;
    validate_model(state, &body.model, "invalid_request_error")?;
    validate_sampling(body.temperature, body.top_p, body.top_k, body.seed)?;
    validate_logprobs(body.top_logprobs, state.max_top_logprobs)?;
    validate_stops(body.stop.as_ref())?;
    body.logprobs = Some(
        body.logprobs.unwrap_or(false)
            || body
                .include
                .iter()
                .any(|field| field == "message.output_text.logprobs"),
    );
    let mut messages = response_input_messages(body.input)?;
    if let Some(instructions) = body.instructions {
        messages.insert(0, json!({"role": "developer", "content": instructions}));
    }
    if messages.is_empty() {
        return Err(invalid_request("input must not be empty"));
    }
    let max_output_tokens = body.max_output_tokens;
    if max_output_tokens == Some(0) && !body.prompt_logprobs {
        return Err(invalid_request(
            "max_output_tokens must be positive unless prompt_logprobs is enabled",
        ));
    }
    let reasoning_effort = body
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.get("effort"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    body.extra.remove(FIRST_USER_PREFIX_BYTES_KEY);
    if let Some(reasoning) = body.reasoning.take() {
        body.extra.insert("reasoning".to_owned(), reasoning);
    }
    Ok(ConversationRequest {
        id: state.request_id("resp"),
        priority: request_priority(state, body.priority)?,
        model: body.model,
        messages,
        tools: function_tools(body.tools)?,
        max_output_tokens,
        temperature: body.temperature,
        top_p: body.top_p,
        top_k: body.top_k,
        seed: body.seed,
        logprobs: body.logprobs.unwrap_or(false) || body.top_logprobs.unwrap_or(0) > 0,
        top_logprobs: body.top_logprobs.unwrap_or(0),
        prompt_logprobs: body.prompt_logprobs,
        routed_dp_rank,
        stop: body.stop.map_or_else(Vec::new, OneOrManyStrings::into_vec),
        reasoning_effort,
        cache_salt: body.cache_salt,
        chat_template_kwargs: body.chat_template_kwargs,
        extra: body.extra,
    })
}

fn response_input_messages(input: Value) -> RequestResult<Vec<Value>> {
    match input {
        Value::String(text) => Ok(vec![json!({"role": "user", "content": text})]),
        Value::Array(items) => items
            .into_iter()
            .map(|item| {
                let item_type = item.get("type").and_then(Value::as_str);
                match item_type {
                    Some("function_call_output") => Ok(json!({
                        "role": "tool",
                        "tool_call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
                        "content": item.get("output").cloned().unwrap_or(Value::Null),
                    })),
                    Some("message") | None if item.get("role").is_some() => Ok(item),
                    _ => Err(invalid_request(
                        "Responses input currently supports message and function_call_output items",
                    )),
                }
            })
            .collect(),
        _ => Err(invalid_request(
            "input must be a string or an array of input items",
        )),
    }
}

async fn responses_response(
    request: ResponseMetadata,
    receiver: mpsc::Receiver<GenerationEvent>,
) -> Response {
    let accumulator = match ResponseAccumulator::collect(receiver).await {
        Ok(response) => response,
        Err(message) => return internal_error(message),
    };
    Json(response_object(&request, &accumulator)).into_response()
}

fn response_object(request: &ResponseMetadata, response: &ResponseAccumulator) -> Value {
    let (status, incomplete_details) = match response.reason {
        Some(FinishReason::Length) => ("incomplete", json!({"reason": "max_output_tokens"})),
        _ => ("completed", Value::Null),
    };
    let mut order = response.output_order.clone();
    if response.tool_calls.is_empty() && !order.contains(&ResponseOutput::Text) {
        order.push(ResponseOutput::Text);
    }
    let output = order.into_iter().map(|item| match item {
        ResponseOutput::Reasoning => json!({
            "id": format!("rs_{}", &request.id[5..]),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": response.reasoning}],
        }),
        ResponseOutput::Tool(index) => {
            let tool = &response.tool_calls[index];
            json!({
                "id": format!("fc_{}_{index}", &request.id[5..]),
                "type": "function_call",
                "status": "completed",
                "call_id": tool.id,
                "name": tool.name,
                "arguments": tool.arguments,
            })
        },
        ResponseOutput::Text => json!({
            "id": format!("msg_{}", &request.id[5..]),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": response.text, "annotations": [], "logprobs": response.content_logprobs}],
        }),
    }).collect::<Vec<_>>();
    json!({
        "id": request.id,
        "object": "response",
        "created_at": unix_seconds(),
        "status": status,
        "error": null,
        "incomplete_details": incomplete_details,
        "instructions": null,
        "max_output_tokens": request.max_output_tokens,
        "model": request.model,
        "output": output,
        "parallel_tool_calls": true,
        "previous_response_id": null,
        "reasoning": {"effort": request.reasoning_effort, "summary": "auto"},
        "store": false,
        "temperature": request.temperature,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": request.top_p,
        "truncation": "disabled",
        "usage": {
            "input_tokens": response.input_tokens,
            "input_tokens_details": {"cached_tokens": response.cached_tokens},
            "output_tokens": response.output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": response.input_tokens + response.output_tokens,
        },
        "metadata": {},
        "resin": raw_scores(request, response),
    })
}

fn responses_stream(
    request: ResponseMetadata,
    mut receiver: mpsc::Receiver<GenerationEvent>,
) -> Sse<impl futures_core::Stream<Item = Result<Event, Infallible>>> {
    let output = stream! {
        let mut terminated = false;
        let mut sequence = 0_u64;
        let mut accumulator = ResponseAccumulator::default();
        let mut text_open = false;
        let mut reasoning_open = false;
        let rs_item_id = format!("rs_{}", &request.id[5..]);
        let msg_item_id = format!("msg_{}", &request.id[5..]);
        let skeleton = json!({"id": request.id, "object": "response", "created_at": unix_seconds(), "status": "in_progress", "model": request.model, "output": []});
        yield Ok(Event::default().data(event_json("response.created", sequence, json!({"response": skeleton})).to_string())); sequence += 1;
        while let Some(event) = receiver.recv().await {
            accumulator.apply(&event);
            match event {
                GenerationEvent::Started { .. } => {
                    yield Ok(Event::default().data(event_json("response.in_progress", sequence, json!({"response": {"id": request.id, "status": "in_progress"}})).to_string())); sequence += 1;
                }
                GenerationEvent::ReasoningDelta(delta) => {
                    let output_index = accumulator.output_index(ResponseOutput::Reasoning);
                    if !reasoning_open {
                        reasoning_open = true;
                        yield Ok(Event::default().data(event_json("response.output_item.added", sequence, json!({"output_index": output_index, "item": {"id": rs_item_id, "type": "reasoning", "status": "in_progress", "summary": []}})).to_string())); sequence += 1;
                        yield Ok(Event::default().data(event_json("response.reasoning_summary_part.added", sequence, json!({"item_id": rs_item_id, "output_index": output_index, "summary_index": 0, "part": {"type": "summary_text", "text": ""}})).to_string())); sequence += 1;
                    }
                    let data = serde_json::to_string(&ResponsesReasoningDeltaEvent {
                        item_id: &rs_item_id,
                        output_index,
                        summary_index: 0,
                        delta: &delta,
                        kind: "response.reasoning_summary_text.delta",
                        sequence_number: sequence,
                    })
                    .expect("typed Responses reasoning delta serialization cannot fail");
                    yield Ok(Event::default().data(data)); sequence += 1;
                }
                GenerationEvent::TextDelta { delta, logprobs } => {
                    if !text_open {
                        text_open = true;
                        let output_index = accumulator.output_index(ResponseOutput::Text);
                        yield Ok(Event::default().data(event_json("response.output_item.added", sequence, json!({"output_index": output_index, "item": {"id": msg_item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}})).to_string())); sequence += 1;
                        yield Ok(Event::default().data(event_json("response.content_part.added", sequence, json!({"item_id": msg_item_id, "output_index": output_index, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": [], "logprobs": []}})).to_string())); sequence += 1;
                    }
                    let output_index = accumulator.output_index(ResponseOutput::Text);
                    let data = serde_json::to_string(&ResponsesTextDeltaEvent {
                        item_id: &msg_item_id,
                        output_index,
                        content_index: 0,
                        delta: &delta,
                        logprobs: &logprobs,
                        kind: "response.output_text.delta",
                        sequence_number: sequence,
                    })
                    .expect("typed Responses text delta serialization cannot fail");
                    yield Ok(Event::default().data(data)); sequence += 1;
                }
                GenerationEvent::ToolCallStart { index, id, name } => {
                    let output_index = accumulator.output_index(ResponseOutput::Tool(index));
                    yield Ok(Event::default().data(event_json("response.output_item.added", sequence, json!({"output_index": output_index, "item": {"id": format!("fc_{}_{index}", &request.id[5..]), "type": "function_call", "status": "in_progress", "call_id": id, "name": name, "arguments": ""}})).to_string())); sequence += 1;
                }
                GenerationEvent::ToolCallArgumentsDelta { index, delta } => {
                    let output_index = accumulator.output_index(ResponseOutput::Tool(index));
                    let item_id = format!("fc_{}_{index}", &request.id[5..]);
                    let data = serde_json::to_string(&ResponsesToolArgsDeltaEvent {
                        item_id: &item_id,
                        output_index,
                        delta: &delta,
                        kind: "response.function_call_arguments.delta",
                        sequence_number: sequence,
                    })
                    .expect("typed Responses tool args delta serialization cannot fail");
                    yield Ok(Event::default().data(data)); sequence += 1;
                }
                GenerationEvent::Logprobs(tokens) => {
                    yield Ok(Event::default().data(event_json("resin.generation_logprobs.delta", sequence, json!({"logprobs": tokens})).to_string())); sequence += 1;
                }
                GenerationEvent::FirstToken | GenerationEvent::StopSequence(_) => continue,
                GenerationEvent::PromptLogprobs(tokens) => {
                    yield Ok(Event::default().data(event_json("resin.prompt_logprobs", sequence, json!({"logprobs": tokens})).to_string())); sequence += 1;
                }
                GenerationEvent::Finished { reason, .. } => {
                    terminated = true;
                    if reasoning_open {
                        let output_index = accumulator.output_index(ResponseOutput::Reasoning);
                        let id = format!("rs_{}", &request.id[5..]);
                        yield Ok(Event::default().data(event_json("response.reasoning_summary_text.done", sequence, json!({"item_id": id, "output_index": output_index, "summary_index": 0, "text": accumulator.reasoning})).to_string())); sequence += 1;
                        yield Ok(Event::default().data(event_json("response.reasoning_summary_part.done", sequence, json!({"item_id": id, "output_index": output_index, "summary_index": 0, "part": {"type": "summary_text", "text": accumulator.reasoning}})).to_string())); sequence += 1;
                        yield Ok(Event::default().data(event_json("response.output_item.done", sequence, json!({"output_index": output_index, "item": {"id": id, "type": "reasoning", "status": "completed", "summary": [{"type": "summary_text", "text": accumulator.reasoning}]}})).to_string())); sequence += 1;
                    }
                    for index in accumulator.output_order.iter().filter_map(|item| match item { ResponseOutput::Tool(index) => Some(*index), _ => None }) {
                        let tool = &accumulator.tool_calls[index];
                        let output_index = accumulator.output_index(ResponseOutput::Tool(index));
                        let item_id = format!("fc_{}_{index}", &request.id[5..]);
                        yield Ok(Event::default().data(event_json("response.function_call_arguments.done", sequence, json!({"item_id": item_id, "output_index": output_index, "arguments": tool.arguments})).to_string())); sequence += 1;
                        yield Ok(Event::default().data(event_json("response.output_item.done", sequence, json!({"output_index": output_index, "item": {"id": item_id, "type": "function_call", "status": "completed", "call_id": tool.id, "name": tool.name, "arguments": tool.arguments}})).to_string())); sequence += 1;
                    }
                    if text_open {
                        let output_index = accumulator.output_index(ResponseOutput::Text);
                        let id = format!("msg_{}", &request.id[5..]);
                        yield Ok(Event::default().data(event_json("response.output_text.done", sequence, json!({"item_id": id, "output_index": output_index, "content_index": 0, "text": accumulator.text, "logprobs": accumulator.content_logprobs})).to_string())); sequence += 1;
                        yield Ok(Event::default().data(event_json("response.content_part.done", sequence, json!({"item_id": id, "output_index": output_index, "content_index": 0, "part": {"type": "output_text", "text": accumulator.text, "annotations": [], "logprobs": accumulator.content_logprobs}})).to_string())); sequence += 1;
                        yield Ok(Event::default().data(event_json("response.output_item.done", sequence, json!({"output_index": output_index, "item": {"id": id, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": accumulator.text, "annotations": [], "logprobs": accumulator.content_logprobs}]}})).to_string())); sequence += 1;
                    }
                    let event_type = match reason {
                        FinishReason::Stop => "response.completed",
                        FinishReason::Length => "response.incomplete",
                    };
                    yield Ok(Event::default().data(event_json(event_type, sequence, json!({"response": response_object(&request, &accumulator)})).to_string()));
                    break;
                }
                GenerationEvent::Error { message } => {
                    terminated = true;
                    yield Ok(Event::default().data(event_json("error", sequence, json_error(message, "server_error")).to_string()));
                    break;
                }
            }
        }
        if !terminated {
            yield Ok(Event::default().data(event_json("error", sequence, json_error("the inference stream ended before completion", "server_error")).to_string()));
        }
    };
    Sse::new(output).keep_alive(KeepAlive::default())
}

#[derive(Serialize)]
struct ResponsesReasoningDeltaEvent<'a> {
    item_id: &'a str,
    output_index: usize,
    summary_index: u32,
    delta: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
}

#[derive(Serialize)]
struct ResponsesTextDeltaEvent<'a> {
    item_id: &'a str,
    output_index: usize,
    content_index: u32,
    delta: &'a str,
    logprobs: &'a [crate::GeneratedTokenLogprob],
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
}

#[derive(Serialize)]
struct ResponsesToolArgsDeltaEvent<'a> {
    item_id: &'a str,
    output_index: usize,
    delta: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
}

fn event_json(event_type: &str, sequence_number: u64, fields: Value) -> Value {
    let mut value = fields;
    value["type"] = json!(event_type);
    value["sequence_number"] = json!(sequence_number);
    value
}

fn function_tools(tools: Vec<Value>) -> RequestResult<Vec<Value>> {
    tools
        .into_iter()
        .map(|tool| match tool.get("type").and_then(Value::as_str) {
            None => Ok(tool),
            Some("function") => Ok(tool.get("function").cloned().unwrap_or(tool)),
            Some(tool_type) => Err(invalid_request(format!(
                "tool type {tool_type:?} is not supported by a local Resin model"
            ))),
        })
        .collect()
}

pub(crate) fn validate_model(state: &AppState, model: &str, kind: &str) -> RequestResult<()> {
    if !state.serves_model(model) {
        return Err(request_error(
            StatusCode::NOT_FOUND,
            format!("model {model:?} is not served; expected {:?}", state.model),
            kind,
        ));
    }
    Ok(())
}

pub(crate) fn request_priority(
    state: &AppState,
    priority: Option<i32>,
) -> RequestResult<Option<i32>> {
    if priority.is_some() && !state.enable_priority_scheduling {
        return Err(invalid_request(
            "priority requires HttpServer(enable_priority_scheduling=True)",
        ));
    }
    Ok(priority)
}

pub(crate) fn validate_sampling(
    temperature: f64,
    top_p: f64,
    top_k: Option<u32>,
    seed: Option<i64>,
) -> RequestResult<()> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(invalid_request(
            "temperature must be finite and non-negative",
        ));
    }
    if !top_p.is_finite() || !(0.0 < top_p && top_p <= 1.0) {
        return Err(invalid_request("top_p must be finite and in (0, 1]"));
    }
    if top_k == Some(0) {
        return Err(invalid_request("top_k must be positive"));
    }
    if seed.is_some_and(|seed| seed < 0) {
        return Err(invalid_request("seed must be non-negative"));
    }
    Ok(())
}

pub(crate) fn invalid_request(message: impl Into<String>) -> RequestError {
    request_error(StatusCode::BAD_REQUEST, message, "invalid_request_error")
}

fn internal_error(message: impl Into<String>) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json_error(message, "server_error")),
    )
        .into_response()
}

fn usage(input_tokens: usize, cached_tokens: usize, output_tokens: usize) -> Value {
    json!({
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": 0},
    })
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn validate_logprobs(top_logprobs: Option<u32>, maximum: u32) -> RequestResult<()> {
    if top_logprobs.is_some_and(|count| count > maximum) {
        return Err(invalid_request(format!(
            "top_logprobs must be between 0 and {maximum}"
        )));
    }
    Ok(())
}

pub(crate) fn routed_rank(
    state: &AppState,
    headers: &HeaderMap,
    body: Option<Value>,
) -> RequestResult<Option<usize>> {
    let rank = match headers.get("resin-routed-dp-rank") {
        Some(value) => Some(
            value
                .to_str()
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .ok_or_else(|| {
                    invalid_request("resin-routed-dp-rank must be a nonnegative integer")
                })?,
        ),
        None => body
            .map(|rank| {
                rank.as_u64()
                    .and_then(|rank| usize::try_from(rank).ok())
                    .ok_or_else(|| invalid_request("routed_dp_rank must be a nonnegative integer"))
            })
            .transpose()?,
    };
    if rank.is_some_and(|rank| rank >= state.routed_dp_size) {
        return Err(invalid_request(format!(
            "routed_dp_rank must be less than {}",
            state.routed_dp_size
        )));
    }
    Ok(rank)
}

fn chat_logprobs(request: &ResponseMetadata, tokens: &[crate::GeneratedTokenLogprob]) -> Value {
    if request.logprobs {
        json!({"content": tokens, "refusal": null})
    } else {
        Value::Null
    }
}

fn raw_scores(request: &ResponseMetadata, response: &ResponseAccumulator) -> Value {
    let mut scores = json!({});
    if request.logprobs {
        scores["generation_logprobs"] = json!(response.logprobs);
    }
    if request.prompt_logprobs {
        scores["prompt_logprobs"] = json!(response.prompt_logprobs);
    }
    scores
}

fn validate_stops(stops: Option<&OneOrManyStrings>) -> RequestResult<()> {
    let empty = match stops {
        Some(OneOrManyStrings::One(stop)) => stop.is_empty(),
        Some(OneOrManyStrings::Many(stops)) => stops.iter().any(String::is_empty),
        None => false,
    };
    if empty {
        Err(invalid_request("stop sequences must not be empty"))
    } else {
        Ok(())
    }
}
