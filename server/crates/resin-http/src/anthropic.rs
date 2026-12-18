use std::{collections::BTreeMap, convert::Infallible};

use async_stream::stream;
use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::openai::{
    invalid_request, request_priority, routed_rank, token_count_response, validate_model,
    validate_sampling,
};
use crate::protocol::{
    ConversationRequest, FIRST_USER_PREFIX_BYTES_KEY, GenerationEvent, ResponseAccumulator,
    anthropic_json_error, first_user_array_prefix_bytes,
};
use crate::{AppState, RequestError, RequestResult, ResponseMetadata, media_passthrough};

fn to_anthropic_error((status, Json(mut body)): RequestError) -> RequestError {
    if let Some(obj) = body.as_object_mut() {
        obj.entry("type".to_owned())
            .or_insert_with(|| Value::String("error".to_owned()));
    }
    (status, Json(body))
}

fn anthropic_invalid_request(message: impl Into<String>) -> RequestError {
    to_anthropic_error(invalid_request(message))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ThinkingSignatureHasher {
    state: u64,
}

impl ThinkingSignatureHasher {
    fn new(request_id: &str, block_index: usize) -> Self {
        let mut h = Self {
            state: 0xcbf2_9ce4_8422_2325,
        };
        h.update(request_id.as_bytes());
        h.state ^= (block_index as u64).wrapping_add(1);
        h.state = h.state.wrapping_mul(0x0000_0100_0000_01b3);
        h
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn finish(self) -> String {
        let mut x = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        format!("banz_sig_v1_{x:016x}")
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenBlock {
    None,
    Thinking {
        wire_index: usize,
        hasher: ThinkingSignatureHasher,
    },
    Text {
        wire_index: usize,
    },
    Tool {
        wire_index: usize,
    },
}

fn append_note(text: &mut String, note: &str) {
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str(note);
}

fn format_media_placeholder(kind: &str, block: &Value) -> String {
    let media_type = block
        .get("source")
        .and_then(|s| s.get("media_type"))
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty());
    match media_type {
        Some(mt) => format!("[{kind} ({mt}) omitted: active backend is text-only]"),
        None => format!("[{kind} omitted: active backend is text-only]"),
    }
}

fn append_document_block(text: &mut String, block: &Value) {
    if let Some(source) = block.get("source")
        && source.get("type").and_then(Value::as_str) == Some("text")
        && let Some(data) = source.get("data").and_then(Value::as_str)
    {
        append_note(text, data);
        return;
    }
    let note = format_media_placeholder("document", block);
    append_note(text, &note);
}

#[derive(Debug, Deserialize)]
pub(crate) struct MessagesRequest {
    model: String,
    priority: Option<i32>,
    routed_dp_rank: Option<Value>,
    messages: Vec<Value>,
    system: Option<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    max_tokens: Option<usize>,
    #[serde(default = "default_temperature")]
    temperature: f64,
    #[serde(default = "default_top_p")]
    top_p: f64,
    top_k: Option<u32>,
    seed: Option<i64>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    thinking: Option<Value>,
    #[serde(default)]
    stream: bool,
    cache_salt: Option<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

const fn default_temperature() -> f64 {
    1.0
}

const fn default_top_p() -> f64 {
    1.0
}

pub async fn messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<MessagesRequest>,
) -> RequestResult<Response> {
    let stream = body.stream;
    let mut request = conversation_request(&state, &headers, body).map_err(to_anthropic_error)?;
    state.pass_images(&mut request.messages).await.map_err(to_anthropic_error)?;
    let slot = match state.admit_context(&request, false).await {
        Ok(slot) => slot,
        Err(refused) => return Ok(refused),
    };
    let (metadata, receiver) = state
        .enqueue_with_slot(request, "api_error", slot)
        .map_err(to_anthropic_error)?;
    Ok(if stream {
        messages_stream(metadata, receiver).into_response()
    } else {
        messages_response(metadata, receiver).await
    })
}

pub async fn count_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut body): Json<MessagesRequest>,
) -> RequestResult<Response> {
    // The count endpoint has no generation budget. Reuse the Messages prompt
    // normalization without requiring the generation-only max_tokens field.
    body.max_tokens = Some(1);
    let request = conversation_request(&state, &headers, body).map_err(to_anthropic_error)?;
    Ok(token_count_response(&state, request, false).await)
}

fn conversation_request(
    state: &AppState,
    headers: &HeaderMap,
    mut body: MessagesRequest,
) -> RequestResult<ConversationRequest> {
    let routed_dp_rank = routed_rank(state, headers, body.routed_dp_rank)?;
    validate_model(state, &body.model, "not_found_error")?;
    if body.messages.is_empty() {
        return Err(invalid_request("messages must not be empty"));
    }
    let max_tokens = body
        .max_tokens
        .ok_or_else(|| invalid_request("max_tokens is required"))?;
    if max_tokens == 0 {
        return Err(invalid_request("max_tokens must be positive"));
    }
    validate_sampling(body.temperature, body.top_p, body.top_k, body.seed)?;
    if body.stop_sequences.iter().any(String::is_empty) {
        return Err(invalid_request("stop sequences must not be empty"));
    }
    body.extra.remove(FIRST_USER_PREFIX_BYTES_KEY);
    let mut messages = Vec::new();
    if let Some(system) = body.system {
        messages.push(json!({"role": "system", "content": content_text(&system)?}));
    }
    let mut recorded_first_user_prefix = false;
    for message in body.messages {
        if !recorded_first_user_prefix
            && message.get("role").and_then(Value::as_str) == Some("user")
        {
            recorded_first_user_prefix = true;
            if let Some(blocks) = message.get("content").and_then(Value::as_array)
                && let Some(prefix_bytes) = first_user_array_prefix_bytes(blocks)
            {
                body.extra
                    .insert(FIRST_USER_PREFIX_BYTES_KEY.to_owned(), json!(prefix_bytes));
            }
        }
        messages.extend(normalize_message(message, state.image_passthrough)?);
    }
    let tools = body
        .tools
        .into_iter()
        .map(|tool| {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                return Err(anthropic_invalid_request("every tool must have a name"));
            };
            let mut normalized = json!({
                "name": name,
                "description": tool.get("description").and_then(Value::as_str).unwrap_or(""),
                "parameters": tool.get("input_schema").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            });
            if let Some(strict) = tool.get("strict").and_then(Value::as_bool) {
                normalized["strict"] = json!(strict);
            }
            Ok(normalized)
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(thinking) = body.thinking.take() {
        body.extra.insert("thinking".to_owned(), thinking);
    }
    Ok(ConversationRequest {
        id: state.request_id("msg"),
        priority: request_priority(state, body.priority)?,
        model: body.model,
        messages,
        tools,
        max_output_tokens: Some(max_tokens),
        temperature: body.temperature,
        top_p: body.top_p,
        top_k: body.top_k,
        seed: body.seed,
        logprobs: false,
        top_logprobs: 0,
        prompt_logprobs: false,
        routed_dp_rank,
        stop: body.stop_sequences,
        reasoning_effort: None,
        chat_template_kwargs: None,
        cache_salt: body.cache_salt,
        extra: body.extra,
    })
}

fn normalize_message(message: Value, images: bool) -> RequestResult<Vec<Value>> {
    let Some(role) = message.get("role").and_then(Value::as_str) else {
        return Err(anthropic_invalid_request("every message must have a role"));
    };
    let content = message.get("content").cloned().unwrap_or(Value::Null);
    let Value::Array(blocks) = content else {
        return Ok(vec![json!({"role": role, "content": content})]);
    };
    if role == "assistant" {
        return normalize_assistant_blocks(blocks);
    }
    normalize_user_blocks(role, blocks, images)
}

fn normalize_assistant_blocks(blocks: Vec<Value>) -> RequestResult<Vec<Value>> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                text.push_str(block.get("text").and_then(Value::as_str).unwrap_or(""))
            }
            Some("thinking") => {
                reasoning.push_str(block.get("thinking").and_then(Value::as_str).unwrap_or(""))
            }
            Some("redacted_thinking") => {
                // Accept opaque Anthropic redacted_thinking blocks in multi-turn history
                // without returning HTTP 400.
            }
            Some("tool_use") => tool_calls.push(json!({
                "id": block.get("id").cloned().unwrap_or(Value::Null),
                "type": "function",
                "function": {
                    "name": block.get("name").cloned().unwrap_or(Value::Null),
                    "arguments": block.get("input").cloned().unwrap_or_else(|| json!({})),
                }
            })),
            Some(block_type) => {
                return Err(anthropic_invalid_request(format!(
                    "assistant content block {block_type:?} is not supported"
                )));
            }
            None => {
                return Err(anthropic_invalid_request(
                    "every content block must have a type",
                ));
            }
        }
    }
    let mut normalized = json!({"role": "assistant", "content": text});
    if !reasoning.is_empty() {
        normalized["reasoning_content"] = json!(reasoning);
    }
    if !tool_calls.is_empty() {
        normalized["tool_calls"] = json!(tool_calls);
    }
    Ok(vec![normalized])
}

/// One user turn: plain text, or ordered text and `image_url` parts once an image passes through.
#[derive(Default)]
struct UserTurn {
    text: String,
    parts: Vec<Value>,
}

impl UserTurn {
    fn flush_text(&mut self) {
        if !self.text.is_empty() {
            self.parts.push(json!({"type": "text", "text": std::mem::take(&mut self.text)}));
        }
    }

    fn push_image(&mut self, part: Value) {
        self.flush_text();
        self.parts.push(part);
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty() && self.parts.is_empty()
    }

    fn take_content(&mut self) -> Value {
        if self.parts.is_empty() {
            return Value::String(std::mem::take(&mut self.text));
        }
        self.flush_text();
        Value::Array(std::mem::take(&mut self.parts))
    }
}

fn tool_result_message(block: &Value) -> RequestResult<Value> {
    let is_error = block.get("is_error").and_then(Value::as_bool) == Some(true);
    let mut result_text = content_text(block.get("content").unwrap_or(&Value::Null))?;
    if is_error {
        if result_text.is_empty() {
            result_text = "[tool_error]".to_owned();
        } else if !result_text.starts_with("[tool_error]") {
            result_text = format!("[tool_error]\n{result_text}");
        }
    }
    let mut tool_msg = json!({
        "role": "tool",
        "tool_call_id": block.get("tool_use_id").cloned().unwrap_or(Value::Null),
        "content": result_text,
    });
    if is_error {
        tool_msg["is_error"] = json!(true);
    }
    Ok(tool_msg)
}

fn normalize_user_blocks(role: &str, blocks: Vec<Value>, images: bool) -> RequestResult<Vec<Value>> {
    let mut normalized = Vec::new();
    let mut turn = UserTurn::default();
    let mut saw_text_like_block = false;
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                saw_text_like_block = true;
                turn.text.push_str(block.get("text").and_then(Value::as_str).unwrap_or(""));
            }
            Some("image") if images => {
                saw_text_like_block = true;
                turn.push_image(media_passthrough::image_part(&block).map_err(anthropic_invalid_request)?);
            }
            Some("image") => {
                saw_text_like_block = true;
                let note = format_media_placeholder("image", &block);
                append_note(&mut turn.text, &note);
            }
            Some("document") => {
                saw_text_like_block = true;
                append_document_block(&mut turn.text, &block);
            }
            Some("tool_result") => {
                if !turn.is_empty() {
                    normalized.push(json!({"role": role, "content": turn.take_content()}));
                    saw_text_like_block = false;
                }
                normalized.push(tool_result_message(&block)?);
            }
            Some(block_type) => {
                return Err(anthropic_invalid_request(format!(
                    "user content block {block_type:?} is not supported"
                )));
            }
            None => {
                return Err(anthropic_invalid_request(
                    "every content block must have a type",
                ));
            }
        }
    }
    if !turn.is_empty() || (saw_text_like_block && normalized.is_empty()) {
        normalized.push(json!({"role": role, "content": turn.take_content()}));
    }
    Ok(normalized)
}

fn content_text(content: &Value) -> RequestResult<String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => {
            let mut text = String::new();
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        text.push_str(block.get("text").and_then(Value::as_str).unwrap_or(""));
                    }
                    Some("image") => {
                        let note = format_media_placeholder("image", block);
                        append_note(&mut text, &note);
                    }
                    Some("document") => {
                        append_document_block(&mut text, block);
                    }
                    Some("tool_reference") => {
                        if let Some(name) = block.get("tool_name").or_else(|| block.get("name")).and_then(Value::as_str) {
                            append_note(&mut text, &format!("[tool_reference: {name}]"));
                        }
                    }
                    Some(other) => {
                        return Err(anthropic_invalid_request(format!(
                            "content block {other:?} is not supported here"
                        )));
                    }
                    None => {
                        return Err(anthropic_invalid_request(
                            "every content block must have a type",
                        ));
                    }
                }
            }
            Ok(text)
        }
        _ => Err(anthropic_invalid_request(
            "content must be text or an array of content blocks",
        )),
    }
}

async fn messages_response(
    request: ResponseMetadata,
    receiver: mpsc::Receiver<GenerationEvent>,
) -> Response {
    let response = match ResponseAccumulator::collect(receiver).await {
        Ok(response) => response,
        Err(message) => {
            return (
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                Json(anthropic_json_error(message, "api_error")),
            )
                .into_response();
        }
    };
    let reason = response.reason.expect("collector requires completion");
    let mut content = Vec::new();
    if !response.reasoning.is_empty() {
        let mut hasher = ThinkingSignatureHasher::new(&request.id, 0);
        hasher.update(response.reasoning.as_bytes());
        content.push(json!({
            "type": "thinking",
            "thinking": response.reasoning,
            "signature": hasher.finish(),
        }));
    }
    let mut valid_tools = Vec::new();
    for tool in &response.tool_calls {
        match serde_json::from_str::<Value>(&tool.arguments) {
            Ok(input) if input.is_object() => {
                valid_tools.push(json!({"type": "tool_use", "id": tool.id, "name": tool.name, "input": input}));
            }
            Ok(input) if reason != crate::protocol::FinishReason::Length => {
                valid_tools.push(json!({"type": "tool_use", "id": tool.id, "name": tool.name, "input": input}));
            }
            Err(_) if reason != crate::protocol::FinishReason::Length => {
                valid_tools.push(json!({"type": "tool_use", "id": tool.id, "name": tool.name, "input": {"raw": tool.arguments}}));
            }
            _ => {
                // Drop truncated/invalid partial tool calls when generation ended due to max_tokens (P1-3).
            }
        }
    }
    if !response.text.is_empty() || valid_tools.is_empty() {
        content.push(json!({"type": "text", "text": response.text}));
    }
    let has_valid_tools = !valid_tools.is_empty();
    content.extend(valid_tools);
    // Anthropic's usage.input_tokens excludes cache_read_input_tokens (P2-1).
    let uncached_input = response.input_tokens.saturating_sub(response.cached_tokens);
    Json(json!({
        "id": request.id,
        "type": "message",
        "role": "assistant",
        "model": request.model,
        "content": content,
        "stop_reason": if response.stop_sequence.is_some() { "stop_sequence" } else { reason.anthropic(has_valid_tools) },
        "stop_sequence": response.stop_sequence,
        "usage": {
            "input_tokens": uncached_input,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": response.cached_tokens,
            "output_tokens": response.output_tokens,
        },
    }))
    .into_response()
}

fn messages_stream(
    request: ResponseMetadata,
    mut receiver: mpsc::Receiver<GenerationEvent>,
) -> Sse<impl futures_core::Stream<Item = Result<Event, Infallible>>> {
    let output = stream! {
        let mut terminated = false;
        let mut stop_sequence: Option<String> = None;
        let mut input_tokens = 0_usize;
        let mut next_block_index = 0_usize;
        let mut open = OpenBlock::None;
        let mut tool_wire_map = BTreeMap::<usize, usize>::new();
        let mut has_tool_calls = false;
        while let Some(event) = receiver.recv().await {
            match event {
                GenerationEvent::Started {
                    input_tokens: count,
                    cached_tokens: start_cached,
                } => {
                    input_tokens = count;
                    // Anthropic's usage.input_tokens excludes cache_read_input_tokens (P2-1 / NIT 3).
                    let uncached_start = count.saturating_sub(start_cached);
                    yield named_event("message_start", &AnthropicMessageStartEvent {
                        kind: "message_start",
                        message: AnthropicMessageStartBody {
                            id: &request.id,
                            kind: "message",
                            role: "assistant",
                            model: &request.model,
                            content: [],
                            stop_reason: None,
                            stop_sequence: None,
                            usage: AnthropicUsage {
                                input_tokens: uncached_start,
                                cache_creation_input_tokens: 0,
                                cache_read_input_tokens: start_cached,
                                output_tokens: 0,
                            },
                        },
                    });
                }
                GenerationEvent::ReasoningDelta(delta) => {
                    if !matches!(open, OpenBlock::Thinking { .. }) {
                        match open {
                            OpenBlock::Text { wire_index } | OpenBlock::Tool { wire_index, .. } => {
                                yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                    kind: "content_block_stop",
                                    index: wire_index,
                                });
                            }
                            OpenBlock::Thinking { .. } | OpenBlock::None => {}
                        }
                        let wire_index = next_block_index;
                        next_block_index += 1;
                        let hasher = ThinkingSignatureHasher::new(&request.id, wire_index);
                        open = OpenBlock::Thinking { wire_index, hasher };
                        yield named_event("content_block_start", &AnthropicContentBlockStartEvent {
                            kind: "content_block_start",
                            index: wire_index,
                            content_block: AnthropicThinkingBlockStart {
                                kind: "thinking",
                                thinking: "",
                                signature: "",
                            },
                        });
                    }
                    if let OpenBlock::Thinking { wire_index, ref mut hasher } = open {
                        hasher.update(delta.as_bytes());
                        yield named_event("content_block_delta", &AnthropicContentBlockDeltaEvent {
                            kind: "content_block_delta",
                            index: wire_index,
                            delta: AnthropicThinkingDelta {
                                kind: "thinking_delta",
                                thinking: &delta,
                            },
                        });
                    }
                }
                GenerationEvent::TextDelta { delta, .. } => {
                    if !matches!(open, OpenBlock::Text { .. }) {
                        match open {
                            OpenBlock::Thinking { wire_index, hasher } => {
                                let signature = hasher.finish();
                                yield named_event("content_block_delta", &AnthropicContentBlockDeltaEvent {
                                    kind: "content_block_delta",
                                    index: wire_index,
                                    delta: AnthropicSignatureDelta {
                                        kind: "signature_delta",
                                        signature: &signature,
                                    },
                                });
                                yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                    kind: "content_block_stop",
                                    index: wire_index,
                                });
                            }
                            OpenBlock::Tool { wire_index, .. } => {
                                yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                    kind: "content_block_stop",
                                    index: wire_index,
                                });
                            }
                            OpenBlock::Text { .. } | OpenBlock::None => {}
                        }
                        let wire_index = next_block_index;
                        next_block_index += 1;
                        open = OpenBlock::Text { wire_index };
                        yield named_event("content_block_start", &AnthropicContentBlockStartEvent {
                            kind: "content_block_start",
                            index: wire_index,
                            content_block: AnthropicTextBlockStart {
                                kind: "text",
                                text: "",
                            },
                        });
                    }
                    if let OpenBlock::Text { wire_index } = open {
                        yield named_event("content_block_delta", &AnthropicContentBlockDeltaEvent {
                            kind: "content_block_delta",
                            index: wire_index,
                            delta: AnthropicTextDelta {
                                kind: "text_delta",
                                text: &delta,
                            },
                        });
                    }
                }
                GenerationEvent::ToolCallStart { index, id, name } => {
                    has_tool_calls = true;
                    match open {
                        OpenBlock::Thinking { wire_index, hasher } => {
                            let signature = hasher.finish();
                            yield named_event("content_block_delta", &AnthropicContentBlockDeltaEvent {
                                kind: "content_block_delta",
                                index: wire_index,
                                delta: AnthropicSignatureDelta {
                                    kind: "signature_delta",
                                    signature: &signature,
                                },
                            });
                            yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                kind: "content_block_stop",
                                index: wire_index,
                            });
                        }
                        OpenBlock::Text { wire_index } | OpenBlock::Tool { wire_index, .. } => {
                            yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                kind: "content_block_stop",
                                index: wire_index,
                            });
                        }
                        OpenBlock::None => {}
                    }
                    let wire_index = next_block_index;
                    next_block_index += 1;
                    tool_wire_map.insert(index, wire_index);
                    open = OpenBlock::Tool { wire_index };
                    yield named_event("content_block_start", &AnthropicContentBlockStartEvent {
                        kind: "content_block_start",
                        index: wire_index,
                        content_block: AnthropicToolUseBlockStart {
                            kind: "tool_use",
                            id: &id,
                            name: &name,
                            input: AnthropicEmptyObject {},
                        },
                    });
                }
                GenerationEvent::ToolCallArgumentsDelta { index, delta } => {
                    let wire_index = if let Some(&w) = tool_wire_map.get(&index) {
                        // Drop late deltas for a tool block that was already closed by content_block_stop (P2-13).
                        if !matches!(open, OpenBlock::Tool { wire_index } if wire_index == w) {
                            continue;
                        }
                        w
                    } else {
                        // Orphan arguments delta before ToolCallStart: allocate a valid wire block.
                        has_tool_calls = true;
                        match open {
                            OpenBlock::Thinking { wire_index, hasher } => {
                                let signature = hasher.finish();
                                yield named_event("content_block_delta", &AnthropicContentBlockDeltaEvent {
                                    kind: "content_block_delta",
                                    index: wire_index,
                                    delta: AnthropicSignatureDelta {
                                        kind: "signature_delta",
                                        signature: &signature,
                                    },
                                });
                                yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                    kind: "content_block_stop",
                                    index: wire_index,
                                });
                            }
                            OpenBlock::Text { wire_index } | OpenBlock::Tool { wire_index, .. } => {
                                yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                    kind: "content_block_stop",
                                    index: wire_index,
                                });
                            }
                            OpenBlock::None => {}
                        }
                        let w = next_block_index;
                        next_block_index += 1;
                        tool_wire_map.insert(index, w);
                        open = OpenBlock::Tool { wire_index: w };
                        let synth_id = format!("{}_tool_{}", request.id, index);
                        yield named_event("content_block_start", &AnthropicContentBlockStartEvent {
                            kind: "content_block_start",
                            index: w,
                            content_block: AnthropicToolUseBlockStart {
                                kind: "tool_use",
                                id: &synth_id,
                                name: "function",
                                input: AnthropicEmptyObject {},
                            },
                        });
                        w
                    };
                    yield named_event("content_block_delta", &AnthropicContentBlockDeltaEvent {
                        kind: "content_block_delta",
                        index: wire_index,
                        delta: AnthropicInputJsonDelta {
                            kind: "input_json_delta",
                            partial_json: &delta,
                        },
                    });
                }
                GenerationEvent::FirstToken | GenerationEvent::Logprobs(_) | GenerationEvent::PromptLogprobs(_) => {}
                GenerationEvent::StopSequence(sequence) => { stop_sequence = Some(sequence); }
                GenerationEvent::Finished { reason, input_tokens: fin_input, cached_tokens, output_tokens, .. } => {
                    terminated = true;
                    match open {
                        OpenBlock::Thinking { wire_index, hasher } => {
                            let signature = hasher.finish();
                            yield named_event("content_block_delta", &AnthropicContentBlockDeltaEvent {
                                kind: "content_block_delta",
                                index: wire_index,
                                delta: AnthropicSignatureDelta {
                                    kind: "signature_delta",
                                    signature: &signature,
                                },
                            });
                            yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                kind: "content_block_stop",
                                index: wire_index,
                            });
                        }
                        OpenBlock::Text { wire_index } | OpenBlock::Tool { wire_index, .. } => {
                            yield named_event("content_block_stop", &AnthropicContentBlockStopEvent {
                                kind: "content_block_stop",
                                index: wire_index,
                            });
                        }
                        OpenBlock::None => {}
                    }
                    let final_input = if fin_input > 0 { fin_input } else { input_tokens };
                    // Anthropic's usage.input_tokens excludes cache_read_input_tokens (P2-1).
                    let uncached_input = final_input.saturating_sub(cached_tokens);
                    yield named_event("message_delta", &AnthropicMessageDeltaEvent {
                        kind: "message_delta",
                        delta: AnthropicMessageDeltaBody {
                            stop_reason: if stop_sequence.is_some() {
                                "stop_sequence"
                            } else {
                                reason.anthropic(has_tool_calls)
                            },
                            stop_sequence: stop_sequence.as_deref(),
                        },
                        usage: AnthropicUsage {
                            input_tokens: uncached_input,
                            cache_creation_input_tokens: 0,
                            cache_read_input_tokens: cached_tokens,
                            output_tokens,
                        },
                    });
                    yield named_event("message_stop", &AnthropicMessageStopEvent {
                        kind: "message_stop",
                    });
                    break;
                }
                GenerationEvent::Error { message } => {
                    terminated = true;
                    yield named_event("error", &anthropic_json_error(message, "api_error"));
                    break;
                }
            }
        }
        if !terminated {
            yield named_event("error", &anthropic_json_error("the inference stream ended before completion", "api_error"));
        }
    };
    let keep_alive =
        KeepAlive::default().event(Event::default().event("ping").data(r#"{"type":"ping"}"#));
    Sse::new(output).keep_alive(keep_alive)
}

#[derive(Serialize)]
struct AnthropicMessageStartEvent<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    message: AnthropicMessageStartBody<'a>,
}

#[derive(Serialize)]
struct AnthropicMessageStartBody<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: &'a str,
    content: [(); 0],
    stop_reason: Option<&'static str>,
    stop_sequence: Option<&'static str>,
    usage: AnthropicUsage,
}

#[derive(Serialize)]
struct AnthropicUsage {
    input_tokens: usize,
    cache_creation_input_tokens: usize,
    cache_read_input_tokens: usize,
    output_tokens: usize,
}

#[derive(Serialize)]
struct AnthropicContentBlockStartEvent<B: Serialize> {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    content_block: B,
}

#[derive(Serialize)]
struct AnthropicThinkingBlockStart {
    #[serde(rename = "type")]
    kind: &'static str,
    thinking: &'static str,
    signature: &'static str,
}

#[derive(Serialize)]
struct AnthropicTextBlockStart {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'static str,
}

#[derive(Serialize)]
struct AnthropicEmptyObject {}

#[derive(Serialize)]
struct AnthropicToolUseBlockStart<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    id: &'a str,
    name: &'a str,
    input: AnthropicEmptyObject,
}

#[derive(Serialize)]
struct AnthropicContentBlockDeltaEvent<D: Serialize> {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
    delta: D,
}

#[derive(Serialize)]
struct AnthropicThinkingDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    thinking: &'a str,
}

#[derive(Serialize)]
struct AnthropicSignatureDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    signature: &'a str,
}

#[derive(Serialize)]
struct AnthropicTextDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[derive(Serialize)]
struct AnthropicInputJsonDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    partial_json: &'a str,
}

#[derive(Serialize)]
struct AnthropicContentBlockStopEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    index: usize,
}

#[derive(Serialize)]
struct AnthropicMessageDeltaEvent<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    delta: AnthropicMessageDeltaBody<'a>,
    usage: AnthropicUsage,
}

#[derive(Serialize)]
struct AnthropicMessageDeltaBody<'a> {
    stop_reason: &'a str,
    stop_sequence: Option<&'a str>,
}

#[derive(Serialize)]
struct AnthropicMessageStopEvent {
    #[serde(rename = "type")]
    kind: &'static str,
}

fn named_event<T: Serialize>(name: &'static str, payload: &T) -> Result<Event, Infallible> {
    let data = serde_json::to_string(payload)
        .expect("typed Anthropic SSE payload serialization cannot fail");
    Ok(Event::default().event(name).data(data))
}
