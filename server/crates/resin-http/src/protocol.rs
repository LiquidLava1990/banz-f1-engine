use std::{collections::BTreeMap, time::Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

/// Internal `ConversationRequest::extra` key recording the exact UTF-8 byte end of the
/// leading boilerplate prefix (`<system-reminder>...</system-reminder>` and/or `cache_control`
/// blocks) inside the first `role: "user"` message before Anthropic array flattening.
/// Always stripped from incoming HTTP JSON payloads before assignment so clients cannot spoof it.
pub const FIRST_USER_PREFIX_BYTES_KEY: &str = "__banz_first_user_prefix_bytes";

/// Returns the byte offset inside the concatenated leading text blocks of a user content array
/// right after the last leading boilerplate block (`<system-reminder>...</system-reminder>` or
/// explicit non-null `cache_control`) that precedes non-empty trailing user content.
pub fn first_user_array_prefix_bytes(blocks: &[Value]) -> Option<usize> {
    const OPEN_TAG: &str = "<system-reminder>";
    const CLOSE_TAG: &str = "</system-reminder>";

    let mut cursor = 0usize;
    let mut all_leading_boilerplate = true;
    let mut leading_end = 0usize;
    let mut confirmed_cc_end = 0usize;
    let mut pending_cc_end: Option<usize> = None;
    let mut saw_trailing_after_leading = false;

    for (idx, block) in blocks.iter().enumerate() {
        let (text, has_cc) = if let Some(s) = block.as_str() {
            (s, false)
        } else if let Some(obj) = block.as_object() {
            match obj.get("type").and_then(Value::as_str) {
                Some("text") | Some("input_text") => {
                    let s = obj.get("text").and_then(Value::as_str).unwrap_or("");
                    let cc = obj.get("cache_control").is_some_and(|v| !v.is_null());
                    (s, cc)
                }
                Some(_) => {
                    // Media or tool_result block: if we already saw leading boilerplate and this
                    // is not a leading tool_result split, treat the non-text block as trailing.
                    let is_tool_result =
                        obj.get("type").and_then(Value::as_str) == Some("tool_result");
                    if !is_tool_result {
                        if let Some(pend) = pending_cc_end.take() {
                            confirmed_cc_end = pend;
                        }
                        if leading_end > 0 {
                            saw_trailing_after_leading = true;
                        }
                    } else if idx == 0 {
                        return None;
                    }
                    break;
                }
                None => break,
            }
        } else {
            break;
        };

        let trimmed = text.trim();
        let nonempty = !trimmed.is_empty();
        if nonempty && let Some(pend) = pending_cc_end.take() {
            confirmed_cc_end = pend;
        }
        cursor = cursor.saturating_add(text.len());

        let is_reminder = trimmed.len() >= OPEN_TAG.len() + CLOSE_TAG.len()
            && trimmed.starts_with(OPEN_TAG)
            && trimmed.ends_with(CLOSE_TAG);

        if all_leading_boilerplate {
            if !nonempty || is_reminder || has_cc {
                if nonempty {
                    leading_end = cursor;
                }
            } else {
                all_leading_boilerplate = false;
                if leading_end > 0 {
                    saw_trailing_after_leading = true;
                }
            }
        } else if nonempty && leading_end > 0 {
            saw_trailing_after_leading = true;
        }

        if has_cc && cursor > 0 {
            pending_cc_end = Some(cursor);
        }
    }

    let leading_confirmed = if saw_trailing_after_leading {
        leading_end
    } else {
        0
    };
    let best = leading_confirmed.max(confirmed_cc_end);
    (best > 0).then_some(best)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ConversationRequest {
    pub id: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    /// Omission lets the engine use the context budget left by the rendered prompt.
    pub max_output_tokens: Option<usize>,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: Option<u32>,
    pub seed: Option<i64>,
    pub logprobs: bool,
    pub top_logprobs: u32,
    pub prompt_logprobs: bool,
    pub routed_dp_rank: Option<usize>,
    pub stop: Vec<String>,
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    pub extra: BTreeMap<String, Value>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub const fn openai(self, has_tool_calls: bool) -> &'static str {
        match self {
            Self::Length => "length",
            Self::Stop => {
                if has_tool_calls {
                    "tool_calls"
                } else {
                    "stop"
                }
            }
        }
    }

    pub const fn anthropic(self, has_tool_calls: bool) -> &'static str {
        match self {
            Self::Length => "max_tokens",
            Self::Stop => {
                if has_tool_calls {
                    "tool_use"
                } else {
                    "end_turn"
                }
            }
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum GenerationEvent {
    /// Internal observation of the first raw output token, before stream
    /// coalescing and parser buffering. HTTP protocol adapters omit this event.
    FirstToken,
    Started {
        input_tokens: usize,
        #[serde(default)]
        cached_tokens: usize,
    },
    ReasoningDelta(String),
    TextDelta {
        delta: String,
        /// Scores proven to belong to this visible text, independent of raw-token events.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        logprobs: Vec<GeneratedTokenLogprob>,
    },
    Logprobs(Vec<GeneratedTokenLogprob>),
    PromptLogprobs(Vec<Option<TokenLogprob>>),
    StopSequence(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgumentsDelta {
        index: usize,
        delta: String,
    },
    Finished {
        reason: FinishReason,
        input_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        elapsed_ms: f64,
        generation_elapsed_ms: f64,
        time_to_first_token_ms: f64,
    },
    Error {
        message: String,
    },
}

/// A vocabulary token, independent of response parsing and UTF-8 buffering.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TokenLogprob {
    pub token_id: u32,
    pub token: String,
    pub bytes: Option<Vec<u8>>,
    #[serde(deserialize_with = "deserialize_logprob")]
    pub logprob: f32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GeneratedTokenLogprob {
    #[serde(flatten)]
    pub token: TokenLogprob,
    pub token_index: usize,
    /// Only populated when the parser can prove the token's semantic channel.
    pub channel: Option<String>,
    pub top_logprobs: Vec<TokenLogprob>,
}

#[derive(Debug)]
pub struct GenerationJob {
    pub request: ConversationRequest,
    pub events: mpsc::Sender<GenerationEvent>,
    /// Frontend queue admission, before recipe rendering and engine submission.
    pub enqueued_at: Instant,
    /// Long-context slot held by this chat; dropping the job frees it (finish, error, cancel).
    pub context_slot: Option<crate::context_slot::SlotGuard>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResponseOutput {
    Reasoning,
    Text,
    Tool(usize),
}

#[derive(Debug, Default)]
pub(crate) struct ResponseAccumulator {
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub reasoning: String,
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub output_order: Vec<ResponseOutput>,
    pub logprobs: Vec<GeneratedTokenLogprob>,
    pub content_logprobs: Vec<GeneratedTokenLogprob>,
    pub prompt_logprobs: Vec<Option<TokenLogprob>>,
    pub stop_sequence: Option<String>,
    pub reason: Option<FinishReason>,
    pub elapsed_ms: f64,
    pub generation_elapsed_ms: f64,
    pub time_to_first_token_ms: f64,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(crate) struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ResponseAccumulator {
    /// Collect one non-streaming result. All wire protocols require an explicit
    /// completion event; dropping the actor's sender is never a partial success.
    pub async fn collect(mut receiver: mpsc::Receiver<GenerationEvent>) -> Result<Self, String> {
        let mut response = Self::default();
        while let Some(event) = receiver.recv().await {
            if let GenerationEvent::Error { message } = event {
                return Err(message);
            }
            response.apply(&event);
            if response.reason.is_some() {
                return Ok(response);
            }
        }
        Err("the inference engine ended the request without a result".to_owned())
    }

    fn register_output(&mut self, item: ResponseOutput) {
        if !self.output_order.contains(&item) {
            self.output_order.push(item);
        }
    }

    pub fn output_index(&self, item: ResponseOutput) -> usize {
        self.output_order
            .iter()
            .position(|value| *value == item)
            .expect("output event was accumulated")
    }

    pub fn apply(&mut self, event: &GenerationEvent) {
        match event {
            GenerationEvent::Started {
                input_tokens,
                cached_tokens,
            } => {
                self.input_tokens = *input_tokens;
                self.cached_tokens = *cached_tokens;
            }
            GenerationEvent::ReasoningDelta(delta) => {
                self.register_output(ResponseOutput::Reasoning);
                self.reasoning.push_str(delta);
            }
            GenerationEvent::TextDelta { delta, logprobs } => {
                self.register_output(ResponseOutput::Text);
                self.text.push_str(delta);
                self.content_logprobs.extend_from_slice(logprobs);
            }
            GenerationEvent::Logprobs(tokens) => self.logprobs.extend_from_slice(tokens),
            GenerationEvent::PromptLogprobs(tokens) => self.prompt_logprobs.clone_from(tokens),
            GenerationEvent::StopSequence(sequence) => self.stop_sequence = Some(sequence.clone()),
            GenerationEvent::ToolCallStart { index, id, name } => {
                self.register_output(ResponseOutput::Tool(*index));
                if self.tool_calls.len() <= *index {
                    self.tool_calls.resize_with(*index + 1, ToolCall::default);
                }
                self.tool_calls[*index].id.clone_from(id);
                self.tool_calls[*index].name.clone_from(name);
            }
            GenerationEvent::ToolCallArgumentsDelta { index, delta } => {
                self.register_output(ResponseOutput::Tool(*index));
                if self.tool_calls.len() <= *index {
                    self.tool_calls.resize_with(*index + 1, ToolCall::default);
                }
                self.tool_calls[*index].arguments.push_str(delta);
            }
            GenerationEvent::Finished {
                reason,
                input_tokens,
                cached_tokens,
                output_tokens,
                elapsed_ms,
                generation_elapsed_ms,
                time_to_first_token_ms,
            } => {
                self.reason = Some(*reason);
                self.input_tokens = *input_tokens;
                self.cached_tokens = *cached_tokens;
                self.output_tokens = *output_tokens;
                self.elapsed_ms = *elapsed_ms;
                self.generation_elapsed_ms = *generation_elapsed_ms;
                self.time_to_first_token_ms = *time_to_first_token_ms;
            }
            GenerationEvent::FirstToken | GenerationEvent::Error { .. } => {}
        }
    }
}

pub(crate) fn json_error(message: impl Into<String>, error_type: &str) -> Value {
    serde_json::json!({
        "error": {
            "message": message.into(),
            "type": error_type,
        }
    })
}

pub(crate) fn anthropic_json_error(message: impl Into<String>, error_type: &str) -> Value {
    serde_json::json!({
        "type": "error",
        "error": {
            "type": error_type,
            "message": message.into(),
        }
    })
}

// JSON has no infinity literal. Null preserves a valid negative-infinite score
// across the private coordinator transport without changing finite values.
fn deserialize_logprob<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f32, D::Error> {
    Option::<f32>::deserialize(deserializer).map(|value| value.unwrap_or(f32::NEG_INFINITY))
}
