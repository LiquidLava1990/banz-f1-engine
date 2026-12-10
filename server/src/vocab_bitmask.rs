// SPDX-License-Identifier: Apache-2.0
//! Structured-output grammar & strict tool-call vocabulary bitmask metadata builder.
//!
//! Clean-room Apache-2.0, zero `unsafe`.
//! Matches the exact packed INT32 bitmask ABI of `kernels/src/apply_vocab_bitmask.c`:
//! - `mask_words = ceil(active_cols / 32)`
//! - For token `tok in [0, active_cols)`, word index is `tok >> 5`, bit index is `tok & 31`.
//! - Bit `1` = token allowed; bit `0` = token masked to `-inf`.
//! - `mask_tail = true` masks padded columns `[active_cols, padded_width)` to `-inf`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Returns `true` when the request explicitly disables tool calls via `tool_choice: "none"`
/// or Anthropic `tool_choice: {"type": "none"}` (P2-3).
pub fn tool_choice_is_none(extra: &BTreeMap<String, Value>) -> bool {
    match extra.get("tool_choice") {
        Some(Value::String(s)) => s == "none",
        Some(Value::Object(map)) => map.get("type").and_then(Value::as_str) == Some("none"),
        _ => false,
    }
}

/// Returns `true` when a rendered prompt contains an unclosed `<think>` tag after the last
/// `</think>`, matching the initial `in_thinking` state of GLM-5.3-Flash and Qwen4 thinking
/// chat templates (Real-Silicon Bug #8).
pub fn prompt_opens_unclosed_thinking(rendered: &str) -> bool {
    match (rendered.rfind("<think>"), rendered.rfind("</think>")) {
        (Some(open), Some(close)) => open > close,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

/// Returns an optional system instruction reinforcing forced `tool_choice` (`"required"`,
/// `{"type":"any"}`, `{"type":"tool","name":...}`, `{"type":"function",...}`) after `</think>`
/// closes so thinking-enabled models invoke the required tool without clamping `<think>` prose
/// under static single-mask runners (Real-Silicon Bug #8). Returns `None` unless `required == true`.
pub fn forced_tool_choice_system_directive(
    constraint: &StructuredOutputConstraint,
) -> Option<String> {
    match constraint {
        StructuredOutputConstraint::StrictToolCall {
            required: true,
            forced_name: Some(name),
            ..
        } => {
            let quoted = serde_json::to_string(name).unwrap_or_else(|_| format!("{name:?}"));
            Some(format!(
                "Tool choice policy: after closing </think>, you MUST invoke the tool {quoted} with a <tool_call> block instead of replying with plain text."
            ))
        }
        StructuredOutputConstraint::StrictToolCall {
            required: true,
            forced_name: None,
            ..
        } => Some(
            "Tool choice policy: after closing </think>, you MUST invoke at least one declared tool with a <tool_call> block instead of replying with plain text."
                .to_owned(),
        ),
        _ => None,
    }
}

/// Canonical compiled TPC kernel name matching `kernels/src/apply_vocab_bitmask.c`.
pub const APPLY_VOCAB_BITMASK_KERNEL: &str = "apply_vocab_bitmask";

/// Parsed structured-output / tool-call grammar constraint from an OpenAI or Anthropic request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum StructuredOutputConstraint {
    JsonObject,
    JsonSchema {
        name: String,
        strict: bool,
        schema: Value,
    },
    StrictToolCall {
        tool_names: Vec<String>,
        required: bool,
        forced_name: Option<String>,
        strict_schemas: Vec<Value>,
    },
}

impl StructuredOutputConstraint {
    pub const fn mode_name(&self) -> &'static str {
        match self {
            Self::JsonObject => "json_object",
            Self::JsonSchema { .. } => "json_schema",
            Self::StrictToolCall { .. } => "strict_tool_call",
        }
    }

    /// Extracts and validates `response_format` and strict `tools` / `tool_choice` constraints.
    /// Returns `Ok(None)` when the request is unconstrained free-form generation.
    pub fn from_request_fields(
        tools: &[Value],
        extra: &BTreeMap<String, Value>,
    ) -> Result<Option<Self>, String> {
        if let Some(rf) = extra.get("response_format") {
            let obj = rf.as_object().ok_or_else(|| {
                "invalid response_format: expected JSON object with 'type' field".to_owned()
            })?;
            let ty = obj
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| "invalid response_format: missing string 'type' field".to_owned())?;
            match ty {
                "text" => {}
                "json_object" => return Ok(Some(Self::JsonObject)),
                "json_schema" => {
                    let js = obj
                        .get("json_schema")
                        .and_then(Value::as_object)
                        .ok_or_else(|| {
                            "invalid response_format: type='json_schema' requires 'json_schema' object"
                                .to_owned()
                        })?;
                    let name = js
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            "invalid response_format.json_schema: missing non-empty 'name'".to_owned()
                        })?
                        .to_owned();
                    let schema = js.get("schema").cloned().ok_or_else(|| {
                        "invalid response_format.json_schema: missing 'schema' object".to_owned()
                    })?;
                    if !schema.is_object() {
                        return Err(
                            "invalid response_format.json_schema: 'schema' must be a JSON object"
                                .to_owned(),
                        );
                    }
                    let strict = js.get("strict").and_then(Value::as_bool).unwrap_or(false);
                    return Ok(Some(Self::JsonSchema {
                        name,
                        strict,
                        schema,
                    }));
                }
                other => {
                    return Err(format!(
                        "unsupported response_format.type {other:?}; expected 'text', 'json_object', or 'json_schema'"
                    ));
                }
            }
        }

        if tools.is_empty() {
            return Ok(None);
        }

        let mut tool_names = Vec::with_capacity(tools.len());
        let mut strict_schemas = Vec::new();
        let mut has_strict_tool = false;
        for tool in tools {
            let func = tool.get("function").unwrap_or(tool);
            if let Some(name) = func.get("name").and_then(Value::as_str) {
                tool_names.push(name.to_owned());
            }
            if func.get("strict").and_then(Value::as_bool) == Some(true) {
                has_strict_tool = true;
                strict_schemas.push(func.clone());
            }
        }

        let mut required = false;
        let mut forced_name: Option<String> = None;
        if let Some(tc) = extra.get("tool_choice") {
            match tc {
                Value::String(s) if s == "required" => required = true,
                Value::String(s) if s == "none" => return Ok(None),
                Value::String(s) if s == "auto" => {}
                Value::String(other) => {
                    return Err(format!(
                        "invalid tool_choice {other:?}; expected 'auto', 'required', or 'none'"
                    ));
                }
                Value::Object(map) => {
                    let choice_type = map.get("type").and_then(Value::as_str);
                    match choice_type {
                        Some("none") => return Ok(None),
                        Some("auto") => {}
                        Some("any" | "required") => {
                            required = true;
                        }
                        Some("tool" | "function") => {
                            let fname = map
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .or_else(|| map.get("name").and_then(Value::as_str))
                                .filter(|s| !s.is_empty())
                                .ok_or_else(|| {
                                    "invalid tool_choice: 'tool'/'function' requires a non-empty 'name'"
                                        .to_owned()
                                })?;
                            if !tool_names.iter().any(|n| n == fname) {
                                return Err(format!(
                                    "invalid tool_choice: function {fname:?} is not declared in tools"
                                ));
                            }
                            required = true;
                            forced_name = Some(fname.to_owned());
                        }
                        None => {
                            let fname = map
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .or_else(|| map.get("name").and_then(Value::as_str));
                            if let Some(name) = fname {
                                if !tool_names.iter().any(|n| n == name) {
                                    return Err(format!(
                                        "invalid tool_choice: function {name:?} is not declared in tools"
                                    ));
                                }
                                required = true;
                                forced_name = Some(name.to_owned());
                            }
                        }
                        Some(other) => {
                            return Err(format!(
                                "invalid tool_choice.type {other:?}; expected 'auto', 'any', 'none', 'tool', or 'function'"
                            ));
                        }
                    }
                }
                _ => {
                    return Err("invalid tool_choice: expected string or object".to_owned());
                }
            }
        }

        if required || has_strict_tool {
            return Ok(Some(Self::StrictToolCall {
                tool_names,
                required,
                forced_name,
                strict_schemas,
            }));
        }

        Ok(None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContainerKind {
    Object,
    Array,
}

/// Incremental JSON structural grammar state used to derive valid next-character masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonPhase {
    /// Inside `<think>...</think>`: free-form reasoning prose is unconstrained until `</think>` closes.
    InThinking,
    ExpectRootObject,
    ExpectValue,
    InObjectExpectKeyOrEnd,
    InObjectExpectColon,
    InObjectAfterValue,
    InArrayExpectValueOrEnd,
    InArrayAfterValue,
    InString,
    InStringEscape,
    InNumber,
    Complete,
    Invalid,
}

/// Lightweight clean-room incremental JSON grammar tracker with `<think>...</think>` awareness.
#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    phase: JsonPhase,
    stack: Vec<ContainerKind>,
    string_is_key: bool,
    literal_buf: String,
    allow_thinking_prefix: bool,
    think_open_buf: String,
    think_tail: String,
}

impl JsonGrammarState {
    pub fn for_json_object(allow_thinking_prefix: bool) -> Self {
        Self::for_json_object_in_thinking(allow_thinking_prefix, false)
    }

    /// Creates a JSON grammar tracker that starts directly inside `<think>...</think>` when the
    /// rendered chat template already opened an unclosed `<think>` tag (`starts_in_thinking = true`).
    pub fn for_json_object_in_thinking(
        allow_thinking_prefix: bool,
        starts_in_thinking: bool,
    ) -> Self {
        Self {
            phase: if starts_in_thinking {
                JsonPhase::InThinking
            } else {
                JsonPhase::ExpectRootObject
            },
            stack: Vec::new(),
            string_is_key: false,
            literal_buf: String::new(),
            allow_thinking_prefix: if starts_in_thinking {
                false
            } else {
                allow_thinking_prefix
            },
            think_open_buf: String::new(),
            think_tail: String::new(),
        }
    }

    pub fn phase(&self) -> JsonPhase {
        self.phase
    }

    pub fn is_in_thinking(&self) -> bool {
        self.phase == JsonPhase::InThinking
    }

    pub fn is_complete(&self) -> bool {
        self.phase == JsonPhase::Complete
    }

    pub fn is_valid(&self) -> bool {
        self.phase != JsonPhase::Invalid
    }

    /// Advances the grammar across all characters in `s`, returning `false` on first rejection.
    pub fn push_str(&mut self, s: &str) -> bool {
        for ch in s.chars() {
            if !self.push_char(ch) {
                return false;
            }
        }
        true
    }

    fn finish_value(&mut self) {
        self.literal_buf.clear();
        match self.stack.last().copied() {
            None => self.phase = JsonPhase::Complete,
            Some(ContainerKind::Object) => self.phase = JsonPhase::InObjectAfterValue,
            Some(ContainerKind::Array) => self.phase = JsonPhase::InArrayAfterValue,
        }
    }

    /// Advances the grammar by one UTF-8 character, returning `false` on syntax rejection.
    pub fn push_char(&mut self, ch: char) -> bool {
        if self.phase == JsonPhase::Invalid {
            return false;
        }
        if !self.literal_buf.is_empty() {
            self.literal_buf.push(ch);
            let matched = ["true", "false", "null"]
                .iter()
                .any(|lit| lit.starts_with(&self.literal_buf));
            if !matched {
                self.phase = JsonPhase::Invalid;
                return false;
            }
            if matches!(self.literal_buf.as_str(), "true" | "false" | "null") {
                self.finish_value();
            }
            return true;
        }

        match self.phase {
            JsonPhase::InThinking => {
                // Pure-ASCII rolling tail avoids any multi-byte UTF-8 boundary slicing.
                if ch.is_ascii() {
                    self.think_tail.push(ch);
                    if self.think_tail.len() > "</think>".len() {
                        self.think_tail.remove(0);
                    }
                    if self.think_tail == "</think>" {
                        self.think_tail.clear();
                        self.allow_thinking_prefix = false;
                        self.phase = JsonPhase::ExpectRootObject;
                    }
                } else {
                    self.think_tail.clear();
                }
                true
            }
            JsonPhase::ExpectRootObject => {
                if !self.think_open_buf.is_empty() || (self.allow_thinking_prefix && ch == '<') {
                    self.think_open_buf.push(ch);
                    if self.think_open_buf == "<think>" {
                        self.think_open_buf.clear();
                        self.allow_thinking_prefix = false;
                        self.phase = JsonPhase::InThinking;
                        true
                    } else if "<think>".starts_with(&self.think_open_buf) {
                        true
                    } else {
                        self.phase = JsonPhase::Invalid;
                        false
                    }
                } else if ch.is_ascii_whitespace() {
                    true
                } else if ch == '{' {
                    self.stack.push(ContainerKind::Object);
                    self.phase = JsonPhase::InObjectExpectKeyOrEnd;
                    true
                } else {
                    self.phase = JsonPhase::Invalid;
                    false
                }
            }
            JsonPhase::InObjectExpectKeyOrEnd => {
                if ch.is_ascii_whitespace() {
                    true
                } else if ch == '}' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else if ch == '"' {
                    self.string_is_key = true;
                    self.phase = JsonPhase::InString;
                    true
                } else {
                    self.phase = JsonPhase::Invalid;
                    false
                }
            }
            JsonPhase::InObjectExpectColon => {
                if ch.is_ascii_whitespace() {
                    true
                } else if ch == ':' {
                    self.phase = JsonPhase::ExpectValue;
                    true
                } else {
                    self.phase = JsonPhase::Invalid;
                    false
                }
            }
            JsonPhase::InObjectAfterValue => {
                if ch.is_ascii_whitespace() {
                    true
                } else if ch == ',' {
                    self.phase = JsonPhase::InObjectExpectKeyOrEnd;
                    true
                } else if ch == '}' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    self.phase = JsonPhase::Invalid;
                    false
                }
            }
            JsonPhase::InArrayExpectValueOrEnd => {
                if ch.is_ascii_whitespace() {
                    true
                } else if ch == ']' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    self.phase = JsonPhase::ExpectValue;
                    self.push_char(ch)
                }
            }
            JsonPhase::InArrayAfterValue => {
                if ch.is_ascii_whitespace() {
                    true
                } else if ch == ',' {
                    self.phase = JsonPhase::ExpectValue;
                    true
                } else if ch == ']' {
                    self.stack.pop();
                    self.finish_value();
                    true
                } else {
                    self.phase = JsonPhase::Invalid;
                    false
                }
            }
            JsonPhase::ExpectValue => {
                if ch.is_ascii_whitespace() {
                    true
                } else if ch == '{' {
                    self.stack.push(ContainerKind::Object);
                    self.phase = JsonPhase::InObjectExpectKeyOrEnd;
                    true
                } else if ch == '[' {
                    self.stack.push(ContainerKind::Array);
                    self.phase = JsonPhase::InArrayExpectValueOrEnd;
                    true
                } else if ch == '"' {
                    self.string_is_key = false;
                    self.phase = JsonPhase::InString;
                    true
                } else if ch == '-' || ch.is_ascii_digit() {
                    self.phase = JsonPhase::InNumber;
                    true
                } else if matches!(ch, 't' | 'f' | 'n') {
                    self.literal_buf.push(ch);
                    true
                } else {
                    self.phase = JsonPhase::Invalid;
                    false
                }
            }
            JsonPhase::InString => {
                if ch == '\\' {
                    self.phase = JsonPhase::InStringEscape;
                    true
                } else if ch == '"' {
                    if self.string_is_key {
                        self.phase = JsonPhase::InObjectExpectColon;
                    } else {
                        self.finish_value();
                    }
                    true
                } else if (ch as u32) < 0x20 {
                    self.phase = JsonPhase::Invalid;
                    false
                } else {
                    true
                }
            }
            JsonPhase::InStringEscape => {
                if matches!(ch, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u') {
                    self.phase = JsonPhase::InString;
                    true
                } else {
                    self.phase = JsonPhase::Invalid;
                    false
                }
            }
            JsonPhase::InNumber => {
                if ch.is_ascii_digit() || matches!(ch, '.' | 'e' | 'E' | '+' | '-') {
                    true
                } else {
                    self.finish_value();
                    self.push_char(ch)
                }
            }
            JsonPhase::Complete => {
                if ch.is_ascii_whitespace() {
                    true
                } else {
                    self.phase = JsonPhase::Invalid;
                    false
                }
            }
            JsonPhase::Invalid => false,
        }
    }

    /// Tests whether appending `token_text` keeps the JSON grammar in a valid prefix state.
    pub fn accepts_token_piece(&self, token_text: &str) -> bool {
        if token_text.is_empty() {
            return false;
        }
        let mut probe = self.clone();
        for ch in token_text.chars() {
            if !probe.push_char(ch) {
                return false;
            }
        }
        probe.is_valid()
    }
}

/// Phase of [`ToolCallConstraintFsm`] enforcing forced `tool_choice` (`"required"` / `"any"` /
/// `"tool"`) without clamping `<think>...</think>` reasoning or repeating `<tool_call>` (Bug #8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallPhase {
    /// Inside `<think>...</think>`: reasoning prose and `</think>` are unconstrained; EOS masked.
    InThinking,
    /// Post-`</think>` (or initial step when thinking disabled): requires `<tool_call>` or `{`.
    ExpectToolOpen,
    /// Inside `<tool_call>...</tool_call>` (or raw JSON `{...}`): permits GLM XML, Qwen XML, or
    /// JSON tool name & arguments while blocking nested/repeated `<tool_call>` opens.
    InToolBody,
    /// At least one complete tool call was emitted: permits EOS, whitespace, or parallel `<tool_call>`.
    AfterToolClose,
    Invalid,
}

/// Incremental clean-room FSM for forced tool-call decoding across `<think>...</think>` boundaries.
/// Supports GLM-5.3 XML (`<tool_call>name<arg_key>...`), Qwen4 XML (`<tool_call><function=name>...`),
/// wrapped JSON (`<tool_call>{"name":...}</tool_call>`), and raw JSON (`{"name":...}`).
#[derive(Debug, Clone)]
pub struct ToolCallConstraintFsm {
    phase: ToolCallPhase,
    allow_thinking_prefix: bool,
    forced_name: Option<String>,
    open_buf: String,
    body_tail: String,
    json_body: Option<JsonGrammarState>,
}

impl ToolCallConstraintFsm {
    pub fn new(
        allow_thinking_prefix: bool,
        starts_in_thinking: bool,
        forced_name: Option<String>,
    ) -> Self {
        Self {
            phase: if starts_in_thinking {
                ToolCallPhase::InThinking
            } else {
                ToolCallPhase::ExpectToolOpen
            },
            allow_thinking_prefix: if starts_in_thinking {
                false
            } else {
                allow_thinking_prefix
            },
            forced_name,
            open_buf: String::new(),
            body_tail: String::new(),
            json_body: None,
        }
    }

    pub fn phase(&self) -> ToolCallPhase {
        self.phase
    }

    pub fn is_in_thinking(&self) -> bool {
        self.phase == ToolCallPhase::InThinking
    }

    pub fn is_complete(&self) -> bool {
        self.phase == ToolCallPhase::AfterToolClose && self.open_buf.is_empty()
    }

    pub fn is_valid(&self) -> bool {
        self.phase != ToolCallPhase::Invalid
    }

    pub fn forced_name(&self) -> Option<&str> {
        self.forced_name.as_deref()
    }

    pub fn push_str(&mut self, s: &str) -> bool {
        for ch in s.chars() {
            if !self.push_char(ch) {
                return false;
            }
        }
        true
    }

    pub fn push_char(&mut self, ch: char) -> bool {
        match self.phase {
            ToolCallPhase::Invalid => false,
            ToolCallPhase::InThinking => {
                if ch.is_ascii() {
                    self.body_tail.push(ch);
                    if self.body_tail.len() > "</think>".len() {
                        self.body_tail.remove(0);
                    }
                    if self.body_tail == "</think>" {
                        self.body_tail.clear();
                        self.allow_thinking_prefix = false;
                        self.phase = ToolCallPhase::ExpectToolOpen;
                    }
                } else {
                    self.body_tail.clear();
                }
                true
            }
            ToolCallPhase::ExpectToolOpen | ToolCallPhase::AfterToolClose => {
                let can_open_think =
                    self.phase == ToolCallPhase::ExpectToolOpen && self.allow_thinking_prefix;
                if self.open_buf.is_empty() {
                    if ch.is_ascii_whitespace() {
                        return true;
                    }
                    if ch == '{' {
                        let mut jg = JsonGrammarState::for_json_object(false);
                        if !jg.push_char('{') {
                            self.phase = ToolCallPhase::Invalid;
                            return false;
                        }
                        self.json_body = Some(jg);
                        self.phase = ToolCallPhase::InToolBody;
                        return true;
                    }
                    if ch == '<' {
                        self.open_buf.push('<');
                        return true;
                    }
                    self.phase = ToolCallPhase::Invalid;
                    return false;
                }
                self.open_buf.push(ch);
                if self.open_buf == "<tool_call>" {
                    self.open_buf.clear();
                    self.body_tail.clear();
                    self.phase = ToolCallPhase::InToolBody;
                    return true;
                }
                if can_open_think && self.open_buf == "<think>" {
                    self.open_buf.clear();
                    self.body_tail.clear();
                    self.allow_thinking_prefix = false;
                    self.phase = ToolCallPhase::InThinking;
                    return true;
                }
                if "<tool_call>".starts_with(&self.open_buf)
                    || (can_open_think && "<think>".starts_with(&self.open_buf))
                {
                    return true;
                }
                self.phase = ToolCallPhase::Invalid;
                false
            }
            ToolCallPhase::InToolBody => {
                if let Some(ref mut jg) = self.json_body {
                    if !jg.push_char(ch) {
                        self.phase = ToolCallPhase::Invalid;
                        return false;
                    }
                    if jg.is_complete() {
                        self.json_body = None;
                        self.phase = ToolCallPhase::AfterToolClose;
                    }
                    return true;
                }
                if ch.is_ascii() {
                    self.body_tail.push(ch);
                    if self.body_tail.len() > "</tool_call>".len() {
                        self.body_tail.remove(0);
                    }
                    // Reject nested/repeated `<tool_call>` opens inside an active XML tool block.
                    if self.body_tail.ends_with("<tool_call>") {
                        self.phase = ToolCallPhase::Invalid;
                        return false;
                    }
                    if self.body_tail == "</tool_call>" {
                        self.body_tail.clear();
                        self.phase = ToolCallPhase::AfterToolClose;
                    }
                } else {
                    self.body_tail.clear();
                }
                true
            }
        }
    }

    pub fn accepts_token_piece(&self, token_text: &str) -> bool {
        if token_text.is_empty() {
            return false;
        }
        let mut probe = self.clone();
        probe.push_str(token_text) && probe.is_valid()
    }
}

fn is_tool_open_piece(piece: &str) -> bool {
    let trimmed = piece.trim_start_matches(|c: char| c.is_ascii_whitespace());
    !trimmed.is_empty() && (trimmed.starts_with("<tool_call>") || "<tool_call>".starts_with(trimmed))
}

fn grammar_accepts_tool_piece(grammar: &JsonGrammarState, piece: &str) -> bool {
    if piece.is_empty() {
        return false;
    }
    if grammar.is_in_thinking() {
        let mut probe = grammar.clone();
        for (idx, ch) in piece.char_indices() {
            let _ = probe.push_char(ch);
            if !probe.is_in_thinking() {
                let rest = &piece[idx + ch.len_utf8()..];
                return rest.is_empty()
                    || rest.chars().all(|c| c.is_ascii_whitespace())
                    || is_tool_open_piece(rest)
                    || probe.accepts_token_piece(rest);
            }
        }
        return true;
    }
    grammar.accepts_token_piece(piece)
        || (grammar.phase() == JsonPhase::ExpectRootObject && is_tool_open_piece(piece))
}

/// Packed vocabulary bitmask metadata ready for `apply_vocab_bitmask.o` & `--serve-stdio` runners.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocabBitmaskMetadata {
    pub kernel: String,
    pub mode: String,
    pub active_cols: u32,
    pub mask_words: u32,
    pub mask_tail: bool,
    pub allowed_token_count: u32,
    /// `true` when bitmask bits were pruned via real token-piece grammar scan (false on hash fallback
    /// or static single-mask runner deferral).
    pub enforced_via_vocab_scan: bool,
    /// `true` when the request starts inside `<think>` (or permits a `<think>` prefix), signalling
    /// that post-`</think>` constrained masking is deferred until `</think>` closes (Bug #8).
    #[serde(default)]
    pub defer_until_think_close: bool,
    pub constraint: StructuredOutputConstraint,
    /// Packed 32-bit little-endian words (`words[tok >> 5] & (1 << (tok & 31)) != 0` => allowed).
    pub words: Vec<u32>,
}

impl VocabBitmaskMetadata {
    /// Sets `defer_until_think_close` fluently on a constructed bitmask metadata payload.
    pub fn with_defer_until_think_close(mut self, defer: bool) -> Self {
        self.defer_until_think_close = defer;
        self
    }

    /// Constructs an all-allowed packed bitmask for `vocab_size` (with trailing bits above
    /// `vocab_size` cleanly cleared to `0` matching `mask_tail = true`).
    pub fn all_allowed(vocab_size: u32, constraint: StructuredOutputConstraint) -> Self {
        let mask_words = vocab_size.div_ceil(32);
        let mut words = vec![u32::MAX; mask_words as usize];
        let rem = vocab_size & 31;
        if rem != 0
            && let Some(last) = words.last_mut()
        {
            *last = (1u32 << rem) - 1;
        }
        Self {
            kernel: APPLY_VOCAB_BITMASK_KERNEL.to_owned(),
            mode: constraint.mode_name().to_owned(),
            active_cols: vocab_size,
            mask_words,
            mask_tail: true,
            allowed_token_count: vocab_size,
            enforced_via_vocab_scan: false,
            defer_until_think_close: false,
            constraint,
            words,
        }
    }

    /// Builds a per-step tool-call bitmask by scanning token pieces against [`ToolCallConstraintFsm`].
    /// Under `required == false` (`tool_choice: "auto"` with strict tools), permits all tokens so
    /// plain-text prose stays allowed. While `fsm.is_in_thinking()`, all reasoning tokens and
    /// `</think>` stay allowed (`defer_until_think_close = true`) so `<think>` is never clamped.
    pub fn from_tool_fsm_scan<F>(
        vocab_size: u32,
        constraint: StructuredOutputConstraint,
        fsm: &ToolCallConstraintFsm,
        eos_ids: &[u32],
        mut piece_fn: F,
    ) -> Self
    where
        F: FnMut(u32) -> Option<String>,
    {
        if matches!(
            constraint,
            StructuredOutputConstraint::StrictToolCall {
                required: false,
                ..
            }
        ) {
            return Self::all_allowed(vocab_size, constraint)
                .with_defer_until_think_close(fsm.is_in_thinking());
        }

        let mask_words = vocab_size.div_ceil(32);
        let mut words = vec![0u32; mask_words as usize];
        let mut allowed_count = 0u32;

        for tok in 0..vocab_size {
            let is_eos = eos_ids.contains(&tok);
            let keep = if is_eos {
                fsm.is_complete()
            } else if let Some(piece) = piece_fn(tok) {
                fsm.accepts_token_piece(&piece)
            } else {
                false
            };
            if keep {
                words[(tok >> 5) as usize] |= 1u32 << (tok & 31);
                allowed_count += 1;
            }
        }

        if allowed_count == 0 {
            for &eos in eos_ids {
                if eos < vocab_size {
                    let w = &mut words[(eos >> 5) as usize];
                    let bit = 1u32 << (eos & 31);
                    if (*w & bit) == 0 {
                        *w |= bit;
                        allowed_count += 1;
                    }
                }
            }
        }

        if allowed_count == 0 {
            return Self::all_allowed(vocab_size, constraint)
                .with_defer_until_think_close(fsm.is_in_thinking());
        }

        Self {
            kernel: APPLY_VOCAB_BITMASK_KERNEL.to_owned(),
            mode: constraint.mode_name().to_owned(),
            active_cols: vocab_size,
            mask_words,
            mask_tail: true,
            allowed_token_count: allowed_count,
            enforced_via_vocab_scan: true,
            defer_until_think_close: fsm.is_in_thinking(),
            constraint,
            words,
        }
    }

    /// Builds a grammar-filtered packed bitmask by probing each token's decoded piece via `piece_fn`.
    /// Always permits EOS tokens when `grammar.is_complete()`. If zero tokens would survive, falls
    /// back safely to permitting EOS (or all tokens if `eos_ids` is empty) to avoid an all-`-Inf` row.
    pub fn from_grammar_scan<F>(
        vocab_size: u32,
        constraint: StructuredOutputConstraint,
        grammar: &JsonGrammarState,
        eos_ids: &[u32],
        mut piece_fn: F,
    ) -> Self
    where
        F: FnMut(u32) -> Option<String>,
    {
        // Under tool_choice="auto" with strict tools (required=false), the model must still
        // be allowed to open with plain-text prose rather than forcing `{` or `<tool_call>` (P2-3).
        if matches!(
            constraint,
            StructuredOutputConstraint::StrictToolCall {
                required: false,
                ..
            }
        ) {
            return Self::all_allowed(vocab_size, constraint)
                .with_defer_until_think_close(grammar.is_in_thinking());
        }

        let mask_words = vocab_size.div_ceil(32);
        let mut words = vec![0u32; mask_words as usize];
        let mut allowed_count = 0u32;
        let is_tool_mode = matches!(constraint, StructuredOutputConstraint::StrictToolCall { .. });

        for tok in 0..vocab_size {
            let is_eos = eos_ids.contains(&tok);
            let keep = if is_eos {
                grammar.is_complete()
            } else if let Some(piece) = piece_fn(tok) {
                if is_tool_mode {
                    grammar_accepts_tool_piece(grammar, &piece)
                } else {
                    grammar.accepts_token_piece(&piece)
                }
            } else {
                false
            };
            if keep {
                words[(tok >> 5) as usize] |= 1u32 << (tok & 31);
                allowed_count += 1;
            }
        }

        if allowed_count == 0 {
            for &eos in eos_ids {
                if eos < vocab_size {
                    let w = &mut words[(eos >> 5) as usize];
                    let bit = 1u32 << (eos & 31);
                    if (*w & bit) == 0 {
                        *w |= bit;
                        allowed_count += 1;
                    }
                }
            }
        }

        if allowed_count == 0 {
            return Self::all_allowed(vocab_size, constraint)
                .with_defer_until_think_close(grammar.is_in_thinking());
        }

        Self {
            kernel: APPLY_VOCAB_BITMASK_KERNEL.to_owned(),
            mode: constraint.mode_name().to_owned(),
            active_cols: vocab_size,
            mask_words,
            mask_tail: true,
            allowed_token_count: allowed_count,
            enforced_via_vocab_scan: true,
            defer_until_think_close: grammar.is_in_thinking(),
            constraint,
            words,
        }
    }

    /// Returns `true` iff `tok_id` is marked allowed (`bit == 1`) in the packed bitmask.
    #[inline]
    pub fn is_allowed(&self, tok_id: u32) -> bool {
        if tok_id >= self.active_cols {
            return !self.mask_tail;
        }
        let wi = (tok_id >> 5) as usize;
        self.words
            .get(wi)
            .is_some_and(|&w| (w & (1u32 << (tok_id & 31))) != 0)
    }

    /// CPU reference mirror of `kernels/src/apply_vocab_bitmask.c` (`bit 0 -> -inf`).
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        for (idx, val) in logits.iter_mut().enumerate() {
            if !self.is_allowed(idx as u32) {
                *val = f32::NEG_INFINITY;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_json_object_json_schema_and_strict_tool_call() {
        let mut extra = BTreeMap::new();
        assert_eq!(
            StructuredOutputConstraint::from_request_fields(&[], &extra).unwrap(),
            None
        );

        extra.insert("response_format".into(), json!({"type": "json_object"}));
        assert_eq!(
            StructuredOutputConstraint::from_request_fields(&[], &extra).unwrap(),
            Some(StructuredOutputConstraint::JsonObject)
        );

        extra.insert(
            "response_format".into(),
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {"type": "object", "properties": {"x": {"type": "integer"}}}
                }
            }),
        );
        let parsed = StructuredOutputConstraint::from_request_fields(&[], &extra)
            .unwrap()
            .unwrap();
        assert_eq!(parsed.mode_name(), "json_schema");

        // Malformed response_format rejects fail-closed.
        extra.insert("response_format".into(), json!({"type": "xml_bogus"}));
        assert!(StructuredOutputConstraint::from_request_fields(&[], &extra).is_err());

        // Strict tool call extraction and unknown forced tool rejection.
        extra.clear();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "strict": true,
                "parameters": {"type": "object"}
            }
        })];
        let tc = StructuredOutputConstraint::from_request_fields(&tools, &extra)
            .unwrap()
            .unwrap();
        assert_eq!(tc.mode_name(), "strict_tool_call");

        extra.insert(
            "tool_choice".into(),
            json!({"type": "function", "function": {"name": "missing_fn"}}),
        );
        assert!(StructuredOutputConstraint::from_request_fields(&tools, &extra).is_err());

        // Anthropic tool_choice variants: any, tool, auto, none (short-circuits strict tools!).
        let non_strict_tools = vec![
            json!({"name": "Bash", "parameters": {"type": "object"}}),
            json!({"name": "Read", "parameters": {"type": "object"}}),
        ];
        extra.insert("tool_choice".into(), json!({"type": "any"}));
        assert_eq!(
            StructuredOutputConstraint::from_request_fields(&non_strict_tools, &extra).unwrap(),
            Some(StructuredOutputConstraint::StrictToolCall {
                tool_names: vec!["Bash".into(), "Read".into()],
                required: true,
                forced_name: None,
                strict_schemas: vec![],
            })
        );

        extra.insert("tool_choice".into(), json!({"type": "tool", "name": "Read"}));
        assert_eq!(
            StructuredOutputConstraint::from_request_fields(&non_strict_tools, &extra).unwrap(),
            Some(StructuredOutputConstraint::StrictToolCall {
                tool_names: vec!["Bash".into(), "Read".into()],
                required: true,
                forced_name: Some("Read".into()),
                strict_schemas: vec![],
            })
        );

        extra.insert("tool_choice".into(), json!({"type": "auto"}));
        assert_eq!(
            StructuredOutputConstraint::from_request_fields(&non_strict_tools, &extra).unwrap(),
            None
        );

        // {"type": "none"} short-circuits even when a strict tool is declared.
        extra.insert("tool_choice".into(), json!({"type": "none"}));
        assert_eq!(
            StructuredOutputConstraint::from_request_fields(&tools, &extra).unwrap(),
            None
        );

        // {"type": "tool"} without name or unknown tool_choice.type rejects fail-closed.
        extra.insert("tool_choice".into(), json!({"type": "tool"}));
        assert!(StructuredOutputConstraint::from_request_fields(&non_strict_tools, &extra).is_err());
        extra.insert("tool_choice".into(), json!({"type": "bogus"}));
        assert!(StructuredOutputConstraint::from_request_fields(&non_strict_tools, &extra).is_err());

        // P2-3: tool_choice_is_none helper and auto+strict does NOT forbid plain-text first tokens.
        extra.insert("tool_choice".into(), json!("none"));
        assert!(tool_choice_is_none(&extra));
        extra.insert("tool_choice".into(), json!({"type": "none"}));
        assert!(tool_choice_is_none(&extra));
        extra.insert("tool_choice".into(), json!({"type": "auto"}));
        assert!(!tool_choice_is_none(&extra));

        let auto_strict = StructuredOutputConstraint::from_request_fields(&tools, &extra)
            .unwrap()
            .unwrap();
        let g = JsonGrammarState::for_json_object(true);
        let vocab = ["{", "Hello", "<tool_call>", "<|eos|>"];
        let bm_auto = VocabBitmaskMetadata::from_grammar_scan(
            vocab.len() as u32,
            auto_strict,
            &g,
            &[3],
            |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
        );
        assert!(bm_auto.is_allowed(1), "auto+strict must allow plain-text token 'Hello'");

        extra.insert("tool_choice".into(), json!({"type": "any"}));
        let req_strict = StructuredOutputConstraint::from_request_fields(&tools, &extra)
            .unwrap()
            .unwrap();
        let bm_req = VocabBitmaskMetadata::from_grammar_scan(
            vocab.len() as u32,
            req_strict,
            &g,
            &[3],
            |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
        );
        assert!(!bm_req.is_allowed(1), "required tool_choice must mask plain-text 'Hello'");
        assert!(bm_req.is_allowed(2), "required tool_choice must allow '<tool_call>'");
    }

    #[test]
    fn json_grammar_bitmask_matches_apply_vocab_bitmask_abi() {
        let vocab = [
            "{",            // 0 - valid root start
            " ",            // 1 - valid whitespace
            "hello",        // 2 - invalid at root
            "<think>",      // 3 - allowed when thinking enabled
            "\"k\"",        // 4 - valid object key
            ":",            // 5 - colon
            "42",           // 6 - number
            "}",            // 7 - close object
            "<|eos|>",      // 8 - EOS
            "<tool_call>",  // 9 - tool call tag
        ];
        let mut g = JsonGrammarState::for_json_object(true);
        let bm0 = VocabBitmaskMetadata::from_grammar_scan(
            vocab.len() as u32,
            StructuredOutputConstraint::JsonObject,
            &g,
            &[8],
            |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
        );
        assert_eq!(bm0.kernel, "apply_vocab_bitmask");
        assert_eq!(bm0.mask_words, 1);
        assert!(bm0.enforced_via_vocab_scan);
        assert!(bm0.is_allowed(0));
        assert!(bm0.is_allowed(1));
        assert!(!bm0.is_allowed(2));
        assert!(bm0.is_allowed(3));
        assert!(!bm0.is_allowed(8));

        let mut logits = vec![1.0f32; 12]; // includes 2 padded tail columns beyond vocab=10
        bm0.apply_to_logits(&mut logits);
        assert_eq!(logits[0], 1.0);
        assert!(logits[2].is_infinite() && logits[2].is_sign_negative());
        assert!(logits[10].is_infinite() && logits[10].is_sign_negative());

        // Advance through `{"k":42}` -> EOS (8) becomes allowed!
        for ch in "{\"k\":42}".chars() {
            assert!(g.push_char(ch), "failed at char {ch:?}");
        }
        assert!(g.is_complete());
        let bm_done = VocabBitmaskMetadata::from_grammar_scan(
            vocab.len() as u32,
            StructuredOutputConstraint::JsonObject,
            &g,
            &[8],
            |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
        );
        assert!(bm_done.is_allowed(8));
        assert!(bm_done.is_allowed(1));
        assert!(!bm_done.is_allowed(0));
    }

    #[test]
    fn bug8_forced_tool_choice_does_not_clamp_thinking_or_repeat_tool_call() {
        assert!(prompt_opens_unclosed_thinking(
            "<|user|>\nhi<|assistant|>\n<think>\n"
        ));
        assert!(!prompt_opens_unclosed_thinking(
            "<|assistant|>\n<think>\n\n</think>\n\n"
        ));
        assert!(!prompt_opens_unclosed_thinking("<|assistant|>\n"));

        let vocab = [
            "Let me think",        // 0 - free reasoning prose
            "中文思考",             // 1 - non-ASCII UTF-8 reasoning prose
            "</think>",            // 2 - closes thinking phase
            "<tool_call>",         // 3 - opens XML tool call
            "get_weather",         // 4 - tool name
            "<arg_key>",           // 5 - GLM XML arg key
            "</tool_call>",        // 6 - closes XML tool call
            "<|eos|>",             // 7 - EOS
            "</think>Hello",       // 8 - fused close + forbidden plain text
            "</think><tool_call>", // 9 - fused close + valid tool open
            " ",                   // 10 - whitespace
            "{",                   // 11 - JSON root
        ];

        for forced_name in [None, Some("get_weather".to_owned())] {
            let constraint = StructuredOutputConstraint::StrictToolCall {
                tool_names: vec!["get_weather".into(), "get_time".into()],
                required: true,
                forced_name: forced_name.clone(),
                strict_schemas: vec![],
            };
            let dir = forced_tool_choice_system_directive(&constraint).expect("directive expected");
            if let Some(ref name) = forced_name {
                assert!(dir.contains(name), "directive missing tool name: {dir}");
            } else {
                assert!(dir.contains("at least one declared tool"), "dir={dir}");
            }

            // 1) Inside `<think>` (GLM-5.3 / Qwen4 prompt opens unclosed `<think>`):
            // prose, UTF-8 reasoning, `</think>`, and `</think><tool_call>` MUST all be allowed!
            let mut fsm = ToolCallConstraintFsm::new(true, true, forced_name.clone());
            assert_eq!(fsm.phase(), ToolCallPhase::InThinking);
            let bm_think = VocabBitmaskMetadata::from_tool_fsm_scan(
                vocab.len() as u32,
                constraint.clone(),
                &fsm,
                &[7],
                |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
            );
            assert!(bm_think.defer_until_think_close);
            assert!(bm_think.is_allowed(0), "reasoning prose must be allowed in <think>");
            assert!(bm_think.is_allowed(1), "UTF-8 prose must be allowed in <think>");
            assert!(bm_think.is_allowed(2), "</think> must be allowed in <think>");
            assert!(bm_think.is_allowed(9), "</think><tool_call> must be allowed");
            assert!(!bm_think.is_allowed(8), "</think>Hello must be masked");
            assert!(!bm_think.is_allowed(7), "EOS must remain masked inside <think>");

            // JsonGrammarState in_thinking matches!
            let mut jg = JsonGrammarState::for_json_object_in_thinking(true, true);
            let bm_jg = VocabBitmaskMetadata::from_grammar_scan(
                vocab.len() as u32,
                constraint.clone(),
                &jg,
                &[7],
                |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
            );
            assert!(bm_jg.defer_until_think_close);
            assert!(bm_jg.is_allowed(0));
            assert!(bm_jg.is_allowed(2));
            assert!(bm_jg.is_allowed(9));
            assert!(!bm_jg.is_allowed(8));

            // 2) Split `</` + `think>` transitions cleanly out of thinking into ExpectToolOpen.
            assert!(fsm.push_str("Let me think 中文思考 </"));
            assert_eq!(fsm.phase(), ToolCallPhase::InThinking);
            assert!(fsm.push_str("think>"));
            assert_eq!(fsm.phase(), ToolCallPhase::ExpectToolOpen);
            assert!(jg.push_str("Let me think 中文思考 </think>"));
            assert_eq!(jg.phase(), JsonPhase::ExpectRootObject);

            let bm_open = VocabBitmaskMetadata::from_tool_fsm_scan(
                vocab.len() as u32,
                constraint.clone(),
                &fsm,
                &[7],
                |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
            );
            assert!(!bm_open.defer_until_think_close);
            assert!(!bm_open.is_allowed(0), "plain text must be masked right after </think>");
            assert!(bm_open.is_allowed(3), "<tool_call> must be allowed after </think>");
            assert!(bm_open.is_allowed(11), "'{{' JSON tool call allowed after </think>");
            assert!(!bm_open.is_allowed(7), "EOS must be masked before tool call emitted");

            // 3) Once `<tool_call>` opens, body tokens (`get_weather`, `<arg_key>`, `</tool_call>`)
            // are allowed AND repeated/nested `<tool_call>` is explicitly blocked!
            assert!(fsm.push_str("<tool_call>"));
            assert_eq!(fsm.phase(), ToolCallPhase::InToolBody);
            let bm_body = VocabBitmaskMetadata::from_tool_fsm_scan(
                vocab.len() as u32,
                constraint.clone(),
                &fsm,
                &[7],
                |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
            );
            assert!(!bm_body.is_allowed(3), "nested/repeated <tool_call> must be blocked in body");
            assert!(bm_body.is_allowed(4), "tool name must be allowed in body");
            assert!(bm_body.is_allowed(5), "<arg_key> must be allowed in body");
            assert!(bm_body.is_allowed(6), "</tool_call> must be allowed in body");
            assert!(!bm_body.is_allowed(7), "EOS must remain masked before </tool_call>");

            // 4) Closing `</tool_call>` permits EOS, whitespace, or parallel `<tool_call>`.
            assert!(fsm.push_str("get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"));
            assert_eq!(fsm.phase(), ToolCallPhase::AfterToolClose);
            let bm_after = VocabBitmaskMetadata::from_tool_fsm_scan(
                vocab.len() as u32,
                constraint,
                &fsm,
                &[7],
                |id| vocab.get(id as usize).map(|s| (*s).to_owned()),
            );
            assert!(bm_after.is_allowed(7), "EOS must be allowed after </tool_call>");
            assert!(bm_after.is_allowed(3), "parallel <tool_call> must be allowed after </tool_call>");
            assert!(bm_after.is_allowed(10), "whitespace allowed after </tool_call>");
            assert!(!bm_after.is_allowed(0), "trailing prose blocked after forced tool call");
        }
    }
}
