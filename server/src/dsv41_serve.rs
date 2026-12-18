//! DeepSeek V4.1 Flash 1214 chat rendering for the served APIs (OpenAI chat and Anthropic Messages).
//!
//! Maps one [`ConversationRequest`] onto the checkpoint recipe (`resin_recipe::deepseek`) with the
//! thinking and effort rules of the 1214 `chat_template.jinja`: thinking is on unless the request
//! turns it off, and effort names map to the budgets of DeepSeek's official API table.

use resin_http::ConversationRequest;
use resin_recipe::deepseek::DeepSeekV41Recipe;
use resin_recipe::{Prompt, Recipe};
use serde_json::{Map, Value};

use crate::model_registry::ModelSpec;

/// `hf_reference.model_type` prefix of the 1214 spec (`deepseek_v41_text`).
pub const MODEL_TYPE_PREFIX: &str = "deepseek_v41";

/// Budget of "low" (the official table also sends "minimal" here).
pub const LOW_BUDGET: u64 = 50;

/// Budget of the template's default effort ("high").
pub const DEFAULT_BUDGET: u64 = 75;

/// Budget of "max" (the official table also sends "ultra" here).
pub const MAX_BUDGET: u64 = 100;

/// Resolved template settings for one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dsv41Settings {
    pub thinking: bool,
    pub budget: u64,
}

/// True for the 1214 spec; other DeepSeek specs keep their own path.
pub fn is_dsv41_spec(spec: &ModelSpec) -> bool {
    spec.hf_model_type
        .as_deref()
        .map(|t| t.trim().to_ascii_lowercase().starts_with(MODEL_TYPE_PREFIX))
        .unwrap_or(false)
}

/// Anthropic `budget_tokens` at or above this reach the top of the budget curve.
pub const FULL_BUDGET_TOKENS: u64 = 32_000;

/// Top of the `budget_tokens` curve ("high"): effort 100 only comes from an explicit "max", "ultra"
/// or integer, so internal Code's near 32K budgets land at 75.
pub const BUDGET_CURVE_TOP: u64 = 75;

/// Normal prompt limit of the 1214 serve (owner ruling 12-17).
pub const NORMAL_CONTEXT_TOKENS: u32 = 500_000;

/// One chat at a time may run past 500K, up to the server's context (1,048,576 at most), when the
/// server starts with `BANZ_DSV41_LONG_SLOT=1` (off by default).
pub fn long_slot_enabled() -> bool {
    std::env::var("BANZ_DSV41_LONG_SLOT").is_ok_and(|v| v.trim() == "1")
}

/// HTTP context admission for the 1214; `None` for other models (their behavior is unchanged).
pub fn context_limit(spec: &ModelSpec, long_slot: bool) -> Option<resin_http::ContextLimit> {
    if !is_dsv41_spec(spec) {
        return None;
    }
    let max_tokens = NORMAL_CONTEXT_TOKENS.min(spec.max_context_tokens);
    let long_slot_max = Some(spec.max_context_tokens).filter(|&m| long_slot && m > max_tokens);
    Some(resin_http::ContextLimit { max_tokens, long_slot_max })
}

/// Effort names to the 1214 budget by DeepSeek's official table (api-docs.deepseek.com/guides/
/// thinking_mode, checked 12-17; encoding.py takes low 50, high 75, max 100): minimal and low give low
/// (50), medium, high and xhigh give high (75), max and ultra give max (100). Integers 1..100 pass
/// through (our extension). "none" only turns thinking off, so its budget is never rendered.
pub fn effort_budget(effort: &Value) -> Result<u64, String> {
    let named = |name: &str| match name {
        "minimal" | "low" => Some(LOW_BUDGET),
        "none" | "medium" | "high" | "xhigh" => Some(DEFAULT_BUDGET),
        "max" | "ultra" => Some(MAX_BUDGET),
        _ => None,
    };
    let budget = match effort {
        Value::String(name) => named(name.trim()),
        Value::Number(n) => n.as_u64().filter(|v| (1..=100).contains(v)),
        _ => None,
    };
    budget.ok_or_else(|| {
        format!("invalid reasoning_effort {effort}: use an integer in 1..100 or one of none, minimal, low, medium, high, xhigh, max, ultra")
    })
}

fn kwarg<'a>(req: &'a ConversationRequest, key: &str) -> Option<&'a Value> {
    req.chat_template_kwargs
        .as_ref()
        .and_then(|kw| kw.get(key))
        .filter(|v| !v.is_null())
}

/// Anthropic thinking budget to effort: linear, ceil(budget_tokens * 75 / 32,000), clamped to 1..75
/// (1,024 gives 3, 16,000 gives 38, 31,999 and above give 75).
pub fn budget_tokens_effort(tokens: u64) -> u64 {
    (tokens.saturating_mul(BUDGET_CURVE_TOP).div_ceil(FULL_BUDGET_TOKENS)).clamp(1, BUDGET_CURVE_TOP)
}

/// Effort source order: template kwargs, OpenAI `reasoning_effort`, Anthropic `output_config.effort`
/// or `effort`, then the Anthropic `thinking.budget_tokens` curve.
fn requested_effort(req: &ConversationRequest) -> Option<Value> {
    let anthropic_named = || {
        req.extra
            .get("output_config")
            .and_then(|c| c.get("effort"))
            .or_else(|| req.extra.get("effort"))
            .filter(|v| !v.is_null())
            .cloned()
    };
    let budget = || {
        req.extra
            .get("thinking")
            .and_then(|t| t.get("budget_tokens"))
            .and_then(Value::as_u64)
            .map(|t| Value::from(budget_tokens_effort(t)))
    };
    kwarg(req, "reasoning_effort")
        .cloned()
        .or_else(|| req.reasoning_effort.clone().map(Value::String))
        .or_else(anthropic_named)
        .or_else(budget)
}

fn explicit_thinking(req: &ConversationRequest) -> Result<Option<bool>, String> {
    if let Some(mode) = kwarg(req, "thinking_mode") {
        return match mode.as_str() {
            Some("thinking") => Ok(Some(true)),
            Some("chat") => Ok(Some(false)),
            _ => Err(format!("thinking_mode must be \"thinking\" or \"chat\", got {mode}")),
        };
    }
    for key in ["thinking", "enable_thinking"] {
        if let Some(flag) = kwarg(req, key) {
            return flag
                .as_bool()
                .map(Some)
                .ok_or_else(|| format!("{key} must be true or false"));
        }
    }
    Ok(match req.extra.get("thinking").and_then(|t| t.get("type")).and_then(Value::as_str) {
        Some("disabled") => Some(false),
        Some(_) => Some(true),
        None => None,
    })
}

/// Thinking: explicit kwargs, then the Anthropic `thinking` block, then effort "none" (off), else on.
pub fn resolve_settings(req: &ConversationRequest) -> Result<Dsv41Settings, String> {
    let effort = requested_effort(req);
    let budget = effort.as_ref().map(effort_budget).transpose()?.unwrap_or(DEFAULT_BUDGET);
    let effort_none = effort.as_ref().and_then(Value::as_str) == Some("none");
    let thinking = explicit_thinking(req)?.unwrap_or(!effort_none);
    Ok(Dsv41Settings { thinking, budget })
}

fn recipe_messages(req: &ConversationRequest) -> Vec<Value> {
    req.messages
        .iter()
        .map(|m| match m.get("role").and_then(Value::as_str) {
            Some("developer") => {
                let mut m = m.clone();
                m["role"] = Value::String("system".into());
                m
            }
            _ => m.clone(),
        })
        .collect()
}

/// Recipe payload: messages, tools, a numeric budget and an explicit thinking mode.
pub fn recipe_payload(req: &ConversationRequest, settings: Dsv41Settings) -> Value {
    let mut extra = Map::new();
    let mode = if settings.thinking { "thinking" } else { "chat" };
    extra.insert("thinking_mode".into(), Value::String(mode.into()));
    let mut obj = Map::new();
    obj.insert("messages".into(), Value::Array(recipe_messages(req)));
    if !req.tools.is_empty() {
        obj.insert("tools".into(), Value::Array(req.tools.clone()));
    }
    obj.insert("reasoning_effort".into(), Value::from(settings.budget));
    obj.insert("extra".into(), Value::Object(extra));
    Value::Object(obj)
}

/// Renders the 1214 prompt (BOS through the generation prompt) for one request.
pub fn render(req: &ConversationRequest) -> Result<Prompt, String> {
    if req.messages.is_empty() {
        return Err("conversation request must contain at least one message".into());
    }
    let settings = resolve_settings(req)?;
    DeepSeekV41Recipe::default()
        .render(&recipe_payload(req, settings))
        .map_err(|e| format!("DeepSeek V4.1 1214 chat template render failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn req(effort: Option<&str>, kwargs: Value, extra: Value) -> ConversationRequest {
        serde_json::from_value(json!({
            "id": "t", "model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [],
            "max_output_tokens": null, "temperature": 0.0, "top_p": 1.0, "top_k": null, "seed": null,
            "logprobs": false, "top_logprobs": 0, "prompt_logprobs": false, "routed_dp_rank": null,
            "stop": [], "reasoning_effort": effort, "chat_template_kwargs": kwargs, "extra": extra
        }))
        .unwrap()
    }

    fn settings(effort: Option<&str>, kwargs: Value, extra: Value) -> (bool, u64) {
        let s = resolve_settings(&req(effort, kwargs, extra)).unwrap();
        (s.thinking, s.budget)
    }

    /// DeepSeek's official table (api-docs.deepseek.com/guides/thinking_mode, checked 12-17).
    const OFFICIAL_TABLE: [(&str, u64); 7] =
        [("minimal", 50), ("low", 50), ("medium", 75), ("high", 75), ("xhigh", 75), ("max", 100), ("ultra", 100)];

    #[test]
    fn openai_effort_names_follow_the_official_deepseek_table() {
        let none = json!(null);
        for (name, want) in OFFICIAL_TABLE {
            assert_eq!(settings(Some(name), none.clone(), json!({})), (true, want), "{name}");
        }
        assert!(!settings(Some("none"), none.clone(), json!({})).0);
        assert!(resolve_settings(&req(Some("huge"), none, json!({}))).is_err());
    }

    #[test]
    fn anthropic_effort_fields_follow_the_official_table() {
        for (name, want) in OFFICIAL_TABLE {
            let output_config = json!({"output_config": {"effort": name}});
            assert_eq!(settings(None, json!(null), output_config), (true, want), "output_config {name}");
            assert_eq!(settings(None, json!(null), json!({"effort": name})), (true, want), "effort {name}");
        }
        assert!(!settings(None, json!(null), json!({"output_config": {"effort": "none"}})).0);
        assert!(!settings(None, json!(null), json!({"effort": "none"})).0);
    }

    #[test]
    fn responses_reasoning_effort_follows_the_official_table() {
        // The Responses `reasoning.effort` field reaches the request as `reasoning_effort` (openai.rs).
        let responses = |name: &str| json!({"reasoning": {"effort": name}});
        for (name, want) in OFFICIAL_TABLE {
            assert_eq!(settings(Some(name), json!(null), responses(name)), (true, want), "{name}");
        }
        assert!(!settings(Some("none"), json!(null), responses("none")).0);
    }

    #[test]
    fn integers_pass_through_and_default_is_thinking_at_75() {
        assert_eq!(settings(None, json!({"reasoning_effort": 37}), json!({})), (true, 37));
        assert!(resolve_settings(&req(None, json!({"reasoning_effort": 0}), json!({}))).is_err());
        assert!(resolve_settings(&req(None, json!({"reasoning_effort": 101}), json!({}))).is_err());
        assert_eq!(settings(None, json!(null), json!({})), (true, 75));
    }

    #[test]
    fn anthropic_budget_curve_is_capped_and_effort_field_wins() {
        let think = |b: u64| json!({"thinking": {"type": "enabled", "budget_tokens": b}});
        assert_eq!(settings(None, json!(null), think(1024)), (true, 3));
        assert_eq!(settings(None, json!(null), think(16000)), (true, 38));
        assert_eq!(settings(None, json!(null), think(31999)), (true, 75));
        assert_eq!(settings(None, json!(null), think(32000)), (true, 75));
        assert_eq!(settings(None, json!(null), think(200000)), (true, 75));
        assert_eq!(settings(None, json!(null), think(1)), (true, 1));
        assert_eq!(settings(None, json!(null), think(0)), (true, 1));
        let both = json!({"thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": "xhigh"}});
        assert_eq!(settings(None, json!(null), both), (true, 75));
        assert_eq!(settings(None, json!(null), json!({"effort": "medium"})), (true, 75));
    }

    #[test]
    fn anthropic_thinking_type_toggles_and_default_is_on_at_75() {
        let kind = |k: &str| json!({"thinking": {"type": k}});
        assert_eq!(settings(None, json!(null), kind("enabled")), (true, 75));
        assert_eq!(settings(None, json!(null), json!({})), (true, 75));
        assert!(!settings(None, json!(null), kind("disabled")).0);
        let off_with_effort = json!({"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}});
        assert!(!settings(None, json!(null), off_with_effort).0);
        let on_with_effort = json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "low"}});
        assert_eq!(settings(None, json!(null), on_with_effort), (true, 50));
    }

    #[test]
    fn context_is_500k_with_an_opt_in_long_slot_to_the_model_max() {
        let mut spec = ModelSpec::from_json_str(include_str!("../../models/deepseek_v4_1_flash_1214.json")).unwrap();
        assert_eq!(spec.max_context_tokens, 1_048_576);
        let on = resin_http::ContextLimit { max_tokens: 500_000, long_slot_max: Some(1_048_576) };
        assert_eq!(context_limit(&spec, true), Some(on));
        assert_eq!(context_limit(&spec, false), Some(resin_http::ContextLimit { long_slot_max: None, ..on }));
        spec.max_context_tokens = 500_000;
        assert_eq!(context_limit(&spec, true), Some(resin_http::ContextLimit { long_slot_max: None, ..on }));
        assert_eq!(context_limit(&ModelSpec::preset_glm53_flash(), true), None);
    }

    #[test]
    fn effort_100_needs_an_explicit_max_ultra_or_integer() {
        let claude_code = json!({"thinking": {"type": "enabled", "budget_tokens": 31999}});
        assert_eq!(settings(None, json!(null), claude_code), (true, 75));
        let max = json!({"thinking": {"type": "enabled", "budget_tokens": 31999}, "output_config": {"effort": "max"}});
        assert_eq!(settings(None, json!(null), max), (true, 100));
        let xhigh = json!({"output_config": {"effort": "xhigh"}});
        assert_eq!(settings(None, json!(null), xhigh), (true, 75));
        assert_eq!(settings(Some("ultra"), json!(null), json!({})), (true, 100));
        assert_eq!(settings(None, json!({"reasoning_effort": 100}), json!({})), (true, 100));
        assert_eq!(settings(None, json!(null), json!({"effort": 100})), (true, 100));
    }
}
