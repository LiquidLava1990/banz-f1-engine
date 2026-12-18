//! Context admission with one long-context slot (DeepSeek V4.1 first, any model can opt in).
//!
//! Prompts up to `max_tokens` run as usual. With `long_slot_max` set, one chat at a time may run up
//! to that size; a second one gets 429 with Retry-After while the slot is busy. Past the largest
//! allowed size the request is refused with 400. The slot guard rides on the `GenerationJob`, so it
//! is freed when the engine drops the job: on finish, on error, and on a client cancel.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::{
    Json,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::Value;

/// Seconds a client is told to wait before retrying a long chat while the slot is busy.
pub const LONG_SLOT_RETRY_AFTER_SECS: u32 = 30;

/// Prompts smaller than this many bytes under the limit skip the token count (a token is at least
/// one byte; this covers the template and image tokens).
pub const COUNT_MARGIN_BYTES: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextLimit {
    /// Normal prompt limit in tokens (reported as `context_length`).
    pub max_tokens: u32,
    /// Size one chat at a time may reach (reported as `long_slot_max`); `None` turns the slot off.
    pub long_slot_max: Option<u32>,
}

/// Held by the one long chat; frees the slot when dropped.
#[derive(Debug)]
pub struct SlotGuard(Arc<AtomicBool>);

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn refusal(status: StatusCode, message: String, openai: bool) -> Response {
    let body = if openai {
        crate::protocol::json_error(message, "invalid_request_error")
    } else {
        crate::protocol::anthropic_json_error(message, "invalid_request_error")
    };
    let mut response = (status, Json::<Value>(body)).into_response();
    if status == StatusCode::TOO_MANY_REQUESTS {
        response.headers_mut().insert(header::RETRY_AFTER, LONG_SLOT_RETRY_AFTER_SECS.into());
    }
    response
}

/// Admits a prompt of `tokens`: `Ok(None)` normal, `Ok(Some(guard))` on the long slot, else the reply.
pub fn admit(limit: &ContextLimit, slot: &Arc<AtomicBool>, tokens: usize, openai: bool) -> Result<Option<SlotGuard>, Response> {
    if tokens <= limit.max_tokens as usize {
        return Ok(None);
    }
    let Some(long_max) = limit.long_slot_max.filter(|&m| tokens <= m as usize) else {
        let max = limit.long_slot_max.unwrap_or(limit.max_tokens).max(limit.max_tokens);
        let message = format!("prompt is {tokens} tokens; this server accepts at most {max} tokens of context");
        return Err(refusal(StatusCode::BAD_REQUEST, message, openai));
    };
    if slot.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() {
        let message = format!(
            "prompt is {tokens} tokens: chats over {} tokens use the one long-context slot (up to {long_max}), which is busy; retry later or shorten the chat",
            limit.max_tokens
        );
        return Err(refusal(StatusCode::TOO_MANY_REQUESTS, message, openai));
    }
    Ok(Some(SlotGuard(Arc::clone(slot))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_long_chat_at_a_time_and_the_guard_frees_the_slot() {
        let limit = ContextLimit { max_tokens: 10, long_slot_max: Some(20) };
        let slot = Arc::new(AtomicBool::new(false));
        let guard = admit(&limit, &slot, 15, true).unwrap();
        assert!(guard.is_some());
        assert_eq!(admit(&limit, &slot, 15, true).unwrap_err().status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(admit(&limit, &slot, 10, true).unwrap().is_none());
        assert_eq!(admit(&limit, &slot, 21, true).unwrap_err().status(), StatusCode::BAD_REQUEST);
        drop(guard);
        assert!(admit(&limit, &slot, 15, true).unwrap().is_some());
    }
}

/// True when the prompt is small enough in bytes that it cannot pass the normal limit.
pub fn surely_within(limit: &ContextLimit, prompt_bytes: usize) -> bool {
    prompt_bytes.saturating_add(COUNT_MARGIN_BYTES) <= limit.max_tokens as usize
}
