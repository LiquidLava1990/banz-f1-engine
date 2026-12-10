//! Multi-Token Stop-String Holdback & EOS Guard (GAP-3).
//!
//! Guarantees that partial stop strings split arbitrarily across streamed token
//! boundaries or multi-byte UTF-8 chunks NEVER leak over SSE, while terminating
//! immediately on exact stop-string matches or any model `eos_token_ids` match
//! and flushing any trailing non-matching buffered prefix cleanly on finish.

use std::collections::HashSet;

/// Reason why `StopHoldbackFilter` halted generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Halted because one of the model's `eos_token_ids` was generated.
    EosToken(u32),
    /// Halted because an exact user/protocol stop string matched.
    StopString(String),
}

/// Output produced by pushing one token/chunk into `StopHoldbackFilter`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterStep {
    /// Safe UTF-8 text verified to contain no complete or partial stop-string prefix.
    pub emit: String,
    /// Set once generation should stop immediately.
    pub stopped: Option<StopReason>,
}

/// Streaming UTF-8 stop-string holdback filter with EOS token guard.
///
/// At every step, holds back at most `max_stop_len - 1` trailing UTF-8 characters
/// (specifically the longest trailing suffix that is a proper prefix of any active
/// stop string). This ensures zero SSE leakage of partial stop strings while
/// minimizing streaming latency.
#[derive(Debug, Clone)]
pub struct StopHoldbackFilter {
    stop_strings: Vec<String>,
    eos_token_ids: HashSet<u32>,
    max_holdback_chars: usize,
    pending: String,
    stop_reason: Option<StopReason>,
}

impl StopHoldbackFilter {
    /// Creates a new filter from stop strings and model `eos_token_ids`.
    /// Empty stop strings are ignored and duplicates are deduplicated.
    pub fn new(stop_strings: Vec<String>, eos_token_ids: Vec<u32>) -> Self {
        let mut dedup_stops = Vec::with_capacity(stop_strings.len());
        let mut seen = HashSet::new();
        for s in stop_strings {
            if !s.is_empty() && seen.insert(s.clone()) {
                dedup_stops.push(s);
            }
        }
        let max_holdback_chars = dedup_stops
            .iter()
            .map(|s| s.chars().count().saturating_sub(1))
            .max()
            .unwrap_or(0);
        let eos_set: HashSet<u32> = eos_token_ids.into_iter().collect();

        Self {
            stop_strings: dedup_stops,
            eos_token_ids: eos_set,
            max_holdback_chars,
            pending: String::new(),
            stop_reason: None,
        }
    }

    /// Maximum number of trailing UTF-8 characters that can ever be held back (`max_stop_len - 1`).
    pub fn max_holdback_chars(&self) -> usize {
        self.max_holdback_chars
    }

    /// Number of UTF-8 characters currently buffered in the holdback window.
    pub fn buffered_chars(&self) -> usize {
        self.pending.chars().count()
    }

    /// Returns true if a stop string or EOS token has already terminated the stream.
    pub fn is_stopped(&self) -> bool {
        self.stop_reason.is_some()
    }

    /// Returns the termination reason, if stopped.
    pub fn stop_reason(&self) -> Option<&StopReason> {
        self.stop_reason.as_ref()
    }

    /// Returns true if `token_id` belongs to the configured `eos_token_ids`.
    pub fn is_eos_token(&self, token_id: u32) -> bool {
        self.eos_token_ids.contains(&token_id)
    }

    /// Checks a generated token ID against `eos_token_ids`.
    ///
    /// If EOS matches, flushes any previously held-back non-matching text so no
    /// valid prefix before EOS is lost, and suppresses the EOS token itself.
    pub fn check_token_eos(&mut self, token_id: u32) -> Option<FilterStep> {
        if let Some(reason) = &self.stop_reason {
            return Some(FilterStep {
                emit: String::new(),
                stopped: Some(reason.clone()),
            });
        }
        if self.eos_token_ids.contains(&token_id) {
            let flushed = std::mem::take(&mut self.pending);
            let reason = StopReason::EosToken(token_id);
            self.stop_reason = Some(reason.clone());
            return Some(FilterStep {
                emit: flushed,
                stopped: Some(reason),
            });
        }
        None
    }

    /// Processes a generated `(token_id, text_chunk)` pair:
    /// 1) Checks `eos_token_ids` first (flushing buffered text and halting on EOS).
    /// 2) Otherwise pushes `text_chunk` through the UTF-8 stop-string holdback buffer.
    pub fn push_token_and_text(&mut self, token_id: u32, chunk: &str) -> FilterStep {
        if let Some(eos_step) = self.check_token_eos(token_id) {
            return eos_step;
        }
        self.push_text(chunk)
    }

    /// Pushes a streamed UTF-8 text chunk through the stop-string holdback window.
    ///
    /// - If any stop string matches in the combined buffer, emits everything strictly
    ///   before the earliest match start offset, discards the stop string and anything
    ///   after it, and marks the filter stopped.
    /// - Otherwise, holds back the longest suffix that is a proper prefix of any
    ///   stop string (guaranteed `<= max_holdback_chars` UTF-8 chars) and emits the rest.
    pub fn push_text(&mut self, chunk: &str) -> FilterStep {
        if let Some(reason) = &self.stop_reason {
            return FilterStep {
                emit: String::new(),
                stopped: Some(reason.clone()),
            };
        }
        if chunk.is_empty() {
            return FilterStep {
                emit: String::new(),
                stopped: None,
            };
        }

        self.pending.push_str(chunk);

        if self.stop_strings.is_empty() {
            let emit = std::mem::take(&mut self.pending);
            return FilterStep {
                emit,
                stopped: None,
            };
        }

        // 1) Find earliest exact stop-string match (tie-break by shortest match to stay
        //    identical to char-by-char streaming).
        let mut best_match: Option<(usize, &str)> = None;
        for stop in &self.stop_strings {
            if let Some(idx) = self.pending.find(stop.as_str()) {
                let replace = match best_match {
                    None => true,
                    Some((best_idx, best_stop)) => {
                        idx < best_idx || (idx == best_idx && stop.len() < best_stop.len())
                    }
                };
                if replace {
                    best_match = Some((idx, stop.as_str()));
                }
            }
        }

        if let Some((match_start, matched_stop)) = best_match {
            let emit = self.pending[..match_start].to_owned();
            let reason = StopReason::StopString(matched_stop.to_owned());
            self.pending.clear();
            self.stop_reason = Some(reason.clone());
            return FilterStep {
                emit,
                stopped: Some(reason),
            };
        }

        // 2) No complete match yet: find earliest char boundary whose suffix is a
        //    proper prefix of at least one stop string (always <= max_holdback_chars).
        if self.max_holdback_chars == 0 {
            let emit = std::mem::take(&mut self.pending);
            return FilterStep {
                emit,
                stopped: None,
            };
        }

        let mut hold_byte_start: Option<usize> = None;
        for (byte_idx, _) in self.pending.char_indices() {
            let suffix = &self.pending[byte_idx..];
            if self
                .stop_strings
                .iter()
                .any(|stop| suffix.len() < stop.len() && stop.starts_with(suffix))
            {
                hold_byte_start = Some(byte_idx);
                break;
            }
        }

        match hold_byte_start {
            Some(0) => FilterStep {
                emit: String::new(),
                stopped: None,
            },
            Some(split_at) => {
                let emit = self.pending[..split_at].to_owned();
                self.pending.drain(..split_at);
                debug_assert!(self.pending.chars().count() <= self.max_holdback_chars);
                FilterStep {
                    emit,
                    stopped: None,
                }
            }
            None => {
                let emit = std::mem::take(&mut self.pending);
                FilterStep {
                    emit,
                    stopped: None,
                }
            }
        }
    }

    /// Flushes any remaining held-back buffered text when generation ends naturally
    /// (e.g., max_output_tokens reached without completing a stop string).
    pub fn finish(&mut self) -> String {
        if matches!(self.stop_reason, Some(StopReason::StopString(_))) {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_char_splits_never_leak_partial_stop_string() {
        let mut filter = StopHoldbackFilter::new(vec!["<|im_end|>".into()], vec![151_645]);
        assert_eq!(filter.max_holdback_chars(), 9);

        let stream = "Hello world!<|im_end|>SHOULD_NOT_APPEAR";
        let mut emitted = String::new();
        let mut stopped = None;

        for ch in stream.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let step = filter.push_text(s);
            emitted.push_str(&step.emit);
            assert!(
                !emitted.contains('<'),
                "partial stop prefix leaked into SSE output: {emitted:?}"
            );
            assert!(filter.buffered_chars() <= filter.max_holdback_chars());
            if let Some(reason) = step.stopped {
                stopped = Some(reason);
                break;
            }
        }

        assert_eq!(emitted, "Hello world!");
        assert_eq!(stopped, Some(StopReason::StopString("<|im_end|>".into())));
        assert_eq!(filter.finish(), "");
    }

    #[test]
    fn utf8_multibyte_boundaries_hold_and_match_cleanly() {
        let stop = "🛑停止é".to_string();
        let mut filter = StopHoldbackFilter::new(vec![stop.clone()], vec![]);
        assert_eq!(filter.max_holdback_chars(), 3); // 4 UTF-8 chars - 1

        let chunks = ["こんにちは ", "世界", "🛑", "停", "止", "é余剰"];
        let mut emitted = String::new();
        let mut stopped = None;

        for chunk in chunks {
            let step = filter.push_text(chunk);
            emitted.push_str(&step.emit);
            assert!(!emitted.contains('🛑'), "emoji prefix leaked: {emitted:?}");
            assert!(filter.buffered_chars() <= filter.max_holdback_chars());
            if step.stopped.is_some() {
                stopped = step.stopped;
                break;
            }
        }

        assert_eq!(emitted, "こんにちは 世界");
        assert_eq!(stopped, Some(StopReason::StopString(stop)));
        assert_eq!(filter.finish(), "");
    }

    #[test]
    fn overlapping_stop_strings_pick_earliest_match_consistently() {
        // Case 1: longer stop starts earlier than shorter suffix stop
        let mut f1 = StopHoldbackFilter::new(vec!["END".into(), "THE_END".into()], vec![]);
        let mut out1 = String::new();
        let s1 = f1.push_text("alpha THE_");
        out1.push_str(&s1.emit);
        assert_eq!(out1, "alpha ");
        assert!(s1.stopped.is_none());

        let s2 = f1.push_text("END trailing");
        out1.push_str(&s2.emit);
        assert_eq!(out1, "alpha ");
        assert_eq!(s2.stopped, Some(StopReason::StopString("THE_END".into())));

        // Case 2: same start offset, shorter prefix stop ("ab") beats ("abc")
        let mut f2 = StopHoldbackFilter::new(vec!["abc".into(), "ab".into()], vec![]);
        let step = f2.push_text("prefix_abc_suffix");
        assert_eq!(step.emit, "prefix_");
        assert_eq!(step.stopped, Some(StopReason::StopString("ab".into())));

        // Case 3: repeated self-overlapping prefix ("aaab")
        let mut f3 = StopHoldbackFilter::new(vec!["aaab".into()], vec![]);
        let mut out3 = String::new();
        for ch in ["a", "a", "a", "a", "a", "b", "z"] {
            let st = f3.push_text(ch);
            out3.push_str(&st.emit);
            if st.stopped.is_some() {
                assert_eq!(st.stopped, Some(StopReason::StopString("aaab".into())));
                break;
            }
        }
        // "aaaaab" -> "aa" + "aaab"
        assert_eq!(out3, "aa");
    }

    #[test]
    fn false_prefix_recovery_emits_held_chars_and_keeps_matching_tail() {
        let mut filter = StopHoldbackFilter::new(vec!["STOP".into()], vec![]);
        let mut emitted = String::new();

        // "ST" held back
        let s1 = filter.push_text("go ST");
        emitted.push_str(&s1.emit);
        assert_eq!(emitted, "go ");
        assert_eq!(filter.buffered_chars(), 2);

        // "A" breaks "ST" -> false-prefix recovery flushes "STA"
        let s2 = filter.push_text("A");
        emitted.push_str(&s2.emit);
        assert_eq!(emitted, "go STA");
        assert_eq!(filter.buffered_chars(), 0);

        // "STST" -> first "ST" released, second "ST" held back!
        let s3 = filter.push_text("STST");
        emitted.push_str(&s3.emit);
        assert_eq!(emitted, "go STAST");
        assert_eq!(filter.buffered_chars(), 2);

        // "OP" completes "STOP" cleanly
        let s4 = filter.push_text("OP!!!");
        emitted.push_str(&s4.emit);
        assert_eq!(emitted, "go STAST");
        assert_eq!(s4.stopped, Some(StopReason::StopString("STOP".into())));
    }

    #[test]
    fn eos_termination_flushes_pending_prefix_and_blocks_eos_text() {
        let mut filter =
            StopHoldbackFilter::new(vec!["<|user|>".into()], vec![154_820, 154_827, 154_829]);

        let s1 = filter.push_token_and_text(42, "Answer: <|us");
        assert_eq!(s1.emit, "Answer: ");
        assert!(s1.stopped.is_none());
        assert_eq!(filter.buffered_chars(), 4); // "<|us" held back

        // EOS token arrives before stop string completes -> flush "<|us", suppress EOS text
        let s2 = filter.push_token_and_text(154_827, "<|endoftext|>");
        assert_eq!(s2.emit, "<|us");
        assert_eq!(s2.stopped, Some(StopReason::EosToken(154_827)));
        assert!(filter.is_stopped());

        // Subsequent pushes after stop are no-ops
        let s3 = filter.push_token_and_text(99, "ignored");
        assert_eq!(s3.emit, "");
        assert_eq!(s3.stopped, Some(StopReason::EosToken(154_827)));
    }

    #[test]
    fn finish_flushes_buffered_partial_prefix_on_length_limit() {
        let mut filter = StopHoldbackFilter::new(vec!["###END###".into()], vec![1]);
        let s1 = filter.push_text("final text ###EN");
        assert_eq!(s1.emit, "final text ");
        assert!(s1.stopped.is_none());
        assert_eq!(filter.buffered_chars(), 5);

        let tail = filter.finish();
        assert_eq!(tail, "###EN");
        assert_eq!(filter.buffered_chars(), 0);
    }

    #[test]
    fn empty_stop_list_streams_immediately_and_guards_eos() {
        let mut filter = StopHoldbackFilter::new(vec!["".into()], vec![106]);
        assert_eq!(filter.max_holdback_chars(), 0);
        let s1 = filter.push_token_and_text(5, "hello");
        assert_eq!(s1.emit, "hello");
        assert!(s1.stopped.is_none());

        let s2 = filter.push_token_and_text(106, "<end_of_turn>");
        assert_eq!(s2.emit, "");
        assert_eq!(s2.stopped, Some(StopReason::EosToken(106)));
    }
}
