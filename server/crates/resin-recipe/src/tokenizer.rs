mod bytes;
mod trace;
pub use bytes::TokenBytes;

use std::sync::Arc;

pub use tokenizers::Tokenizer;

use crate::{AttributedText, Decoder, Error};

/// Sliding token buffer compaction threshold (`R57-14`): keep detokenization strictly O(1)
/// per token across arbitrarily long streams (32K+ tokens) and large batched pushes.
const SLIDING_COMPACT_THRESHOLD: usize = 64;
const SLIDING_ANCHOR_TOKENS: usize = 16;

/// Hugging Face's streaming decoder with owned state and a shared tokenizer.
///
/// Retains the context needed by the tokenizer's decoder and incomplete UTF-8,
/// rather than decoding the accumulated response on every update.
pub struct TokenizerDecoder {
    tokenizer: Arc<Tokenizer>,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    trace: Option<trace::Trace>,
}

impl TokenizerDecoder {
    pub fn new(tokenizer: Arc<Tokenizer>) -> Result<Self, Error> {
        let trace = trace::Trace::new(&tokenizer)?;
        Ok(Self {
            tokenizer,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            trace: Some(trace),
        })
    }

    /// Creates a zero-trace streaming decoder for hot-path text detokenization (`R57-14`).
    ///
    /// Skips `Trace::new` (`serde_json::to_value(decoder)` and special-token `HashSet` build),
    /// avoids per-token `Vec<TokenSpan>` allocation, and compacts its sliding `ids` window
    /// whenever it exceeds 64 tokens so streaming detokenization stays O(1) per token.
    pub fn new_text_only(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            tokenizer,
            ids: Vec::with_capacity(SLIDING_ANCHOR_TOKENS),
            prefix: String::new(),
            prefix_index: 0,
            trace: None,
        }
    }

    /// Fast zero-trace single-token streaming detokenizer (`R57-14`).
    pub fn push_text_only(&mut self, token_id: u32) -> Result<String, Error> {
        self.push_text_slice_only(&[token_id])
    }

    /// Fast zero-trace slice streaming detokenizer (`R57-14`).
    pub fn push_text_slice_only(&mut self, ids: &[u32]) -> Result<String, Error> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        if ids.len() <= SLIDING_COMPACT_THRESHOLD {
            return self.step_decode_sliding(ids);
        }
        // Process oversized batches in bounded sub-chunks so `self.ids` stays O(1) even when
        // a batch boundary lands in the middle of a multi-byte UTF-8 sequence.
        let mut out = String::new();
        let mut offset = 0;
        let max_subchunk = SLIDING_COMPACT_THRESHOLD / 2;
        while offset < ids.len() {
            let mut end = (offset + max_subchunk).min(ids.len());
            if end - offset > 4 {
                let probe = self
                    .tokenizer
                    .decode(&ids[offset..end], false)
                    .map_err(|error| Error::new(error.to_string()))?;
                if probe.ends_with('\u{FFFD}') {
                    for back in 1..=3usize {
                        let cand = end - back;
                        let cand_text = self
                            .tokenizer
                            .decode(&ids[offset..cand], false)
                            .map_err(|error| Error::new(error.to_string()))?;
                        if !cand_text.ends_with('\u{FFFD}') {
                            end = cand;
                            break;
                        }
                    }
                }
            }
            let piece = self.step_decode_sliding(&ids[offset..end])?;
            out.push_str(&piece);
            offset = end;
        }
        Ok(out)
    }

    /// Flushes any trailing buffered tokens (such as incomplete UTF-8 bytes) without trace spans.
    pub fn finish_text_only(&mut self) -> Result<String, Error> {
        self.finish_text()
    }

    /// Returns the number of tokens currently retained in the sliding decode buffer.
    pub fn buffered_token_count(&self) -> usize {
        self.ids.len()
    }

    fn compact_sliding_window(&mut self) -> Result<bool, Error> {
        if self.ids.len() < SLIDING_COMPACT_THRESHOLD {
            return Ok(false);
        }
        let base_drop = self.ids.len() - SLIDING_ANCHOR_TOKENS;
        let mut chosen_drop = base_drop;
        let mut chosen_prefix = self
            .tokenizer
            .decode(&self.ids[chosen_drop..], false)
            .map_err(|error| Error::new(error.to_string()))?;
        // Avoid splitting a leading multi-byte UTF-8 sequence (at most 4 byte-level tokens).
        if chosen_prefix.starts_with('\u{FFFD}') {
            for back in 1..=3usize {
                if let Some(cand_drop) = base_drop.checked_sub(back) {
                    let cand_prefix = self
                        .tokenizer
                        .decode(&self.ids[cand_drop..], false)
                        .map_err(|error| Error::new(error.to_string()))?;
                    if !cand_prefix.starts_with('\u{FFFD}') {
                        chosen_drop = cand_drop;
                        chosen_prefix = cand_prefix;
                        break;
                    }
                }
            }
        }
        if chosen_prefix.ends_with('\u{FFFD}') {
            return Ok(false);
        }
        self.ids.drain(..chosen_drop);
        if self.ids.capacity() > SLIDING_COMPACT_THRESHOLD * 4 {
            self.ids.shrink_to(SLIDING_COMPACT_THRESHOLD);
        }
        self.prefix = chosen_prefix;
        self.prefix_index = self.ids.len();
        Ok(true)
    }

    fn step_decode_sliding(&mut self, ids: &[u32]) -> Result<String, Error> {
        if self.prefix.is_empty() && !self.ids.is_empty() {
            let new_prefix = self
                .tokenizer
                .decode(&self.ids, false)
                .map_err(|error| Error::new(error.to_string()))?;
            if !new_prefix.ends_with('\u{FFFD}') {
                self.prefix = new_prefix;
                self.prefix_index = self.ids.len();
            }
        }

        self.ids.extend_from_slice(ids);
        let string = self
            .tokenizer
            .decode(&self.ids, false)
            .map_err(|error| Error::new(error.to_string()))?;

        if string.len() > self.prefix.len() && !string.ends_with('\u{FFFD}') {
            if !string.starts_with(&self.prefix) {
                return Err(Error::new("decoded output is not prefix-stable"));
            }
            let new_text = string[self.prefix.len()..].to_owned();
            if self.prefix_index > 0 {
                self.ids.drain(..self.prefix_index);
                if !self.compact_sliding_window()? {
                    self.prefix = self
                        .tokenizer
                        .decode(&self.ids, false)
                        .map_err(|error| Error::new(error.to_string()))?;
                    self.prefix_index = self.ids.len();
                }
            } else if !self.compact_sliding_window()? {
                // `self.ids` still matches `string`; reuse it directly without a second decode.
                self.prefix = string;
                self.prefix_index = self.ids.len();
            }
            Ok(new_text)
        } else {
            if !string.ends_with('\u{FFFD}') {
                let _ = self.compact_sliding_window()?;
            }
            Ok(String::new())
        }
    }

    fn push_text(&mut self, ids: &[u32]) -> Result<String, Error> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        self.step_decode_sliding(ids)
    }

    fn finish_text(&mut self) -> Result<String, Error> {
        let text = self
            .tokenizer
            .decode(&self.ids, false)
            .map_err(|error| Error::new(error.to_string()))?;
        let suffix = text
            .strip_prefix(&self.prefix)
            .ok_or_else(|| Error::new("decoded output is not prefix-stable"))?
            .to_owned();
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        Ok(suffix)
    }
}

impl Decoder for TokenizerDecoder {
    fn push(&mut self, ids: &[u32], token_start: u32) -> Result<AttributedText, Error> {
        if self.trace.is_none() {
            self.trace = Some(trace::Trace::new(&self.tokenizer)?);
        }
        let tokenizer = &self.tokenizer;
        self.trace
            .as_mut()
            .expect("trace initialized above")
            .push(tokenizer, ids, token_start)?;
        let text = self.push_text(ids)?;
        self.trace
            .as_mut()
            .expect("trace initialized above")
            .output(text)
    }

    fn finish(&mut self) -> Result<AttributedText, Error> {
        let text = self.finish_text()?;
        let result = if let Some(trace) = self.trace.as_mut() {
            trace.output(text)
        } else {
            Ok(AttributedText {
                text,
                spans: Vec::new(),
            })
        };
        self.reset();
        result
    }

    fn reset(&mut self) {
        if let Some(trace) = self.trace.as_mut() {
            trace.clear();
        }
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
    }
}
