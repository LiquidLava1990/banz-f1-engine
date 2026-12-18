//! DeepSeek V4.1 1214 tool calls in generated text.
//!
//! The 1214 writes tool calls as one DSML block:
//! `<｜DSML｜ calls>` then per call `<｜DSML｜ invoke name="N">` with
//! `<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>` lines.
//! [`DsmlTranslator`] rewrites each complete block into the JSON `<tool_call>` form the server's
//! `StreamingTagParser` already streams, and passes all other text through unchanged.

use serde_json::{Map, Value, json};

pub const CALLS_OPEN: &str = "<｜DSML｜ calls>";
pub const CALLS_CLOSE: &str = "</｜DSML｜ calls>";
const INVOKE_OPEN: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
const PARAM_OPEN: &str = "<｜DSML｜ parameter name=\"";
const PARAM_CLOSE: &str = "</｜DSML｜ parameter>";

/// Streaming rewrite of DSML call blocks; holds back only a possible partial `CALLS_OPEN`.
#[derive(Clone, Debug, Default)]
pub struct DsmlTranslator {
    buf: String,
    in_block: bool,
}

impl DsmlTranslator {
    pub fn push(&mut self, piece: &str) -> String {
        self.buf.push_str(piece);
        let mut out = String::new();
        loop {
            let marker = if self.in_block { CALLS_CLOSE } else { CALLS_OPEN };
            let Some(pos) = self.buf.find(marker) else { break };
            let head: String = self.buf.drain(..pos + marker.len()).collect();
            let body = &head[..pos];
            if self.in_block {
                out.push_str(&translate_block(body));
            } else {
                out.push_str(body);
            }
            self.in_block = !self.in_block;
        }
        if !self.in_block {
            let keep = partial_prefix_len(&self.buf, CALLS_OPEN);
            let cut = self.buf.len() - keep;
            out.extend(self.buf.drain(..cut));
        }
        out
    }

    /// End of generation: an unclosed block goes out as an unterminated `<tool_call>` so the stream
    /// parser reports it as incomplete instead of showing raw DSML.
    pub fn finish(&mut self) -> String {
        let rest = std::mem::take(&mut self.buf);
        if std::mem::take(&mut self.in_block) {
            format!("<tool_call>{rest}")
        } else {
            rest
        }
    }

    pub fn in_block(&self) -> bool {
        self.in_block
    }
}

/// Longest suffix of `text` that is a proper prefix of `marker`, on char boundaries.
fn partial_prefix_len(text: &str, marker: &str) -> usize {
    text.char_indices()
        .map(|(i, _)| i)
        .find(|&i| marker.starts_with(&text[i..]) && text.len() - i < marker.len())
        .map_or(0, |i| text.len() - i)
}

/// One block's calls as JSON `<tool_call>` elements; a malformed block stays as its raw text.
pub fn translate_block(block: &str) -> String {
    match parse_calls(block) {
        Some(calls) if !calls.is_empty() => calls
            .into_iter()
            .map(|call| format!("<tool_call>{call}</tool_call>"))
            .collect(),
        _ => format!("{CALLS_OPEN}{block}{CALLS_CLOSE}"),
    }
}

/// Parses every invoke of a block into `{"name": N, "arguments": {...}}`.
pub fn parse_calls(block: &str) -> Option<Vec<Value>> {
    let mut calls = Vec::new();
    let mut rest = block;
    while let Some(start) = rest.find(INVOKE_OPEN) {
        let after = &rest[start + INVOKE_OPEN.len()..];
        let (name, after) = after.split_once("\">")?;
        let end = after.find(INVOKE_CLOSE)?;
        let arguments = parse_parameters(&after[..end])?;
        calls.push(json!({"name": name, "arguments": arguments}));
        rest = &after[end + INVOKE_CLOSE.len()..];
    }
    rest.trim().is_empty().then_some(calls)
}

fn parse_parameters(body: &str) -> Option<Map<String, Value>> {
    let mut args = Map::new();
    let mut rest = body;
    while let Some(start) = rest.find(PARAM_OPEN) {
        let after = &rest[start + PARAM_OPEN.len()..];
        let (key, after) = after.split_once("\" string=\"")?;
        let (is_string, after) = after.split_once("\">")?;
        let end = after.find(PARAM_CLOSE)?;
        args.insert(key.to_owned(), parameter_value(&after[..end], is_string == "true"));
        rest = &after[end + PARAM_CLOSE.len()..];
    }
    Some(args)
}

/// `string="false"` values are JSON; one that does not parse is kept as text, never dropped.
fn parameter_value(raw: &str, is_string: bool) -> Value {
    if is_string {
        return Value::String(raw.to_owned());
    }
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">東京 \"SF\"</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"clock\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

    fn whole(pieces: &[&str]) -> String {
        let mut t = DsmlTranslator::default();
        let mut out: String = pieces.iter().map(|p| t.push(p)).collect();
        out.push_str(&t.finish());
        out
    }

    fn calls_of(out: &str) -> Vec<Value> {
        out.split("<tool_call>")
            .skip(1)
            .map(|s| serde_json::from_str(s.split("</tool_call>").next().unwrap()).unwrap())
            .collect()
    }

    #[test]
    fn block_becomes_json_tool_calls_with_typed_arguments() {
        let out = whole(&["Checking.", BLOCK]);
        assert!(out.starts_with("Checking.\n\n<tool_call>"));
        let calls = calls_of(&out);
        assert_eq!(calls[0], json!({"name": "get_weather", "arguments": {"city": "東京 \"SF\"", "days": 3}}));
        assert_eq!(calls[1], json!({"name": "clock", "arguments": {}}));
    }

    #[test]
    fn output_is_chunk_invariant_including_split_multibyte_markers() {
        let text = format!("Answer first.{BLOCK}");
        let reference = whole(&[&text]);
        let chars: Vec<char> = text.chars().collect();
        for size in [1, 2, 3, 5, 11] {
            let pieces: Vec<String> = chars.chunks(size).map(|c| c.iter().collect()).collect();
            let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
            assert_eq!(whole(&refs), reference, "chunk size {size}");
        }
    }

    #[test]
    fn plain_text_and_lookalikes_pass_through() {
        assert_eq!(whole(&["no tools here ｜DSML｜ literal <｜DSML｜ call"]), "no tools here ｜DSML｜ literal <｜DSML｜ call");
        let mut t = DsmlTranslator::default();
        assert_eq!(t.push("abc<｜DS"), "abc");
        assert_eq!(t.push("x"), "<｜DSx");
    }

    #[test]
    fn malformed_block_stays_visible_and_unclosed_block_is_incomplete() {
        let bad = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">oops</｜DSML｜ calls>";
        assert_eq!(whole(&[bad]), bad);
        let mut t = DsmlTranslator::default();
        assert_eq!(t.push("<｜DSML｜ calls>\n<｜DSML｜ invoke"), "");
        assert!(t.in_block());
        assert!(t.finish().starts_with("<tool_call>"));
    }

    #[test]
    fn non_json_value_is_kept_as_text() {
        assert_eq!(parameter_value("not json", false), json!("not json"));
        assert_eq!(parameter_value("[1, true]", false), json!([1, true]));
    }
}
