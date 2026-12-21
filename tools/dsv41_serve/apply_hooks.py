"""Apply the P3 DeepSeek V4.1 1214 serve hooks to a server tree (exact unique replacements, idempotent).

Usage: python3 -I apply_hooks.py SERVER_DIR
"""

import sys
from pathlib import Path

RENDER_OLD = """    } else if mt.starts_with("deepseek") {
        let mut prompt = Prompt::new();"""
RENDER_NEW = """    } else if mt.starts_with(crate::dsv41_serve::MODEL_TYPE_PREFIX) {
        crate::dsv41_serve::render(req)
    } else if mt.starts_with("deepseek") {
        let mut prompt = Prompt::new();"""
FORMAT_OLD = """    } else if is_qwen4_spec(spec) {
        ToolCallFormat::QwenXml
    } else {"""
FORMAT_NEW = """    } else if is_qwen4_spec(spec) {
        ToolCallFormat::QwenXml
    } else if crate::dsv41_serve::is_dsv41_spec(spec) {
        ToolCallFormat::Json
    } else {"""
PARSER_OLD = "    let mut tag_parser = StreamingTagParser::with_tools(job.request.tools.clone(), tc_format);\n"
PARSER_NEW = PARSER_OLD + """    if crate::dsv41_serve::is_dsv41_spec(&spec) && tc_format != ToolCallFormat::Disabled {
        tag_parser.enable_dsml();
    }
"""
FIELD_OLD = "    next_tool_index: usize,\n}\n\nimpl StreamingTagParser {"
FIELD_NEW = ("    next_tool_index: usize,\n    /// DeepSeek V4.1 DSML call blocks rewritten to JSON `<tool_call>` text (`enable_dsml`).\n"
             "    dsml: Option<crate::dsv41_dsml::DsmlTranslator>,\n}\n\nimpl StreamingTagParser {")
INIT_OLD = "            next_tool_index: 0,\n        }\n    }"
INIT_NEW = "            next_tool_index: 0,\n            dsml: None,\n        }\n    }"
PUSH_OLD = """    pub fn push(&mut self, piece: &str) -> Vec<ParsedStreamDelta> {
        let mut out = self.flush_pending_thinking();"""
PUSH_NEW = """    /// Reads DeepSeek V4.1 DSML tool call blocks (see `dsv41_dsml`).
    pub fn enable_dsml(&mut self) {
        self.dsml = Some(crate::dsv41_dsml::DsmlTranslator::default());
    }

    pub fn push(&mut self, piece: &str) -> Vec<ParsedStreamDelta> {
        if let Some(mut dsml) = self.dsml.take() {
            let translated = dsml.push(piece);
            let out = self.push(&translated);
            self.dsml = Some(dsml);
            return out;
        }
        let mut out = self.flush_pending_thinking();"""
FINISH_OLD = "    pub fn finish(&mut self) -> Vec<ParsedStreamDelta> {\n"
FINISH_NEW = FINISH_OLD + """        if let Some(mut dsml) = self.dsml.take() {
            let rest = dsml.finish();
            let mut out = self.push(&rest);
            out.extend(self.finish());
            return out;
        }
"""
LIB_OLD = "pub mod curve_k;\n"
LIB_NEW = ("pub mod curve_k;\npub mod dsv41_dsml;\n#[cfg(test)]\nmod dsv41_hook_tests;\n"
           "pub mod dsv41_serve;\npub mod dsv41_vision;\n")

EDITS = {
    "src/http_server.rs": [(RENDER_OLD, RENDER_NEW), (FORMAT_OLD, FORMAT_NEW), (PARSER_OLD, PARSER_NEW)],
    "src/runner_bridge.rs": [(FIELD_OLD, FIELD_NEW), (INIT_OLD, INIT_NEW), (PUSH_OLD, PUSH_NEW), (FINISH_OLD, FINISH_NEW)],
    "src/lib.rs": [(LIB_OLD, LIB_NEW)],
}


def apply(text, old, new, where):
    if new in text:
        return text
    count = text.count(old)
    if count != 1:
        raise SystemExit("hook anchor found %d times in %s (want 1):\n%s" % (count, where, old))
    return text.replace(old, new)


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: apply_hooks.py SERVER_DIR")
    root = Path(argv[1])
    for rel, pairs in EDITS.items():
        path = root / rel
        text = path.read_text(encoding="utf-8")
        for old, new in pairs:
            text = apply(text, old, new, rel)
        path.write_bytes(text.encode("utf-8"))
        print("hooked", rel)


if __name__ == "__main__":
    main(sys.argv)
