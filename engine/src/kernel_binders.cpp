// banz::binders layers 1 and 2: kernel signature parser, generated layout registry, named-argument
// packer and the launch blob. See banz/kernel_binders.hpp.
#include "banz/kernel_binders.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace banz::binders {
namespace {

// ---------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------

std::string trim(std::string_view s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string_view::npos) return {};
    const auto e = s.find_last_not_of(" \t\r\n");
    return std::string(s.substr(b, e - b + 1u));
}

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

// Replaces comments with spaces, keeping newlines so line numbers survive.
std::string strip_comments(std::string_view in) {
    std::string out(in);
    size_t i = 0;
    while (i + 1u < out.size()) {
        if (out[i] == '/' && out[i + 1u] == '/') {
            while (i < out.size() && out[i] != '\n') out[i++] = ' ';
        } else if (out[i] == '/' && out[i + 1u] == '*') {
            const size_t end  = out.find("*/", i + 2u);
            const size_t stop = (end == std::string::npos) ? out.size() : end + 2u;
            for (; i < stop; ++i) {
                if (out[i] != '\n') out[i] = ' ';
            }
        } else {
            ++i;
        }
    }
    return out;
}

bool read_file(const std::string& path, std::string& text) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    text = ss.str();
    return true;
}

std::string dir_of(const std::string& tag) {
    const auto slash = tag.rfind('/');
    return (slash == std::string::npos) ? std::string() : tag.substr(0, slash + 1u);
}

// ---------------------------------------------------------------------------
// Mini preprocessor: keeps the lines active for one define set, with their origin
// ---------------------------------------------------------------------------

struct SrcLine {
    std::string text;
    std::string file;
    uint32_t    line = 0u;
};

struct Frame {
    bool parent_active = true;
    bool taken         = false; // some branch of this #if chain was active
    bool active        = true;
};

struct Preproc {
    std::map<std::string, long> defines; // macro -> integer value (1 when defined without a value)
    std::vector<Frame>          stack;
    IncludeLoader               loader;
    std::vector<SrcLine>        out;
    std::string                 error;

    bool active() const { return stack.empty() || stack.back().active; }
    bool error_out(const std::string& msg) {
        error = msg;
        return false;
    }
    void define(const std::string& name_value) {
        const auto eq = name_value.find('=');
        const std::string name = trim(name_value.substr(0, eq));
        const std::string val  = (eq == std::string::npos) ? std::string() : trim(name_value.substr(eq + 1u));
        char* end = nullptr;
        const long v = val.empty() ? 1L : std::strtol(val.c_str(), &end, 0);
        defines[name] = (val.empty() || (end && *end == '\0')) ? v : 1L;
    }
};

// Pure integer evaluator for #if lines (no code runs): defined(X), defined X, macros (undefined -> 0),
// integer literals, ! unary -, * + -, < <= > >= == !=, && ||, parentheses.
class CondParser {
public:
    CondParser(const Preproc& pp, std::string_view s) : pp_(pp), s_(s) {}
    bool evaluate(long& v) {
        v = logic_or();
        skip();
        return ok_ && i_ == s_.size();
    }

private:
    const Preproc&   pp_;
    std::string_view s_;
    size_t           i_  = 0;
    bool             ok_ = true;

    void skip() {
        while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
    }
    bool take(std::string_view tok) {
        skip();
        if (s_.substr(i_, tok.size()) != tok) return false;
        i_ += tok.size();
        return true;
    }
    std::string ident() {
        skip();
        const size_t b = i_;
        while (i_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[i_])) || s_[i_] == '_')) ++i_;
        return std::string(s_.substr(b, i_ - b));
    }
    long logic_or() {
        long v = logic_and();
        while (take("||")) v = (logic_and() != 0 || v != 0) ? 1 : 0;
        return v;
    }
    long logic_and() {
        long v = compare();
        while (take("&&")) v = (compare() != 0 && v != 0) ? 1 : 0;
        return v;
    }
    long compare() {
        long v = additive();
        for (;;) {
            if (take("==")) v = (v == additive());
            else if (take("!=")) v = (v != additive());
            else if (take("<=")) v = (v <= additive());
            else if (take(">=")) v = (v >= additive());
            else if (take("<")) v = (v < additive());
            else if (take(">")) v = (v > additive());
            else return v;
        }
    }
    long additive() {
        long v = unary();
        for (;;) {
            if (take("+")) v += unary();
            else if (take("-")) v -= unary();
            else if (take("*")) v *= unary();
            else return v;
        }
    }
    long unary() {
        if (take("!")) return unary() == 0 ? 1 : 0;
        if (take("-")) return -unary();
        return primary();
    }
    long primary() {
        if (take("(")) {
            const long v = logic_or();
            ok_ = ok_ && take(")");
            return v;
        }
        skip();
        if (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) return number();
        const std::string id = ident();
        if (id.empty()) {
            ok_ = false;
            return 0;
        }
        if (id != "defined") return pp_.defines.count(id) ? pp_.defines.at(id) : 0;
        const bool paren = take("(");
        const std::string name = ident();
        ok_ = ok_ && !name.empty() && (!paren || take(")"));
        return pp_.defines.count(name) ? 1 : 0;
    }
    long number() {
        size_t used = 0;
        const long v = std::stol(std::string(s_.substr(i_)), &used, 0);
        i_ += used;
        while (i_ < s_.size() && (s_[i_] == 'u' || s_[i_] == 'U' || s_[i_] == 'l' || s_[i_] == 'L')) ++i_;
        return v;
    }
};

bool eval_condition(const Preproc& pp, const std::string& expr, bool& value) {
    long v = 0;
    CondParser p(pp, expr);
    if (!p.evaluate(v)) return false;
    value = v != 0;
    return true;
}

void push_if(Preproc& pp, bool cond) {
    Frame f;
    f.parent_active = pp.active();
    f.active        = f.parent_active && cond;
    f.taken         = cond;
    pp.stack.push_back(f);
}

bool handle_branch(Preproc& pp, const std::string& kw, const std::string& rest) {
    if (pp.stack.empty()) return pp.error_out("#" + kw + " without #if");
    bool cond = true;
    if (kw == "elif" && !eval_condition(pp, rest, cond)) return pp.error_out("unsupported #elif " + rest);
    Frame& f = pp.stack.back();
    f.active = f.parent_active && !f.taken && cond;
    f.taken  = f.taken || cond;
    return true;
}

bool preprocess(Preproc& pp, std::string_view text, const std::string& file, int depth);

bool handle_include(Preproc& pp, const std::string& rest, const std::string& file, int depth) {
    const auto q0 = rest.find('"');
    const auto q1 = (q0 == std::string::npos) ? q0 : rest.find('"', q0 + 1u);
    if (q1 == std::string::npos) return true; // <system> includes carry no kernel signature
    const std::string name = rest.substr(q0 + 1u, q1 - q0 - 1u);
    const bool is_c = name.size() > 2u && name.compare(name.size() - 2u, 2u, ".c") == 0;
    if (!is_c || !pp.loader) return true;
    std::string inc;
    if (!pp.loader(name, inc)) return pp.error_out("cannot read included source " + name);
    return preprocess(pp, inc, dir_of(file) + name, depth + 1);
}

bool handle_conditional(Preproc& pp, const std::string& kw, const std::string& rest, const std::string& first) {
    bool cond = false;
    if (kw == "ifdef" || kw == "ifndef") {
        push_if(pp, (pp.defines.count(first) > 0u) == (kw == "ifdef"));
        return true;
    }
    if (kw == "if") {
        if (!eval_condition(pp, rest, cond)) return pp.error_out("unsupported #if " + rest);
        push_if(pp, cond);
        return true;
    }
    if (kw == "elif" || kw == "else") return handle_branch(pp, kw, rest);
    if (pp.stack.empty()) return pp.error_out("#endif without #if");
    pp.stack.pop_back();
    return true;
}

bool is_ident_char(char c) noexcept {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
}

// `line` is trimmed and starts with '#'.
bool handle_directive(Preproc& pp, const std::string& line, const std::string& file, int depth) {
    size_t i = line.find_first_not_of(" \t", 1u);
    if (i == std::string::npos) return true;
    const size_t kw_end = std::find_if_not(line.begin() + static_cast<long>(i), line.end(), is_ident_char) -
                          line.begin();
    const std::string kw    = line.substr(i, kw_end - i);
    const std::string rest  = trim(line.substr(kw_end));
    const std::string first = rest.substr(0, rest.find_first_of(" \t("));
    static const std::set<std::string> cond_kw{"ifdef", "ifndef", "if", "elif", "else", "endif"};
    if (cond_kw.count(kw) > 0u) return handle_conditional(pp, kw, rest, first);
    if (!pp.active()) return true;
    if (kw == "define") pp.define(first + "=" + trim(rest.substr(first.size())));
    if (kw == "undef") pp.defines.erase(first);
    if (kw == "include") return handle_include(pp, rest, file, depth);
    return true;
}

bool preprocess(Preproc& pp, std::string_view text, const std::string& file, int depth) {
    if (depth > 4) return pp.error_out("#include nesting deeper than 4 at " + file);
    const std::string clean = strip_comments(text);
    std::istringstream in(clean);
    std::string line;
    uint32_t no = 0u;
    while (std::getline(in, line)) {
        ++no;
        while (!line.empty()) {
            if (line.back() == '\r') line.pop_back();
            if (line.empty() || line.back() != '\\') break;
            line.pop_back();
            std::string next_line;
            if (!std::getline(in, next_line)) break;
            ++no;
            line += next_line;
        }
        const std::string t = trim(line);
        if (!t.empty() && t[0] == '#') {
            if (!handle_directive(pp, t, file, depth)) return false;
            continue;
        }
        if (pp.active()) pp.out.push_back(SrcLine{line, file, no});
    }
    return true;
}

// ---------------------------------------------------------------------------
// Signature parsing
// ---------------------------------------------------------------------------

bool parse_param(const std::string& decl, KernelArg& arg, std::string* err) {
    std::istringstream ws(decl);
    std::vector<std::string> toks;
    for (std::string w; ws >> w;) toks.push_back(w);
    if (toks.size() < 2u) return fail(err, "malformed parameter '" + decl + "'");
    arg.name = toks.back();
    toks.pop_back();
    std::string type;
    for (const auto& t : toks) type += (type.empty() ? "" : " ") + t;
    static const std::map<std::string, ArgType> kTypes{
        {"tensor", ArgType::Tensor},       {"float", ArgType::Float},    {"int", ArgType::Int},
        {"int32_t", ArgType::Int},         {"signed int", ArgType::Int}, {"unsigned int", ArgType::Uint},
        {"unsigned", ArgType::Uint},       {"uint32_t", ArgType::Uint}};
    const auto it = kTypes.find(type);
    if (it == kTypes.end()) return fail(err, "unsupported parameter type '" + type + "' for " + arg.name);
    arg.type = it->second;
    return true;
}

bool split_params(const std::string& body, std::vector<KernelArg>& args, std::string* err) {
    std::istringstream in(body);
    for (std::string decl; std::getline(in, decl, ',');) {
        const std::string t = trim(decl);
        if (t.empty() || t == "void") continue;
        KernelArg a;
        if (!parse_param(t, a, err)) return false;
        args.push_back(std::move(a));
    }
    return true;
}

// Position of the '(' of `void main (` in `s`, or npos.
size_t find_main_open(const std::string& s) {
    for (size_t pos = s.find("main"); pos != std::string::npos; pos = s.find("main", pos + 4u)) {
        const bool left_ok  = pos == 0u || !is_ident_char(s[pos - 1u]);
        const bool right_ok = pos + 4u >= s.size() || !is_ident_char(s[pos + 4u]);
        const size_t open   = s.find_first_not_of(" \t\r\n", pos + 4u);
        if (!left_ok || !right_ok || open == std::string::npos || s[open] != '(') continue;
        const size_t prev_end = s.find_last_not_of(" \t\r\n", pos == 0u ? 0u : pos - 1u);
        if (prev_end != std::string::npos && prev_end >= 3u && s.compare(prev_end - 3u, 4u, "void") == 0) {
            return open;
        }
    }
    return std::string::npos;
}

// Joins the preprocessed lines and locates `void main(` and its closing parenthesis.
bool extract_signature(const std::vector<SrcLine>& lines, std::string& body, const SrcLine*& at,
                       std::string* err) {
    std::string joined;
    std::vector<size_t> starts;
    for (const auto& l : lines) {
        starts.push_back(joined.size());
        joined += l.text + "\n";
    }
    const size_t open = find_main_open(joined);
    if (open == std::string::npos) return fail(err, "no void main(...) signature");
    const size_t close = joined.find(')', open);
    if (close == std::string::npos) return fail(err, "unterminated void main(...) signature");
    body = joined.substr(open + 1u, close - open - 1u);
    const auto it = std::upper_bound(starts.begin(), starts.end(), open);
    at = &lines[static_cast<size_t>(std::distance(starts.begin(), it)) - 1u];
    return true;
}

// ---------------------------------------------------------------------------
// Tree scan: kernel sources plus CMake variant ELFs
// ---------------------------------------------------------------------------

struct VariantSpec {
    std::string              name;
    std::string              source_stem;
    std::vector<std::string> defines;
};

// `banz_decode_variant(<elf name> <source stem> [-DX[=V] | other flags]...)` calls of the CMake file.
std::vector<VariantSpec> cmake_variants(const std::string& cmake_text) {
    static const std::string kCall = "banz_decode_variant(";
    std::vector<VariantSpec> out;
    for (size_t pos = cmake_text.find(kCall); pos != std::string::npos; pos = cmake_text.find(kCall, pos + 1u)) {
        const bool definition = pos >= 9u && cmake_text.compare(pos - 9u, 9u, "function(") == 0;
        const size_t close = cmake_text.find(')', pos);
        if (definition || close == std::string::npos) continue;
        std::istringstream in(cmake_text.substr(pos + kCall.size(), close - pos - kCall.size()));
        std::vector<std::string> toks;
        for (std::string t; in >> t;) toks.push_back(t);
        if (toks.size() < 2u || toks[0].find('$') != std::string::npos) continue;
        VariantSpec v{toks[0], toks[1], {}};
        for (size_t i = 2; i < toks.size(); ++i) {
            if (toks[i].rfind("-D", 0) == 0) v.defines.push_back(toks[i].substr(2));
        }
        out.push_back(std::move(v));
    }
    return out;
}

bool parse_tree_file(const std::string& root, const std::string& rel, const std::string& kernel,
                     const std::vector<std::string>& defines, KernelArgLayout& out, std::string* err) {
    std::string text;
    if (!read_file(root + "/" + rel, text)) return fail(err, "cannot read " + rel);
    const std::string dir = root + "/" + dir_of(rel);
    const IncludeLoader loader = [dir](const std::string& name, std::string& inc) {
        return read_file(dir + name, inc);
    };
    return parse_kernel_source(kernel, rel, text, defines, loader, out, err);
}

void scan_dir(const std::string& root, const std::string& sub, std::map<std::string, std::string>& stems) {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(root + "/" + sub, ec)) {
        if (e.path().extension() == ".c") stems[e.path().stem().string()] = sub + "/" + e.path().filename().string();
    }
}

bool same_args(const KernelArgLayout& a, const KernelArgLayout& b) {
    return std::equal(a.args.begin(), a.args.end(), b.args.begin(), b.args.end(),
                      [](const KernelArg& x, const KernelArg& y) { return x.name == y.name && x.type == y.type; });
}

// One ELF name built in alternative CMake branches keeps its first layout when every branch has the same
// signature; branches with different signatures make the name ambiguous, which is reported.
void dedupe_variants(std::vector<KernelArgLayout>& v, std::vector<std::string>* problems) {
    std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.kernel < b.kernel; });
    std::vector<KernelArgLayout> out;
    for (auto& l : v) {
        if (out.empty() || out.back().kernel != l.kernel) {
            out.push_back(std::move(l));
        } else if (!same_args(out.back(), l) && problems) {
            problems->push_back("ELF " + l.kernel + " is built with different signatures in CMake branches");
        }
    }
    v = std::move(out);
}

} // namespace

const char* arg_type_name(ArgType t) noexcept {
    switch (t) {
        case ArgType::Tensor: return "tensor";
        case ArgType::Int: return "int";
        case ArgType::Uint: return "unsigned int";
        case ArgType::Float: return "float";
    }
    return "?";
}

uint32_t KernelArgLayout::tensor_count() const noexcept {
    return static_cast<uint32_t>(
        std::count_if(args.begin(), args.end(), [](const KernelArg& a) { return a.type == ArgType::Tensor; }));
}

uint32_t KernelArgLayout::scalar_count() const noexcept {
    return static_cast<uint32_t>(args.size()) - tensor_count();
}

bool parse_kernel_source(const std::string& kernel, const std::string& source_tag, std::string_view text,
                         const std::vector<std::string>& defines, const IncludeLoader& include_loader,
                         KernelArgLayout& out, std::string* err) {
    Preproc pp;
    for (const auto& d : defines) pp.define(d);
    pp.loader = include_loader;
    if (!preprocess(pp, text, source_tag, 0)) return fail(err, kernel + ": " + pp.error);
    std::string body;
    const SrcLine* at = nullptr;
    std::string why;
    if (!extract_signature(pp.out, body, at, &why)) return fail(err, kernel + ": " + why);
    std::vector<KernelArg> args;
    if (!split_params(body, args, &why)) return fail(err, kernel + ": " + why);
    if (args.empty()) return fail(err, kernel + ": void main() has no arguments");
    out.kernel  = kernel;
    out.source  = at->file + ":" + std::to_string(at->line);
    out.defines = defines;
    std::sort(out.defines.begin(), out.defines.end());
    out.args = std::move(args);
    return true;
}

bool scan_kernel_tree(const std::string& root, std::vector<KernelArgLayout>& out,
                      std::vector<std::string>* problems) {
    std::map<std::string, std::string> stems; // kernel stem -> relative source path
    scan_dir(root, "kernels/src", stems);
    scan_dir(root, "tpc_kernels", stems);
    if (stems.empty()) {
        if (problems) problems->push_back("no kernel sources under " + root);
        return false;
    }
    std::string cmake;
    read_file(root + "/CMakeLists.txt", cmake);
    std::vector<VariantSpec> jobs;
    for (const auto& [stem, rel] : stems) jobs.push_back(VariantSpec{stem, stem, {}});
    for (auto& v : cmake_variants(cmake)) jobs.push_back(std::move(v));
    for (const auto& j : jobs) {
        const auto src = stems.find(j.source_stem);
        std::string err = "variant " + j.name + ": no source " + j.source_stem;
        KernelArgLayout l;
        if (src != stems.end() && parse_tree_file(root, src->second, j.name, j.defines, l, &err)) {
            out.push_back(std::move(l));
        } else if (problems) {
            problems->push_back(err);
        }
    }
    dedupe_variants(out, problems);
    return true;
}

// ---------------------------------------------------------------------------
// Generated table: one row per kernel, args encoded "T:x,F:eps" (T tensor, I int, U unsigned, F float)
// ---------------------------------------------------------------------------

namespace {

char type_code(ArgType t) noexcept {
    switch (t) {
        case ArgType::Tensor: return 'T';
        case ArgType::Int: return 'I';
        case ArgType::Uint: return 'U';
        case ArgType::Float: return 'F';
    }
    return '?';
}

std::string encode_args(const std::vector<KernelArg>& args) {
    std::string s;
    for (const auto& a : args) s += std::string(s.empty() ? "" : ",") + type_code(a.type) + ":" + a.name;
    return s;
}

std::string join(const std::vector<std::string>& v, char sep) {
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : std::string(1, sep)) + x;
    return s;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::istringstream in(s);
    for (std::string p; std::getline(in, p, sep);) {
        if (!p.empty()) out.push_back(p);
    }
    return out;
}

struct LayoutRow {
    const char* kernel;
    const char* source;
    const char* defines;
    const char* args;
};

#include "kernel_arg_layouts.inc"

KernelArgLayout decode_row(const LayoutRow& r) {
    KernelArgLayout l;
    l.kernel  = r.kernel;
    l.source  = r.source;
    l.defines = split(r.defines, ' ');
    for (const auto& a : split(r.args, ',')) {
        const char c = a[0];
        const ArgType t = c == 'T' ? ArgType::Tensor : c == 'I' ? ArgType::Int : c == 'U' ? ArgType::Uint
                                                                                  : ArgType::Float;
        l.args.push_back(KernelArg{a.substr(2), t});
    }
    return l;
}

} // namespace

std::string render_layout_table(const std::vector<KernelArgLayout>& layouts) {
    std::ostringstream os;
    os << "// Generated by tools/banz_gen_kernel_layouts.cpp from kernels/src, tpc_kernels and the CMake\n"
       << "// banz_decode_variant lines. Do not edit: rerun the generator when a kernel signature changes.\n"
       << "// Args: T tensor, I int, U unsigned int, F float, in void main(...) order.\n"
       << "static const LayoutRow kGeneratedLayouts[] = {\n";
    for (const auto& l : layouts) {
        os << "    {\"" << l.kernel << "\", \"" << l.source << "\", \"" << join(l.defines, ' ') << "\",\n"
           << "     \"" << encode_args(l.args) << "\"},\n";
    }
    os << "};\n";
    return os.str();
}

const LayoutRegistry& LayoutRegistry::builtin() {
    static const LayoutRegistry reg = [] {
        LayoutRegistry r;
        for (const auto& row : kGeneratedLayouts) r.add(decode_row(row));
        return r;
    }();
    return reg;
}

const KernelArgLayout* LayoutRegistry::find(std::string_view kernel) const noexcept {
    std::string_view k = kernel;
    if (k.size() > 2u && k.substr(k.size() - 2u) == ".o") k.remove_suffix(2u);
    const auto it = by_name_.find(k);
    return it == by_name_.end() ? nullptr : &it->second;
}

void LayoutRegistry::add(KernelArgLayout layout) {
    std::string key = layout.kernel;
    by_name_.insert_or_assign(std::move(key), std::move(layout));
}

std::vector<std::string> LayoutRegistry::kernels() const {
    std::vector<std::string> out;
    for (const auto& [k, v] : by_name_) out.push_back(k);
    return out;
}

} // namespace banz::binders
