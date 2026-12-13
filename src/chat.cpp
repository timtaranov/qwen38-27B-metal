#include "chat.h"

#include "tokenizer.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <random>

#include <nlohmann/json.hpp>

namespace qw {

// ---------------------------------------------------------------------------------------------
// Python-compatible formatting
// ---------------------------------------------------------------------------------------------

std::string py_float_repr(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
    if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";

    // shortest round-trip digits, as "[-]d[.ddd]e[+-]XX"
    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
    std::string_view s(buf, (size_t) (res.ptr - buf));
    std::string out;
    if (s[0] == '-') {
        out += '-';
        s.remove_prefix(1);
    }
    size_t epos = s.find('e');
    std::string digits;
    for (char c : s.substr(0, epos)) {
        if (c != '.') digits += c;
    }
    int exp10 = 0;
    {
        std::string_view e = s.substr(epos + 1);
        if (!e.empty() && e[0] == '+') e.remove_prefix(1);
        std::from_chars(e.data(), e.data() + e.size(), exp10);
    }
    int nd = (int) digits.size();
    int decpt = exp10 + 1;   // value = 0.DIGITS * 10^decpt
    if (decpt > -4 && decpt <= 16) {
        if (decpt <= 0) {
            out += "0.";
            out.append((size_t) -decpt, '0');
            out += digits;
        } else if (decpt >= nd) {
            out += digits;
            out.append((size_t) (decpt - nd), '0');
            out += ".0";
        } else {
            out.append(digits, 0, (size_t) decpt);
            out += '.';
            out.append(digits, (size_t) decpt, std::string::npos);
        }
    } else {
        out += digits[0];
        if (nd > 1) {
            out += '.';
            out.append(digits, 1, std::string::npos);
        }
        out += 'e';
        out += exp10 < 0 ? '-' : '+';
        int a = std::abs(exp10);
        if (a < 10) out += '0';
        out += std::to_string(a);
    }
    return out;
}

namespace {

void py_json_string(const std::string & s, std::string & out) {
    static const char * hex = "0123456789abcdef";
    out += '"';
    size_t run = 0;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char) s[i];
        const char * esc = nullptr;
        char ubuf[7];
        switch (c) {
            case '"': esc = "\\\""; break;
            case '\\': esc = "\\\\"; break;
            case '\n': esc = "\\n"; break;
            case '\r': esc = "\\r"; break;
            case '\t': esc = "\\t"; break;
            case '\b': esc = "\\b"; break;
            case '\f': esc = "\\f"; break;
            default:
                if (c < 0x20) {
                    ubuf[0] = '\\'; ubuf[1] = 'u'; ubuf[2] = '0'; ubuf[3] = '0';
                    ubuf[4] = hex[c >> 4]; ubuf[5] = hex[c & 15]; ubuf[6] = 0;
                    esc = ubuf;
                }
        }
        if (esc) {
            out.append(s, run, i - run);
            out += esc;
            run = i + 1;
        }
    }
    out.append(s, run, std::string::npos);
    out += '"';
}

void py_json_number(const ojson & v, std::string & out) {
    if (v.is_number_unsigned()) out += std::to_string(v.get<uint64_t>());
    else if (v.is_number_integer()) out += std::to_string(v.get<int64_t>());
    else out += py_float_repr(v.get<double>());
}

void py_json_write(const ojson & v, bool sort_keys, const char * item_sep, const char * key_sep, std::string & out) {
    switch (v.type()) {
        case ojson::value_t::null: out += "null"; break;
        case ojson::value_t::boolean: out += v.get<bool>() ? "true" : "false"; break;
        case ojson::value_t::string: py_json_string(v.get_ref<const std::string &>(), out); break;
        case ojson::value_t::number_integer:
        case ojson::value_t::number_unsigned:
        case ojson::value_t::number_float: py_json_number(v, out); break;
        case ojson::value_t::array: {
            out += '[';
            bool first = true;
            for (const auto & e : v) {
                if (!first) out += item_sep;
                first = false;
                py_json_write(e, sort_keys, item_sep, key_sep, out);
            }
            out += ']';
            break;
        }
        case ojson::value_t::object: {
            out += '{';
            bool first = true;
            auto put = [&](const std::string & k, const ojson & val) {
                if (!first) out += item_sep;
                first = false;
                py_json_string(k, out);
                out += key_sep;
                py_json_write(val, sort_keys, item_sep, key_sep, out);
            };
            if (sort_keys) {
                // Python compares str by code point, which is byte order in UTF-8.
                std::vector<std::pair<const std::string *, const ojson *>> items;
                items.reserve(v.size());
                for (auto it = v.begin(); it != v.end(); ++it) items.emplace_back(&it.key(), &it.value());
                std::stable_sort(items.begin(), items.end(), [](const auto & a, const auto & b) { return *a.first < *b.first; });
                for (const auto & kv : items) put(*kv.first, *kv.second);
            } else {
                for (auto it = v.begin(); it != v.end(); ++it) put(it.key(), it.value());
            }
            out += '}';
            break;
        }
        default: throw ChatError("value is not JSON serializable", false);
    }
}

// --- Jinja value model: a `const ojson *` where nullptr means Undefined --------------------------

using Val = const ojson *;

Val attr(Val v, const char * key) {
    if (!v || !v->is_object()) return nullptr;
    auto it = v->find(key);
    return it == v->end() ? nullptr : &*it;
}

bool truthy(Val v) {
    if (!v) return false;
    switch (v->type()) {
        case ojson::value_t::null: return false;
        case ojson::value_t::boolean: return v->get<bool>();
        case ojson::value_t::number_integer: return v->get<int64_t>() != 0;
        case ojson::value_t::number_unsigned: return v->get<uint64_t>() != 0;
        case ojson::value_t::number_float: return v->get<double>() != 0.0;
        case ojson::value_t::string: return !v->get_ref<const std::string &>().empty();
        case ojson::value_t::array:
        case ojson::value_t::object: return !v->empty();
        default: return false;
    }
}

bool is_str(Val v) { return v && v->is_string(); }

bool str_eq(Val v, std::string_view s) { return is_str(v) && v->get_ref<const std::string &>() == s; }

// str(x) as used by the `~` operator; Undefined renders as "".
std::string py_str(Val v) {
    if (!v) return "";
    switch (v->type()) {
        case ojson::value_t::null: return "None";
        case ojson::value_t::boolean: return v->get<bool>() ? "True" : "False";
        case ojson::value_t::string: return v->get<std::string>();
        case ojson::value_t::number_integer:
        case ojson::value_t::number_unsigned:
        case ojson::value_t::number_float: {
            std::string s;
            py_json_number(*v, s);
            return s;
        }
        default: throw ChatError("cannot use a list or object where a string is expected", false);
    }
}

// Iterate like Jinja's `for x in v`: lists yield items, dicts yield keys, strings yield characters.
template <typename F> void for_each_item(Val v, F && f) {
    if (!v) return;   // iterating Undefined yields nothing
    if (v->is_array()) {
        for (const auto & e : *v) f(e);
    } else if (v->is_object()) {
        for (auto it = v->begin(); it != v->end(); ++it) {
            ojson k = it.key();
            f(k);
        }
    } else if (v->is_string()) {
        const std::string & s = v->get_ref<const std::string &>();
        for (size_t i = 0; i < s.size();) {
            size_t n = 1;
            while (i + n < s.size() && ((unsigned char) s[i + n] & 0xC0) == 0x80) n++;
            ojson ch = s.substr(i, n);
            f(ch);
            i += n;
        }
    } else {
        throw ChatError("value is not iterable", false);
    }
}

// Python str.strip(): whitespace per str.isspace()
std::string py_strip(const std::string & s) {
    auto ws_len_at = [&](size_t i) -> size_t {   // length of a whitespace char starting at i, or 0
        unsigned char c = (unsigned char) s[i];
        if (c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F)) return 1;
        if (c == 0xC2 && i + 1 < s.size()) {
            unsigned char d = (unsigned char) s[i + 1];
            return (d == 0x85 || d == 0xA0) ? 2 : 0;
        }
        if (i + 2 < s.size()) {
            unsigned char d = (unsigned char) s[i + 1], e = (unsigned char) s[i + 2];
            uint32_t cp = 0;
            if ((c & 0xF0) == 0xE0) cp = ((uint32_t) (c & 0x0F) << 12) | ((uint32_t) (d & 0x3F) << 6) | (e & 0x3F);
            if (cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
                cp == 0x205F || cp == 0x3000)
                return 3;
        }
        return 0;
    };
    size_t b = 0;
    while (b < s.size()) {
        size_t n = ws_len_at(b);
        if (!n) break;
        b += n;
    }
    size_t e = s.size();
    while (e > b) {
        // step back one code point
        size_t p = e - 1;
        while (p > b && ((unsigned char) s[p] & 0xC0) == 0x80) p--;
        size_t n = ws_len_at(p);
        if (!n || p + n != e) break;
        e = p;
    }
    return s.substr(b, e - b);
}

struct Out {
    std::vector<PromptPart> parts;
    void add(std::string_view s, bool is_input) {
        if (s.empty()) return;
        if (!parts.empty() && !parts.back().image && parts.back().is_input == is_input) parts.back().text.append(s);
        else parts.push_back({std::string(s), is_input, nullptr});
    }
    void image(const ojson * item) { parts.push_back({"<|image_pad|>", false, item}); }
    void lit(std::string_view s) { add(s, false); }
    void in(std::string_view s) { add(s, true); }
    void append(Out && o) {
        for (auto & p : o.parts) {
            if (p.image) parts.push_back(std::move(p));
            else add(p.text, p.is_input);
        }
    }
};

bool is_true(Val v) { return v && v->is_boolean() && v->get<bool>(); }     // Jinja `is true`
bool is_false(Val v) { return v && v->is_boolean() && !v->get<bool>(); }   // Jinja `is false`

// Python `needle in item` for a JSON-derived item.
bool py_contains(const ojson & item, const char * needle) {
    if (item.is_object()) return item.find(needle) != item.end();
    if (item.is_string()) return item.get_ref<const std::string &>().find(needle) != std::string::npos;
    if (item.is_array()) {
        for (const auto & e : item) {
            if (e.is_string() && e.get_ref<const std::string &>() == needle) return true;
        }
        return false;
    }
    throw ChatError("content item is not a container", false);   // TypeError: argument of type ... is not iterable
}

struct VisionCount {
    int64_t images = 0, videos = 0;
};

struct RenderCtx {
    VisionCount count;
    bool add_vision_id = false;
    bool has_video = false;
    bool stray_image = false;
};

// an image placeholder in rendered content: its byte offset and the content part it stands for
struct MediaRef {
    size_t off;
    const ojson * item;
};
constexpr std::string_view kImagePlaceholder = "<|vision_start|><|image_pad|><|vision_end|>";

// {%- macro render_content(content, do_vision_count, is_system_content=false) %}
std::string render_content(Val content, bool do_vision_count, bool is_system_content, RenderCtx & rc, std::vector<MediaRef> * media = nullptr) {
    std::string out;
    if (!content || content->is_null()) return out;   // {%- elif content is none or content is undefined %}
    if (content->is_string()) return content->get<std::string>();
    if (!content->is_array()) throw ChatError("Unexpected content type.");
    for (const auto & item : *content) {
        Val type = attr(&item, "type");
        if (py_contains(item, "image") || py_contains(item, "image_url") || str_eq(type, "image")) {
            if (is_system_content) throw ChatError("System message cannot contain images.");
            if (do_vision_count) rc.count.images++;
            if (rc.add_vision_id) out += "Picture " + std::to_string(rc.count.images) + ": ";
            if (media) media->push_back({out.size(), &item});
            out += kImagePlaceholder;
        } else if (py_contains(item, "video") || str_eq(type, "video")) {
            if (is_system_content) throw ChatError("System message cannot contain videos.");
            if (do_vision_count) rc.count.videos++;
            if (rc.add_vision_id) out += "Video " + std::to_string(rc.count.videos) + ": ";
            out += "<|vision_start|><|video_pad|><|vision_end|>";
            rc.has_video = true;
        } else if (py_contains(item, "text")) {
            // {{- item.text }}: str() of the value; Undefined (a string or list item) renders as nothing
            Val text = attr(&item, "text");
            if (text && (text->is_array() || text->is_object()))
                throw ChatError("content part 'text' must be a string", false);   // Jinja would print a Python repr: not supported
            out += py_str(text);
        } else {
            throw ChatError("Unexpected item type in content.");
        }
    }
    return out;
}

bool starts_with(const std::string & s, std::string_view p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
bool ends_with(const std::string & s, std::string_view p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; }

const char * const kEffortXHigh =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
    "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const char * const kEffortLow =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without "
    "unnecessary elaboration.";
const char * const kToolsHead = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const char * const kToolsTail =
    "\n</tools>"
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural "
    "language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question "
    "like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

}  // namespace

std::string py_json_dumps(const ojson & v, bool sort_keys, bool compact) {
    std::string out;
    py_json_write(v, sort_keys, compact ? "," : ", ", compact ? ":" : ": ", out);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Template port.  Comments quote the corresponding template lines.
// ---------------------------------------------------------------------------------------------

std::vector<PromptPart> render_chat_parts(const ojson & request, RenderInfo * info) {
    if (!request.is_object()) throw ChatError("request must be a JSON object", false);
    Val messages = attr(&request, "messages");
    Val tools = attr(&request, "tools");
    Val add_generation_prompt = attr(&request, "add_generation_prompt");
    Val enable_thinking = attr(&request, "enable_thinking");
    Val reasoning_effort = attr(&request, "reasoning_effort");
    Val preserve_thinking = attr(&request, "preserve_thinking");

    RenderCtx rc;
    rc.add_vision_id = truthy(attr(&request, "add_vision_id"));
    Out out;

    // {%- if not messages %}{{- raise_exception('No messages provided.') }}
    if (!truthy(messages)) throw ChatError("No messages provided.");
    if (!messages->is_array()) throw ChatError("'messages' must be an array", false);
    const size_t n = messages->size();
    auto msg = [&](size_t i) -> Val { return &(*messages)[i]; };
    auto role_is = [&](Val m, const char * r) { return str_eq(attr(m, "role"), r); };

    // leading system/developer messages are merged into one system text
    size_t num_sys = 0;
    std::string merged_system;
    for (size_t i = 0; i < n; i++) {
        Val m = msg(i);
        if (!(num_sys == i && (role_is(m, "system") || role_is(m, "developer")))) break;
        std::string sys_content = py_strip(render_content(attr(m, "content"), false, true, rc));
        if (!sys_content.empty()) {
            if (!merged_system.empty()) merged_system += '\n';
            merged_system += sys_content;
        }
        num_sys++;
    }

    // {%- if enable_thinking is undefined or enable_thinking is true %}
    const char * reasoning_instructions = "";
    if (!enable_thinking || is_true(enable_thinking)) {
        // {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
        std::string resolved;
        bool valid = true;
        if (!reasoning_effort) resolved = "xhigh";
        else if (reasoning_effort->is_string()) resolved = reasoning_effort->get<std::string>();
        else valid = false;
        if (resolved == "high") resolved = "xhigh";
        if (!valid || (resolved != "xhigh" && resolved != "medium" && resolved != "low"))
            throw ChatError("Unexpected reasoning effort " + py_str(reasoning_effort) +
                            ". Supported types are xhigh (default), medium, and low.");
        if (resolved == "xhigh") reasoning_instructions = kEffortXHigh;
        else if (resolved == "low") reasoning_instructions = kEffortLow;
    }

    // {%- if tools and tools is iterable and tools is not mapping %}
    if (truthy(tools) && (tools->is_array() || tools->is_string())) {
        out.lit("<|im_start|>system\n");
        if (*reasoning_instructions) {
            out.lit(reasoning_instructions);
            out.lit("\n\n");
        }
        out.lit(kToolsHead);
        for_each_item(tools, [&](const ojson & tool) {
            out.lit("\n");
            out.in(py_json_dumps(tool, /*sort_keys=*/false, /*compact=*/false));   // {{- tool | tojson }}
        });
        out.lit(kToolsTail);
        if (!merged_system.empty()) {
            out.lit("\n\n");
            out.in(merged_system);
        }
        out.lit("<|im_end|>\n");
    } else if (!merged_system.empty()) {
        out.lit("<|im_start|>system\n");
        if (*reasoning_instructions) {
            out.lit(reasoning_instructions);
            out.lit("\n\n");
        }
        out.in(merged_system);
        out.lit("<|im_end|>\n");
    } else if (*reasoning_instructions) {
        out.lit("<|im_start|>system\n");
        out.lit(reasoning_instructions);
        out.lit("<|im_end|>\n");
    }

    // the last user message that is a real query (not just tool responses)
    size_t last_query_index = n - 1;
    for (size_t i = n; i-- > 0;) {
        Val m = msg(i);
        if (!role_is(m, "user")) continue;
        std::string content = py_strip(render_content(attr(m, "content"), false, false, rc));
        if (!(starts_with(content, "<tool_response>") && ends_with(content, "</tool_response>"))) {
            last_query_index = i;
            break;
        }
    }

    // message content: request text, except for the image placeholders the template wrote (the same characters
    // typed by the user stay text)
    auto emit_content = [&out](const std::string & raw, const std::string & content, const std::vector<MediaRef> & media) {
        if (media.empty()) { out.in(content); return; }
        const size_t lead = raw.find(content);   // what py_strip removed in front (content starts at a non-space)
        const std::string_view c = content;
        size_t cur = 0;
        for (const MediaRef & m : media) {
            const size_t at = m.off - lead;
            out.in(c.substr(cur, at - cur));
            out.lit("<|vision_start|>");
            out.image(m.item);
            out.lit("<|vision_end|>");
            cur = at + kImagePlaceholder.size();
        }
        out.in(c.substr(cur));
    };

    for (size_t i = num_sys; i < n; i++) {
        Val message = msg(i);
        std::vector<MediaRef> media;
        const std::string raw_content = render_content(attr(message, "content"), true, false, rc, &media);
        std::string content = py_strip(raw_content);
        if (role_is(message, "system") || role_is(message, "developer")) {
            throw ChatError("System message must be at the beginning.");
        } else if (role_is(message, "user")) {
            out.lit("<|im_start|>user\n");
            emit_content(raw_content, content, media);
            out.lit("<|im_end|>\n");
        } else if (role_is(message, "assistant")) {
            std::string reasoning_content;
            Val rcv = attr(message, "reasoning_content");
            if (is_str(rcv)) reasoning_content = py_strip(rcv->get_ref<const std::string &>());
            if (!media.empty()) rc.stray_image = true;
            out.lit("<|im_start|>assistant\n");
            // {%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            if (!preserve_thinking || is_true(preserve_thinking) || i > last_query_index) {
                out.lit("<think>\n");
                out.in(reasoning_content);
                out.lit("\n</think>\n\n");
            }
            out.in(content);
            // {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            Val tool_calls = attr(message, "tool_calls");
            if (truthy(tool_calls) && tool_calls->is_string()) throw ChatError("Tool call is missing a function name.");
            if (truthy(tool_calls) && tool_calls->is_array()) {
                bool first = true;
                for (const auto & tc : *tool_calls) {
                    Val tool_call = &tc;
                    // {%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}
                    if (Val fn = attr(tool_call, "function")) tool_call = fn;
                    Val name = attr(tool_call, "name");
                    if (!name || name->is_null()) throw ChatError("Tool call is missing a function name.");
                    if (!name->is_string()) throw ChatError("tool call function name must be a string", false);
                    const std::string & fname = name->get_ref<const std::string &>();
                    out.lit(first ? (content.empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=") : "\n<tool_call>\n<function=");
                    first = false;
                    out.in(fname);
                    out.lit(">\n");
                    Val args = attr(tool_call, "arguments");
                    if (args && args->is_object()) {
                        for (auto it = args->begin(); it != args->end(); ++it) {
                            out.lit("<parameter=");
                            out.in(it.key());
                            out.lit(">\n");
                            // strings verbatim, everything else as JSON
                            if (it.value().is_string()) out.in(it.value().get_ref<const std::string &>());
                            else out.in(py_json_dumps(it.value(), false, false));
                            out.lit("\n</parameter>\n");
                        }
                    } else if (args && args->is_string()) {
                        if (!py_strip(args->get_ref<const std::string &>()).empty())
                            throw ChatError("Tool call arguments for function \"" + fname +
                                            "\" were passed as a JSON string. Parse them into an object before calling apply_chat_template.");
                    } else if (args && !args->is_null()) {
                        throw ChatError("Tool call arguments for function \"" + fname + "\" must be an object/mapping or a JSON string.");
                    }
                    out.lit("</function>\n</tool_call>");
                }
            }
            out.lit("<|im_end|>\n");
        } else if (role_is(message, "tool")) {
            // consecutive tool results share one user turn
            if (i > 0 && truthy(msg(i - 1)) && !role_is(msg(i - 1), "tool")) out.lit("<|im_start|>user");
            out.lit("\n<tool_response>\n");
            emit_content(raw_content, content, media);
            out.lit("\n</tool_response>");
            if (i + 1 == n || !role_is(msg(i + 1), "tool")) out.lit("<|im_end|>\n");
        } else {
            throw ChatError("Unexpected message role.");
        }
    }

    bool thinking_open = false;
    if (truthy(add_generation_prompt)) {
        out.lit("<|im_start|>assistant\n");
        // {%- if enable_thinking is defined and enable_thinking is false %}
        if (is_false(enable_thinking)) {
            out.lit("<think>\n\n</think>\n\n");
        } else {
            out.lit("<think>\n");
            thinking_open = true;
        }
    }
    if (info) {
        info->thinking_open = thinking_open;
        info->has_video = rc.has_video;
        info->stray_image = rc.stray_image;
    }
    return std::move(out.parts);
}

std::string render_chat(const ojson & request) {
    std::string s;
    for (const auto & p : render_chat_parts(request)) s += p.text;
    return s;
}

bool canonicalize_chat_request(ojson & request) {
    if (!request.is_object()) throw ChatError("request body must be a JSON object", false);

    auto msgs = request.find("messages");
    if (msgs != request.end() && msgs->is_array()) {
        for (auto & m : *msgs) {
            if (!m.is_object()) continue;
            auto tcs = m.find("tool_calls");
            if (tcs == m.end() || !tcs->is_array()) continue;
            for (auto & tc : *tcs) {
                if (!tc.is_object()) continue;
                ojson * fn = &tc;   // the template also accepts {name, arguments} without the "function" wrapper
                auto f = tc.find("function");
                if (f != tc.end()) {
                    if (!f->is_object()) continue;
                    fn = &*f;
                }
                auto args = fn->find("arguments");
                if (args == fn->end() || !args->is_string()) continue;
                const std::string & text = args->get_ref<const std::string &>();
                if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
                    *args = ojson::object();
                    continue;
                }
                ojson parsed = ojson::parse(text, nullptr, /*allow_exceptions=*/false);
                if (parsed.is_discarded()) {
                    auto nm = fn->find("name");
                    std::string name = nm != fn->end() && nm->is_string() ? nm->get<std::string>() : std::string();
                    throw ChatError("tool call arguments for '" + name + "' are not valid JSON", false);
                }
                if (parsed.is_string()) throw ChatError("tool call arguments must be an object", false);
                *args = std::move(parsed);
            }
        }
    }

    // template variables may also arrive in chat_template_kwargs (llama.cpp / vLLM convention)
    auto kw = request.find("chat_template_kwargs");
    if (kw != request.end() && kw->is_object()) {
        const ojson kwargs = *kw;   // a copy: inserting into `request` invalidates iterators into it
        for (const char * key : {"enable_thinking", "reasoning_effort", "preserve_thinking", "add_vision_id"}) {
            auto v = kwargs.find(key);
            if (v != kwargs.end() && !request.contains(key)) request[key] = *v;
        }
    }

    // booleans: null means "not given"
    for (const char * key : {"enable_thinking", "preserve_thinking", "add_vision_id", "add_generation_prompt"}) {
        auto v = request.find(key);
        if (v == request.end()) continue;
        if (v->is_null()) request.erase(key);
        else if (!v->is_boolean()) throw ChatError(std::string("'") + key + "' must be a boolean", false);
    }
    if (!request.contains("add_generation_prompt")) request["add_generation_prompt"] = true;

    // Anthropic-style switch
    if (!request.contains("enable_thinking")) {
        auto th = request.find("thinking");
        if (th != request.end() && th->is_object()) {
            auto type = th->find("type");
            if (type != th->end() && type->is_string()) {
                const std::string t = type->get<std::string>();
                if (t == "disabled") request["enable_thinking"] = false;
                else if (t == "enabled") request["enable_thinking"] = true;
            }
        }
    }

    auto eff = request.find("reasoning_effort");
    if (eff != request.end()) {
        if (eff->is_null()) {
            request.erase("reasoning_effort");
        } else if (!eff->is_string()) {
            throw ChatError("'reasoning_effort' must be a string", false);
        } else {
            const std::string e = eff->get<std::string>();
            if (e == "none") {
                request.erase("reasoning_effort");
                if (!request.contains("enable_thinking")) request["enable_thinking"] = false;
            } else if (e == "minimal") {
                *eff = "low";
            } else if (e == "max") {
                *eff = "xhigh";
            }
        }
    }

    auto tc = request.find("tool_choice");
    if (tc != request.end() && tc->is_string() && tc->get_ref<const std::string &>() == "none") request.erase("tools");

    auto tools = request.find("tools");
    if (tools == request.end()) return false;
    if (tools->is_null()) return false;
    if (!tools->is_array()) throw ChatError("'tools' must be an array", false);
    return !tools->empty();
}

ToolParamKinds tool_param_kinds(const ojson & request) {
    ToolParamKinds kinds;
    Val tools = attr(&request, "tools");
    if (!tools || !tools->is_array()) return kinds;
    for (const auto & tool : *tools) {
        Val fn = attr(&tool, "function");
        if (!fn || !fn->is_object()) fn = &tool;
        Val name = attr(fn, "name");
        if (!is_str(name)) continue;
        auto & params = kinds[name->get_ref<const std::string &>()];
        Val props = attr(attr(fn, "parameters"), "properties");
        if (!props || !props->is_object()) continue;
        for (auto it = props->begin(); it != props->end(); ++it) {
            Val type = attr(&it.value(), "type");
            ParamKind kind = ParamKind::Unknown;
            if (is_str(type)) {
                kind = type->get_ref<const std::string &>() == "string" ? ParamKind::String : ParamKind::NonString;
            } else if (type && type->is_array() && !type->empty()) {
                bool any_string = false;
                for (const auto & t : *type) any_string = any_string || (t.is_string() && t.get_ref<const std::string &>() == "string");
                kind = !any_string ? ParamKind::NonString : type->size() == 1 ? ParamKind::String : ParamKind::Unknown;
            }
            params[it.key()] = kind;
        }
    }
    return kinds;
}

// ---------------------------------------------------------------------------------------------
// Output parser
// ---------------------------------------------------------------------------------------------

size_t utf8_complete_len(std::string_view s) {
    size_t n = s.size();
    // look at up to the last 3 bytes for the lead byte of an unfinished sequence
    for (size_t back = 1; back <= 3 && back <= n; back++) {
        unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) continue;   // continuation byte, keep looking for the lead
        size_t need = (c & 0x80) == 0 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return need > back ? n - back : n;
    }
    return n;
}

namespace {

std::string random_call_id() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char alphabet[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string id = "call_";
    for (int i = 0; i < 24; i++) id += alphabet[rng() % 62];
    return id;
}

inline bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

std::string_view strip_ws(std::string_view s) {
    while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
    return s;
}

struct ParsedCall {
    std::string name;
    ojson args;
};

ojson arg_value(std::string_view raw, ParamKind kind) {
    if (kind == ParamKind::String) return std::string(raw);
    ojson parsed = ojson::parse(raw.begin(), raw.end(), nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded()) return std::string(raw);
    if (parsed.is_string() && kind != ParamKind::NonString) return std::string(raw);   // a string is written verbatim: keep the quotes
    return parsed;
}

// Parses the text between <tool_call> and </tool_call>.  `terminated` is false when the output
// ended before </tool_call>; then only calls closed by </function> are accepted.
bool parse_tool_body(std::string_view buf, bool terminated, const ToolParamKinds & kinds, std::vector<ParsedCall> & calls) {
    static const std::string_view F_OPEN = "<function=", F_CLOSE = "</function>", P_OPEN = "<parameter=", P_CLOSE = "</parameter>";
    size_t pos = 0;
    while (true) {
        size_t f = buf.find(F_OPEN, pos);
        if (f == std::string_view::npos) break;
        size_t gt = buf.find('>', f + F_OPEN.size());
        if (gt == std::string_view::npos) return false;
        std::string name(strip_ws(buf.substr(f + F_OPEN.size(), gt - f - F_OPEN.size())));
        if (name.empty()) return false;
        size_t fend = buf.find(F_CLOSE, gt + 1);
        if (fend == std::string_view::npos && !terminated) return false;
        std::string_view body = buf.substr(gt + 1, fend == std::string_view::npos ? std::string_view::npos : fend - gt - 1);
        pos = fend == std::string_view::npos ? buf.size() : fend + F_CLOSE.size();

        const std::map<std::string, ParamKind> * pk = nullptr;
        auto kit = kinds.find(name);
        if (kit != kinds.end()) pk = &kit->second;

        ojson args = ojson::object();
        size_t p = 0;
        while (true) {
            size_t ps = body.find(P_OPEN, p);
            if (ps == std::string_view::npos) break;
            size_t pg = body.find('>', ps + P_OPEN.size());
            if (pg == std::string_view::npos) return false;
            std::string key(strip_ws(body.substr(ps + P_OPEN.size(), pg - ps - P_OPEN.size())));
            size_t vstart = pg + 1;
            size_t vend = body.find(P_CLOSE, vstart);
            if (vend != std::string_view::npos) {
                p = vend + P_CLOSE.size();
            } else {   // unclosed value: runs to the next parameter or the end of the function
                vend = body.find(P_OPEN, vstart);
                if (vend == std::string_view::npos) vend = body.size();
                p = vend;
            }
            std::string_view value = body.substr(vstart, vend - vstart);
            // the format puts one newline after the opening tag and one before the closing tag
            if (!value.empty() && value.front() == '\n') value.remove_prefix(1);
            if (!value.empty() && value.back() == '\n') value.remove_suffix(1);
            ParamKind kind = ParamKind::Unknown;
            if (pk) {
                auto it = pk->find(key);
                if (it != pk->end()) kind = it->second;
            }
            args[key] = arg_value(value, kind);
        }
        calls.push_back({std::move(name), std::move(args)});
    }
    if (!calls.empty()) return true;

    // not the taught format; accept the common JSON form {"name": ..., "arguments": {...}}
    std::string_view t = strip_ws(buf);
    ojson j = ojson::parse(t.begin(), t.end(), nullptr, false);
    if (!j.is_object()) return false;
    auto nm = j.find("name");
    if (nm == j.end() || !nm->is_string() || nm->get_ref<const std::string &>().empty()) return false;
    ojson args = ojson::object();
    for (const char * key : {"arguments", "parameters", "args"}) {
        auto a = j.find(key);
        if (a == j.end()) continue;
        if (a->is_object()) {
            args = *a;
        } else if (a->is_string()) {
            ojson inner = ojson::parse(a->get_ref<const std::string &>(), nullptr, false);
            if (!inner.is_object()) return false;
            args = std::move(inner);
        } else if (!a->is_null()) {
            return false;
        }
        break;
    }
    calls.push_back({nm->get<std::string>(), std::move(args)});
    return true;
}

}  // namespace

ChatOutputParser::ChatOutputParser(const Tokenizer & tok, bool parse_tool_calls, bool thinking_open, ToolParamKinds kinds)
    : tok_(tok), parse_tools_(parse_tool_calls), kinds_(std::move(kinds)), state_(thinking_open ? State::Thinking : State::Content) {
    id_think_ = tok.token_id("<think>");
    id_think_end_ = tok.token_id("</think>");
    id_tool_ = tok.token_id("<tool_call>");
    id_tool_end_ = tok.token_id("</tool_call>");
    id_im_start_ = tok.token_id("<|im_start|>");
    id_im_end_ = tok.token_id("<|im_end|>");
    id_eot_ = tok.token_id("<|endoftext|>");
    id_eos_ = tok.eos_id();
}

void ChatOutputParser::emit(State channel, std::string_view bytes, ChatDelta & out) {
    Channel & c = channel == State::Thinking ? think_ : content_;
    std::string & dst = channel == State::Thinking ? out.reasoning : out.content;
    c.hold.append(bytes);
    const size_t n = utf8_complete_len(c.hold);
    size_t end = n;
    while (end > 0 && is_ws(c.hold[end - 1])) end--;   // trailing whitespace stays held until something follows it
    size_t begin = 0;
    if (!c.started) {
        while (begin < end && is_ws(c.hold[begin])) begin++;   // leading whitespace is dropped
        if (begin == end) {
            c.hold.erase(0, n);
            return;
        }
        c.started = true;
    }
    dst.append(c.hold, begin, end - begin);
    c.hold.erase(0, end);
}

void ChatOutputParser::close_channel(State channel, ChatDelta & out) {
    if (channel == State::Tool) return;
    Channel & c = channel == State::Thinking ? think_ : content_;
    std::string & dst = channel == State::Thinking ? out.reasoning : out.content;
    // held: whitespace (dropped) and possibly an unfinished code point (replaced by U+FFFD)
    size_t ws = 0;
    while (ws < c.hold.size() && is_ws(c.hold[ws])) ws++;
    if (ws < c.hold.size()) {
        if (c.started) dst.append(c.hold, 0, ws);
        dst += "\xEF\xBF\xBD";
    }
    c.hold.clear();
    c.started = false;
}

void ChatOutputParser::close_tool(ChatDelta & out, bool terminated) {
    std::vector<ParsedCall> calls;
    if (parse_tool_body(tool_buf_, terminated, kinds_, calls)) {
        for (auto & call : calls) {
            ToolCallDelta tc;
            tc.index = n_tool_calls_++;
            tc.id = random_call_id();
            tc.name = std::move(call.name);
            tc.arguments = call.args.dump(-1, ' ', false, ojson::error_handler_t::replace);
            out.tool_calls.push_back(std::move(tc));
        }
    } else {
        // malformed or truncated call: surface it as text rather than lose it
        std::string raw = "<tool_call>" + tool_buf_;
        if (terminated) raw += "</tool_call>";
        emit(State::Content, raw, out);
    }
    tool_buf_.clear();
    state_ = return_state_;
}

bool ChatOutputParser::feed(int32_t id, ChatDelta & out) {
    if (id == id_eos_ || id == id_im_end_ || id == id_eot_ || id == id_im_start_) return false;

    if (id == id_think_) {
        if (state_ == State::Content) {
            close_channel(State::Content, out);
            state_ = State::Thinking;
        }
        return true;
    }
    if (id == id_think_end_) {
        if (state_ == State::Thinking) {
            close_channel(State::Thinking, out);
            state_ = State::Content;
        }
        return true;
    }
    if (parse_tools_ && id == id_tool_) {
        if (state_ == State::Tool) {
            close_tool(out, false);   // a new call starts before the previous one was closed
        } else {
            close_channel(state_, out);
            return_state_ = state_;
        }
        state_ = State::Tool;
        tool_buf_.clear();
        return true;
    }
    if (parse_tools_ && id == id_tool_end_) {
        if (state_ == State::Tool) close_tool(out, true);
        return true;
    }

    if (tok_.is_control(id)) return true;   // stray control token: drop

    const std::string & piece = tok_.piece(id);
    if (state_ == State::Tool) tool_buf_ += piece;
    else emit(state_, piece, out);
    return true;
}

void ChatOutputParser::finish(ChatDelta & out) {
    if (state_ == State::Tool) close_tool(out, false);
    close_channel(State::Thinking, out);
    close_channel(State::Content, out);
}

}  // namespace qw
