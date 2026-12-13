// Chat formatting for Qwen3.8: a hand-written port of the model's Jinja chat template (prompt
// rendering) and a streaming parser for the model's output (<think> reasoning, text, tool calls).
#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace qw {

class Tokenizer;

// Insertion-ordered JSON: the template serializes tools and tool-call arguments in the caller's key order.
using ojson = nlohmann::ordered_json;

// Any failure to render the request.  `raised` is true when the template itself would have called
// raise_exception(message); false for errors Jinja/Python would raise implicitly (bad types, ...)
// and for the few shapes this port deliberately does not support.  Both map to HTTP 400.
struct ChatError : std::runtime_error {
    bool raised;
    explicit ChatError(const std::string & msg, bool raised_ = true) : std::runtime_error(msg), raised(raised_) {}
};

// One span of the rendered prompt.  `is_input` marks text that came from the request (message
// content, names, tool JSON) as opposed to template literals.  The spans are tokenized as one text
// (Tokenizer::encode_spans), but control tokens are only recognised inside template literals, so
// user text cannot forge <|im_start|> / <|im_end|>.
struct PromptPart {
    std::string text;
    bool is_input = false;
    // an image placeholder: `text` is the template's "<|image_pad|>" and `image` the content part of the request
    // it stands for (valid while the request is)
    const ojson * image = nullptr;
};

struct RenderInfo {
    bool thinking_open = false;   // the prompt ends with an open "<think>\n": generation starts inside reasoning
    bool has_video = false;       // a video placeholder was rendered (video input is not supported)
    bool stray_image = false;     // an image placeholder was rendered where images are not supported (assistant message)
};

// Renders the request exactly like the GGUF's tokenizer.chat_template under Hugging Face
// transformers.  `request` is an object; the template variables are its keys `messages`, `tools`,
// `add_generation_prompt`, `enable_thinking`, `reasoning_effort`, `preserve_thinking` and
// `add_vision_id`; missing keys are "undefined" in the template.  Tool-call arguments must already
// be objects (see canonicalize_chat_request).  Throws ChatError.
std::vector<PromptPart> render_chat_parts(const ojson & request, RenderInfo * info = nullptr);
std::string render_chat(const ojson & request);

// Request preprocessing applied before rendering (OpenAI wire format -> template variables):
//  - assistant tool_calls[].function.arguments given as a JSON string are parsed into objects
//    (invalid JSON -> ChatError);
//  - enable_thinking / reasoning_effort / preserve_thinking / add_vision_id are taken from
//    chat_template_kwargs when not given at the top level; `thinking: {"type": "enabled"|"disabled"}`
//    sets enable_thinking when that is not given;
//  - reasoning_effort: "none" switches thinking off (unless enable_thinking is given explicitly),
//    "minimal" -> "low", "max" -> "xhigh", null -> template default; other values are left to the
//    template ("low", "medium", "high", "xhigh"; anything else is rejected by it);
//  - add_generation_prompt defaults to true;
//  - `tools` is dropped when tool_choice is "none".
// Returns true if tools will be rendered (i.e. tool calls should be parsed from the output).
bool canonicalize_chat_request(ojson & request);

// Python-compatible helpers (exposed for tests).
std::string py_float_repr(double v);                                        // repr(float)
std::string py_json_dumps(const ojson & v, bool sort_keys, bool compact);   // json.dumps(ensure_ascii=False)

// Length of the longest prefix of `s` that does not end inside a UTF-8 sequence.
size_t utf8_complete_len(std::string_view s);

// How a tool parameter's value text is turned back into JSON: the template writes string values
// verbatim and everything else as JSON, so the declared type decides.
enum class ParamKind : uint8_t {
    Unknown,     // not declared: JSON if it parses to a non-string, else the text itself
    String,      // declared "string": always the text itself
    NonString,   // declared as something else: JSON if it parses, else the text itself
};
using ToolParamKinds = std::map<std::string, std::map<std::string, ParamKind>>;   // tool name -> parameter -> kind
ToolParamKinds tool_param_kinds(const ojson & request);

struct ToolCallDelta {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments;   // JSON text of the arguments object
};

struct ChatDelta {
    std::string reasoning;
    std::string content;
    std::vector<ToolCallDelta> tool_calls;
    bool empty() const { return reasoning.empty() && content.empty() && tool_calls.empty(); }
    void clear() { reasoning.clear(); content.clear(); tool_calls.clear(); }
};

// Incremental parser for the model's output:
//
//   [reasoning </think>] [text] (<tool_call> <function=NAME> (<parameter=KEY> VALUE </parameter>)* </function> </tool_call>)*
//
// The generation prompt normally ends with an open "<think>\n", so the output starts inside the
// reasoning (thinking_open).  <think>, </think>, <tool_call> and </tool_call> are single tokens and
// are recognised by id; the function/parameter markup inside a call is plain text.  Reasoning and
// text are trimmed of surrounding whitespace (as the template does when it renders them back) and
// their deltas never end inside a UTF-8 code point.  A tool call is emitted as one delta when it is
// complete; a malformed or truncated one is surfaced as text.
class ChatOutputParser {
public:
    ChatOutputParser(const Tokenizer & tok, bool parse_tool_calls, bool thinking_open, ToolParamKinds kinds = {});

    // Feed one generated token; appends to `out`.  Returns false when generation must stop
    // (<|im_end|>, <|endoftext|>, or the model started another turn); that token produces no output.
    bool feed(int32_t id, ChatDelta & out);

    // Flush whatever is buffered (held-back text, incomplete tool call).  Call once at the end.
    void finish(ChatDelta & out);

    int n_tool_calls() const { return n_tool_calls_; }

private:
    enum class State { Thinking, Content, Tool };
    struct Channel {
        std::string hold;       // held back: trailing whitespace and/or an incomplete UTF-8 sequence
        bool started = false;   // something other than whitespace has been emitted
    };

    void emit(State channel, std::string_view bytes, ChatDelta & out);
    void close_channel(State channel, ChatDelta & out);
    void close_tool(ChatDelta & out, bool terminated);

    const Tokenizer & tok_;
    bool parse_tools_;
    ToolParamKinds kinds_;
    int32_t id_think_, id_think_end_, id_tool_, id_tool_end_, id_im_start_, id_im_end_, id_eot_, id_eos_;
    State state_;
    State return_state_ = State::Content;   // where a tool call was entered from
    Channel think_, content_;
    std::string tool_buf_;
    int n_tool_calls_ = 0;
};

}  // namespace qw
