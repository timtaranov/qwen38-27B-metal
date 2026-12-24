// Public interface of the Qwen3.8-27B inference engine (Metal, Apple M5 Max).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qw {

class GGUF;

struct EngineOptions {
    int max_ctx = 262144;      // hard limit on context length (tokens)
    int batch = 4096;          // prompt-processing batch size (tokens per GPU pass)
    int draft = 6;             // generation: max tokens drafted by the model's MTP head per pass (0..31; 4-gram lookup may extend up to 31)
    std::string mtp_model;     // optional GGUF holding the draft (MTP) block, for models that have none or to replace theirs
    int keep_wired_s = 1800;   // keep GPU memory wired this long after the last request (0 = never unwire)
    int keep_warm_s = 600;     // keep the GPU out of its idle power state this long after the last request
                               // (a ~20 us workload every 100 ms; 0 = off)
    bool verbose = false;
    bool low_mem = false;      // omit persistent Hadamard-INT8 prefill weights (~24 GB less RAM; uses on-the-fly GPU INT8 prefill)
    bool precise = false;      // exact FP16 prefill (no 8-bit prompt quantization)
    bool kv8 = false;          // INT8 KV cache + hybrid INT8 prefill attention: half the memory per token of context
    bool gen8 = false;         // 8-bit generation copies of 16-bit attention projections (not of the output head)
    int kv_sessions = 4;       // conversations kept in memory, the current one included (1 = only the current one)
};

struct EngineTimings {
    double prompt_ms = 0;      // wall time spent in the last set_prompt()
    int prompt_tokens = 0;     // tokens actually evaluated by the last set_prompt()
    int prompt_cached = 0;     // tokens reused from the cache by the last set_prompt()
};

// The engine holds exactly one sequence.  It is NOT thread-safe: callers serialize access.
class Engine {
public:
    static std::unique_ptr<Engine> create(const GGUF & gguf, const EngineOptions & opt);   // throws std::runtime_error
    virtual ~Engine() = default;

    virtual int n_vocab() const = 0;   // number of logits (unpadded vocabulary)
    virtual int max_ctx() const = 0;
    virtual int n_embd() const = 0;    // width of an input embedding

    // Image input.  A prompt may contain image tokens: image_token(image, row) stands for row `row` of the image
    // embedding (see vision.h) that was registered with set_image().  The prompt cache compares these ids like any
    // other token, so an id must never be reused for different content.  Rows of an image must appear in order;
    // they get the model's 2-D rotary positions (all rows share one time step, and the image advances the
    // position counter by max(nx, ny)).
    static const int kMaxImages = 262144, kMaxImageRows = 8192;
    static int32_t image_token(int image, int row) { return -1 - (image * kMaxImageRows + row); }
    static bool is_image_token(int32_t t) { return t < 0; }
    virtual void set_image(int image, int nx, int ny, std::vector<float> rows) = 0;   // nx * ny rows of n_embd() floats
    virtual void drop_image(int image) = 0;                  // tokens of the image must not be evaluated after this

    // Make the model state correspond to exactly `tokens` (must be non-empty), reusing the longest
    // prefix shared with the current state.  `progress(done, total)` is called between batches with
    // the number of tokens evaluated so far; returning false aborts (the state stays valid, shorter).
    // Returns false if aborted.  On success logits() is the distribution of the next token.
    virtual bool set_prompt(const std::vector<int32_t> & tokens,
                            const std::function<bool(int done, int total)> & progress = nullptr) = 0;

    // Append one token to the sequence and evaluate it; logits() then predicts the following token.
    virtual void append(int32_t token) = 0;

    // n_vocab() floats, valid until the next set_prompt()/append()/reset().
    virtual const float * logits() = 0;

    virtual int n_ctx_used() const = 0;       // tokens currently in the sequence
    virtual const std::vector<int32_t> & tokens() const = 0;
    virtual void reset() = 0;
    virtual EngineTimings timings() const = 0;
};

}  // namespace qw
