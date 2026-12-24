// qwen-server: OpenAI-compatible HTTP server for Qwen3.8-27B.
#include "engine.h"
#include "gguf.h"
#include "server.h"
#include "tokenizer.h"
#include "vision.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

const char * DEFAULT_MODEL_NAME = "Qwen3.8-27B-UD-Q8_K_XL.gguf";

// Directory containing the running executable ("." if it cannot be determined).
std::string executable_dir(const char * argv0) {
    char raw[PATH_MAX] = {0};
#if defined(__APPLE__)
    uint32_t size = sizeof(raw);
    if (_NSGetExecutablePath(raw, &size) != 0) raw[0] = 0;
#endif
    if (!raw[0] && argv0) snprintf(raw, sizeof(raw), "%s", argv0);
    char resolved[PATH_MAX];
    std::string path = realpath(raw, resolved) ? resolved : raw;
    size_t slash = path.rfind('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

const char * MODEL_HINT =
    "Pass one with --model PATH, or set QWEN_MODEL, or put Qwen3.8-27B-UD-Q8_K_XL.gguf\n"
    "in ./models/ or next to this folder.\n";

void usage(const char * prog, const std::string & default_model) {
    printf("usage: %s [options]\n\n"
           "  --model PATH     GGUF model file of Qwen3.8-27B.  Without it: $QWEN_MODEL, then\n"
           "                   %s in ./models/ or next to this folder\n"
           "  --host HOST      address to listen on (default: 127.0.0.1)\n"
           "  --port N         port to listen on, 0 = any free port (default: 8080)\n"
           "  --ctx N          maximum context length in tokens (default: engine default)\n"
           "  --batch N        prompt-processing batch size (default: engine default)\n"
           "  --draft N        tokens the model's own draft head may draft per generation pass, 0-31\n"
           "                   (default 6; a copy of earlier context can extend a pass to 31 tokens for any\n"
           "                   N > 0; 0 turns drafting off.  Drafts are verified: they change the speed, not\n"
           "                   the output)\n"
           "  --low-mem        make the 8-bit weights for prompts layer by layer instead of keeping 24 GB of them:\n"
           "                   same output, slower prompts (files with Hadamard-folded weights use --precise)\n"
           "                   (also used automatically on Macs with less than 80 GB)\n"
           "  --precise        process prompts at full precision (FP16) instead of in 8 bits: closer to llama.cpp,\n"
           "                   about half as fast, 24 GB less memory\n"
           "  --kv8            8-bit attention cache: half the memory per token of context, less accurate; long\n"
           "                   prompts run somewhat faster, short prompts and generation do not\n"
           "  --gen8           generate with 8-bit copies of the attention weights that UD-Q8_K_XL stores in 16 bits:\n"
           "                   passes 3-5%% faster, less accurate\n"
           "  --kv-sessions N  conversations kept in memory, the current one included, so that returning to one is\n"
           "                   fast (default 4; 1 = only the current one; an eighth of the memory at most)\n"
           "  --mtp-model FILE GGUF holding a draft (MTP) block, for model files that have none\n"
           "  --mmproj PATH    image encoder of the model (e.g. Qwen3.8-27B-mmproj-BF16.gguf): accept images in\n"
           "                   chat requests.  Without it: $QWEN_MMPROJ, else image input is refused\n"
           "  --image-max-tokens N\n"
           "                   larger images are scaled down to at most N tokens, 4-4096 (default 2116; one token\n"
           "                   covers 32 x 32 pixels)\n"
           "  --image-min-tokens N\n"
           "                   smaller images are scaled up to at least N tokens (default 8)\n"
           "  --keep-wired S   keep GPU memory wired for S seconds after the last request, 0 = forever\n"
           "                   (default: 1800; the first request after that pays ~0.5 s to re-map)\n"
           "  --keep-warm S    keep the GPU out of its idle power state for S seconds after the last\n"
           "                   request (default: 600, 0 = off; avoids ~0.3 s of latency after idling)\n"
           "  --alias NAME     model id reported by the API (default: qwen3.8-27b)\n"
           "  --api-key KEY    require 'Authorization: Bearer KEY'\n"
           "  --verbose        verbose engine logging\n"
           "  --help           show this help\n",
           prog, default_model.c_str());
}

bool parse_int(const char * s, int & out) {
    char * end = nullptr;
    long v = strtol(s, &end, 10);
    if (!*s || *end || v < 0 || v > INT_MAX) return false;
    out = (int) v;
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string exe_dir = executable_dir(argv[0]);
    const std::string default_model = DEFAULT_MODEL_NAME;
    std::string model;
    qw::EngineOptions eopt;
    qw::ServerOptions sopt;
    qw::VisionOptions vopt;
    std::string mmproj;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto value = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s requires a value\n", arg.c_str());
                exit(2);
            }
            return argv[++i];
        };
        auto int_value = [&](int & out, int min) {
            const char * v = value();
            if (!parse_int(v, out) || out < min) {
                fprintf(stderr, "error: invalid value for %s: %s\n", arg.c_str(), v);
                exit(2);
            }
        };
        if (arg == "--help" || arg == "-h") {
            usage(argv[0], default_model);
            return 0;
        } else if (arg == "--model" || arg == "-m") {
            model = value();
        } else if (arg == "--host") {
            sopt.host = value();
        } else if (arg == "--port") {
            int_value(sopt.port, 0);
            if (sopt.port > 65535) {
                fprintf(stderr, "error: invalid port\n");
                return 2;
            }
        } else if (arg == "--ctx" || arg == "-c") {
            int_value(eopt.max_ctx, 1);
        } else if (arg == "--batch" || arg == "-b") {
            int_value(eopt.batch, 1);
        } else if (arg == "--keep-wired") {
            int_value(eopt.keep_wired_s, 0);
        } else if (arg == "--keep-warm") {
            int_value(eopt.keep_warm_s, 0);
        } else if (arg == "--mtp-model") {
            eopt.mtp_model = value();
        } else if (arg == "--mmproj") {
            mmproj = value();
        } else if (arg == "--image-max-tokens") {
            int_value(vopt.max_tokens, 4);
            if (vopt.max_tokens > 4096) {
                fprintf(stderr, "error: --image-max-tokens must be 4-4096\n");
                return 2;
            }
        } else if (arg == "--image-min-tokens") {
            int_value(vopt.min_tokens, 1);
            if (vopt.min_tokens > 4096) {
                fprintf(stderr, "error: --image-min-tokens must be 1-4096\n");
                return 2;
            }
        } else if (arg == "--draft") {
            int_value(eopt.draft, 0);
            if (eopt.draft > 31) eopt.draft = 31;
        } else if (arg == "--low-mem") {
            eopt.low_mem = true;
        } else if (arg == "--precise") {
            eopt.precise = true;
        } else if (arg == "--kv8") {
            eopt.kv8 = true;
        } else if (arg == "--gen8") {
            eopt.gen8 = true;
        } else if (arg == "--kv-sessions") {
            int_value(eopt.kv_sessions, 1);
        } else if (arg == "--alias") {
            sopt.alias = value();
        } else if (arg == "--api-key") {
            sopt.api_key = value();
        } else if (arg == "--verbose" || arg == "-v") {
            eopt.verbose = true;
            sopt.verbose = true;
            vopt.verbose = true;
        } else {
            fprintf(stderr, "error: unknown argument: %s\n\n", arg.c_str());
            usage(argv[0], default_model);
            return 2;
        }
    }

    // no --model: the environment, then the default file in the usual places
    if (model.empty()) {
        const char * env = getenv("QWEN_MODEL");
        if (env && *env) model = env;
    }
    if (model.empty()) {
        for (const char * dir : {"/models/", "/../", "/"}) {
            const std::string cand = exe_dir + dir + DEFAULT_MODEL_NAME;
            if (access(cand.c_str(), R_OK) == 0) { model = cand; break; }
        }
    }
    if (model.empty() || access(model.c_str(), R_OK) != 0) {
        if (model.empty()) fprintf(stderr, "error: no model file given\n\n%s", MODEL_HINT);
        else fprintf(stderr, "error: cannot read model file %s\n\n%s", model.c_str(), MODEL_HINT);
        return 1;
    }

    if (mmproj.empty()) {
        const char * env = getenv("QWEN_MMPROJ");
        if (env && *env) mmproj = env;
    }
    if (!mmproj.empty() && access(mmproj.c_str(), R_OK) != 0) {
        fprintf(stderr, "error: cannot read image encoder file %s\n", mmproj.c_str());
        return 1;
    }
    if (vopt.min_tokens > vopt.max_tokens) {
        fprintf(stderr, "error: --image-min-tokens is larger than --image-max-tokens\n");
        return 2;
    }

    try {
        char resolved[PATH_MAX];
        if (realpath(model.c_str(), resolved)) model = resolved;
        fprintf(stderr, "loading %s\n", model.c_str());
        qw::GGUF gguf(model);
        qw::Tokenizer tokenizer(gguf);
        std::unique_ptr<qw::Engine> engine = qw::Engine::create(gguf, eopt);
        std::unique_ptr<qw::Vision> vision;
        if (!mmproj.empty()) {
            vision = qw::Vision::create(mmproj, vopt);
            if (vision->dim() != engine->n_embd()) {
                fprintf(stderr, "error: the image encoder %s does not match this model (width %d, model %d)\n", mmproj.c_str(), vision->dim(), engine->n_embd());
                return 1;
            }
        }
        fprintf(stderr, "model ready: vocab %d, context %d tokens%s\n", engine->n_vocab(), engine->max_ctx(), vision ? ", image input on" : "");
        return qw::run_server(*engine, tokenizer, gguf, sopt, vision.get());
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
