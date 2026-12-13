// Qwen3.8-27B inference engine for Apple M5 Max (Metal).
//
// Two execution paths share one set of weights and one recurrent state:
//   * prefill - batched prompt processing built on Metal Performance Primitives GEMM.  The 8-bit weights of
//               a layer are expanded to FP16 into a scratch buffer right before the layer runs.
//   * decode  - generation with bandwidth-bound mat-vec kernels straight from the 8-bit weights.  A pass
//               evaluates up to 4 tokens for nearly the price of one, which is used for self-speculative
//               decoding: the model's own next-token-prediction (MTP) head drafts the following tokens and
//               the pass verifies them.  append() only consumes a draft when the caller's token equals it,
//               so the output is exactly what token-by-token decoding would produce.
//
// Architecture (GGUF arch "qwen35"): 64 blocks; every 4th is full attention (24 heads, 4 KV heads, RoPE on
// 64 dims, q/k rmsnorm, sigmoid output gate), the others are gated delta-net layers (16 key heads, 48 value
// heads, 128x128 state per value head, causal conv on q|k|v); dense SwiGLU FFN; one extra MTP block.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>

#include "engine.h"
#include "gguf.h"
#include "weights.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "kernels_metal.h"   // generated: kernels_metal_src[] / kernels_metal_src_len

namespace qw {

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- argument structs (must match kernels.metal) -------------------------------------------------
struct CountArgs { uint32_t w, h; float f; uint32_t pad; };
struct QArgs { uint32_t rows, K, rowBytes, pad; };
struct XArgs { uint32_t rows, K, dstRow0, dstStep; };
struct HadArgs { uint32_t N, lds, pad0, pad1; };
struct GemmArgs { uint32_t N, M, K, ldb, ldc, pad0, pad1, pad2; };
struct GemmSArgs { uint32_t N, M, K, ldb, ldc, k0, ks, acc; };
struct NormArgs { uint32_t N; float eps; uint32_t hasAdd, wantF, ldo, pad0, pad1, pad2; };
struct GatesArgs { uint32_t N, ldp, col, slot0, mask, pad0, pad1, pad2; };
struct GPrepArgs { uint32_t N; int32_t pos0; uint32_t ldp, slot0, mask; float eps; uint32_t pad0, pad1; };
struct HistArgs { uint32_t N, pos0, ldp, n0; };
struct GdnArgs { uint32_t nSteps, slot0, mask, storeAfter, outFrom, ldo; float scale; uint32_t snapAfter; };
struct GPostArgs { uint32_t N, ldp, zcol, ldo; float eps; uint32_t pad0, pad1, pad2; };
struct ActArgs { uint32_t N, asHalf, pad1, pad2; };
struct APrepArgs { uint32_t N, pos0, ldp, u0; float qscale, eps; uint32_t pad0, pad1; };
struct AttnArgs { uint32_t N, pos0, ldp, pad; };
struct DAttnArgs { uint32_t pos0, nChunks, chunkKeys, ldp, ldo, pad0, pad1, pad2; };
struct DNormArgs { uint32_t lds, ldo, wantF; float eps; };
struct MvArgs { uint32_t K, ldx, ldy, pad; };

struct B {
    id<MTLBuffer> buf;
    size_t off = 0;
    B(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
};

const int HSLOTS = 16;     // position ring slots (kernels.metal)
const int BMAX = 4;        // max tokens per generation pass (kernels.metal)
const int CHUNK_KEYS = 1024;
const int DN_SLICE = 4352; // inner-dimension slice of the FFN down GEMM

// ---- model description -----------------------------------------------------------------------------
struct HParams {
    int D = 0, FF = 0, NH = 0, NKV = 0, DH = 0, GKH = 0, GVH = 0, DS = 0, NCONV = 0;
    int nLayers = 0, interval = 4, vocab = 0, ropeDims = 0;
    float eps = 1e-6f, ropeBase = 10000.0f;
    int ropeSec[3] = {11, 11, 10};   // rotary pairs that turn with the time / height / width position
};

// A matrix: rows of K weights in one buffer, as runs of rows ("segments") that share a row format.
struct Seg {
    int fmt = F_H;
    uint32_t rows = 0, row0 = 0;     // row0: first row of the segment in the matrix
    size_t off = 0;                  // byte offset in the buffer
};
struct Mat {
    id<MTLBuffer> buf;
    std::vector<Seg> segs;
    uint32_t rows = 0, K = 0;
    bool rot = false;                // Hadamard-folded: the input must go through rot() first
    bool direct() const { return segs.size() == 1 && segs[0].fmt == F_H; }   // usable as an FP16 matrix as it is
};

struct LayerW {
    bool attn = false;
    int gi = -1;                     // index among delta-net layers
    int ai = -1;                     // index among attention layers (KV cache)
    Mat IN;                          // delta-net: [q|k|v | z | beta | alpha] x D; attention: [q/gate | k | v] x D
    Mat OUT, G, U, DN;               // output projection, FFN gate / up / down
    Mat EH;                          // MTP block: eh_proj [D x 2D]
    id<MTLBuffer> kvH, ehH;          // MTP block: FP16 copies of the k|v rows of IN and of eh_proj (prompt processing)
    id<MTLBuffer> small;             // f32 parameters, element offsets below
    size_t oN1 = 0, oN2 = 0, oConv = 0, oDt = 0, oA = 0, oSN = 0, oQN = 0, oKN = 0, oEN = 0, oHN = 0, oHeadN = 0;
};

}  // namespace

// ====================================================================================================
class EngineImpl final : public Engine {
public:
    EngineImpl(const GGUF & gguf, const EngineOptions & opt);
    ~EngineImpl() override;

    int n_vocab() const override { return hp.vocab; }
    int max_ctx() const override { return opt.max_ctx; }
    int n_embd() const override { return hp.D; }
    void set_image(int image, int nx, int ny, std::vector<float> rows) override;
    void drop_image(int image) override;
    bool set_prompt(const std::vector<int32_t> & tokens, const std::function<bool(int, int)> & progress) override;
    void append(int32_t token) override;
    const float * logits() override { return (const float *) bLogits.contents + (size_t) curRow * hp.vocab; }
    int n_ctx_used() const override { return (int) seq.size(); }
    const std::vector<int32_t> & tokens() const override { return seq; }
    void reset() override;
    EngineTimings timings() const override { return tm; }

private:
    // ---- setup
    void load_hparams(const GGUF & g);
    void build_library();
    void load_weights(const GGUF & g);
    void alloc_state();
    id<MTLBuffer> new_buf(size_t bytes, bool touch = false);
    id<MTLComputePipelineState> pipe(const char * name, int fcB = -1, int fcMode = 0, int fcFmt = 0);
    Mat load_mat(const std::vector<const GGTensor *> & ts, uint32_t K, bool mainFile = true);
    // Hadamard-folded weights (GGUF "prism.hadamard")
    std::set<std::string> rotNames;       // weights stored as W D H
    std::map<uint32_t, std::vector<float>> signVals;   // D by input width
    std::map<uint32_t, id<MTLBuffer>> signBufs;
    bool embInv = false;                  // token embeddings are stored rotated
    bool gdnGrouped = false;              // ssm_out reads its value heads in grouped order
    const std::vector<float> & signs(uint32_t K);
    void rot(const Mat & M, B x, uint32_t ldx, int n);

    // ---- dispatch helpers
    void begin();
    void flush(bool wait);
    template <typename T>
    void enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out);
    template <typename T>
    void groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t threads);
    template <typename T>
    void threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty);
    void gemm(const char * name, B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc);
    int AQ = 32, AC = 128, ANSG = 4;   // attention tile: query rows, keys, SIMD groups (kernels.metal)
    int gcol = 8;                       // delta-net state columns per SIMD group (kernels.metal GCOL)
    int mvr = 2;                        // weight rows per SIMD group of the generation mat-vec (kernels.metal MVR)
    int fakePos = 0;                    // profiling aid: pretend prompt batches start this much later
    int fcB = -1, fcMode = 0, fcFmt = 0;   // function constants for the next dispatch
    void fc(int b, int mode = 0, int fmt = 0) { fcB = b; fcMode = mode; fcFmt = fmt; }

    // ---- forward
    void ensure_kv(int upto);
    void embed_rows(const GGTensor * emb, const int32_t * toks, int n, float * dst);
    void fill_rope(id<MTLBuffer> buf, int idx0, int n, const int32_t * toks);
    // images and rotary positions
    struct Image { int nx = 0, ny = 0; std::shared_ptr<const std::vector<float>> rows; };
    std::mutex imgMu;
    std::map<int, Image> images;
    struct RPos { int32_t t, h, w, after; };   // rotary position of a token; `after`: the counter once its item is complete
    std::vector<RPos> spos;                    // one per token of seq
    void positions(const int32_t * toks, int n, int idx0, RPos * out);
    void seq_push(const int32_t * toks, int n);
    void expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t row0 = 0, uint32_t step = 1, uint32_t rFrom = 0, uint32_t rCount = 0);
    void dequant(const LayerW & L, id<MTLBuffer> dst);
    void forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits, int snapN);
    // shared layer pieces (N tokens; P rows ldp apart)
    void gdn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B CQ, B GB, uint32_t slot0, uint32_t mask);
    void attn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B QG, id<MTLBuffer> rope, bool kvOnly);
    // generation
    void mv(int Bn, int mode, const Mat & W, B x, uint32_t ldx, B y, uint32_t ldy, id<MTLBuffer> gate = nil, uint32_t rFrom = 0, uint32_t rCount = 0);
    void dec_attention(const LayerW & L, int Bn, int pos0, B P, uint32_t ldp, B outH, uint32_t ldo);
    void dec_ffn(const LayerW & L, int Bn, B cur);
    void run_pass(const int32_t * toks, int Bn, int pos, int nTrue);
    int32_t mtp_run(const float * h, const int32_t * toks, int n, int pos0, bool full);
    void settle();
    int32_t mtp_catch_up(const int32_t * next, bool full);

    // optional stage profiler (QW_PROF=1): forces a GPU sync after each stage
    bool profOn = false, statOn = false;
    float statMaxAct = 0;
    double profT = 0;
    std::map<std::string, double> profAcc;
    void prof(const char * label) {
        if (!profOn) return;
        flush(true);
        const double t = now_s();
        profAcc[label] += t - profT;
        profT = t;
    }
    void prof_report(const char * what, int n);

    // Residency set: without it macOS un-wires idle GPU buffers within a second or two and the next
    // large batch pays hundreds of milliseconds to map the weights again.
    id<MTLResidencySet> rset;
    std::mutex rsetMu;
    bool rsetDirty = false;
    std::thread heartbeat;
    std::atomic<bool> hbStop{false};
    std::atomic<double> lastUse{0};
    void rset_commit();
    void drop_buf(id<MTLBuffer> b);
    void touch_use() { lastUse.store(now_s()); }

    EngineOptions opt;
    HParams hp;
    EngineTimings tm;
    const GGTensor * tokEmbd = nullptr;
    const GGTensor * mtpEmbd = nullptr;   // embeddings the MTP block sees
    std::unique_ptr<GGUF> mtpFile;        // optional separate file holding the MTP block
    bool hasMtp = false;
    bool force8 = false;                  // QW_FORCE_Q8: store every quantized tensor as 8-bit rows
    size_t fmtBytes[F_COUNT] = {};

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;

    // dimensions
    uint32_t D = 0, FF = 0, DQ = 0, DKV = 0, GQK = 0, GV = 0, GC = 0, GIN = 0, AIN = 0, LDX = 0;
    int nGdn = 0, nAttn = 0;

    // weights
    std::vector<LayerW> layers;      // nLayers (+ 1: the MTP block)
    Mat head, headDraft;             // output head; the copy the MTP drafts use (8-bit if the head is FP16)
    id<MTLBuffer> bOutNorm;
    id<MTLBuffer> bWf;               // FP16 scratch: [IN | OUT | GU | DN] of the layer being processed
    size_t wfIN = 0, wfOUT = 0, wfGU = 0, wfDN = 0;      // byte offsets

    // recurrent state
    id<MTLBuffer> bS;                // delta-net states [nGdn][GVH][DS][DS] f32
    id<MTLBuffer> bSnap;             // copy of the states at a position inside the last batch
    id<MTLBuffer> bHist;             // raw q|k|v projections of the last positions [nGdn][HSLOTS][GC]
    id<MTLBuffer> bCQr, bGBr;        // processed q|k|v and gates of the last positions (generation)
    int gdnPos = 0;                  // delta-net states include positions < gdnPos
    int mtpPos = 0;                  // the MTP block's KV cache holds true inputs for positions < mtpPos
    int kvCap = 0;
    std::vector<id<MTLBuffer>> kvK, kvV;   // per attention layer, last = MTP block
    std::vector<int32_t> seq;

    // speculation: the last pass evaluated passN tokens starting at position passPos
    int passPos = 0, passN = 0, curRow = 0;
    int32_t passTok[BMAX] = {0, 0, 0, 0};
    std::vector<float> hTail;        // trunk output (normalized) of the pass rows [BMAX][D]
    long statPasses = 0, statDrafted = 0, statAccepted = 0;
    long statDr[BMAX] = {0, 0, 0, 0}, statAc[BMAX] = {0, 0, 0, 0};
    float passProb[BMAX] = {0, 0, 0, 0};
    std::vector<float> draftTmp;
    float draftProb = 0;             // probability the draft head gave its last argmax
    float draftMin = 0.2f;           // keep drafting while the joint probability of the drafts stays above this

    struct Checkpoint {
        int pos = 0;
        bool promptEnd = false;
        std::vector<float> S, hist, h, logits;
    };
    std::vector<Checkpoint> ckpts;   // sorted by pos
    void save_checkpoint(bool promptEnd);
    void make_checkpoint(int pos, const float * S, const float * h, const float * lg);
    bool restore_checkpoint(int maxPos, bool needLogits = false);

    // scratch
    int NB_ = 0;
    id<MTLBuffer> bEmbF, bCur, bXh, bP, bCQ, bGB, bO, bOh, bA, bH, bAct, bQG, bRope, bHf, bLogits, bDummy;
    id<MTLBuffer> bDCur, bDXh, bDAct, bDP, bDO, bDQG, bDH, bDRope, bDG, bPart, bDraft, bMCur, bMEmb, bMHin, bMH;
    int partChunks = 0;
};

// ----------------------------------------------------------------------------------------------------
id<MTLBuffer> EngineImpl::new_buf(size_t bytes, bool touch) {
    bytes = (bytes + 16383) & ~(size_t) 16383;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("engine: failed to allocate a " + std::to_string(bytes >> 20) + " MiB Metal buffer");
    if (rset) {
        std::lock_guard<std::mutex> lk(rsetMu);
        [rset addAllocation:b];
        rsetDirty = true;
    }
    // fault the pages in from the CPU: first-touch faults taken by GPU writes are far slower
    if (touch) {
        char * p = (char *) b.contents;
        const size_t chunk = 16u << 20, nch = (bytes + chunk - 1) / chunk;
        dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            memset(p + i * chunk, 0, std::min(chunk, bytes - i * chunk));
        });
    }
    return b;
}

void EngineImpl::rset_commit() {
    if (!rset) return;
    std::lock_guard<std::mutex> lk(rsetMu);
    if (rsetDirty) {
        [rset commit];
        [rset requestResidency];
        rsetDirty = false;
    }
}

void EngineImpl::drop_buf(id<MTLBuffer> b) {
    if (!rset || !b) return;
    std::lock_guard<std::mutex> lk(rsetMu);
    [rset removeAllocation:b];
    rsetDirty = true;
}

EngineImpl::~EngineImpl() {
    hbStop.store(true);
    if (heartbeat.joinable()) heartbeat.join();
    if (rset) [rset endResidency];
}

id<MTLComputePipelineState> EngineImpl::pipe(const char * name, int b, int mode, int fmt) {
    char key[96];
    snprintf(key, sizeof key, "%s/%d/%d/%d", name, b, mode, fmt);
    auto it = pipes.find(key);
    if (it != pipes.end()) return it->second;
    NSError * err = nil;
    id<MTLFunction> fn;
    if (b >= 0) {
        MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
        const uint32_t vals[3] = {(uint32_t) b, (uint32_t) mode, (uint32_t) fmt};
        for (int i = 0; i < 3; ++i) [cv setConstantValue:&vals[i] type:MTLDataTypeUInt atIndex:i];
        fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
    } else {
        fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    }
    if (!fn) throw std::runtime_error(std::string("engine: missing kernel ") + name);
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) throw std::runtime_error(std::string("engine: pipeline ") + name + ": " + err.localizedDescription.UTF8String);
    pipes[key] = ps;
    return ps;
}

void EngineImpl::begin() {
    if (!cb) {
        rset_commit();
        cb = [queue commandBuffer];
        enc = [cb computeCommandEncoder];
    }
}

void EngineImpl::flush(bool wait) {
    if (!cb) return;
    [enc endEncoding];
    [cb commit];
    if (wait) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            std::string msg = cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
            cb = nil; enc = nil;
            throw std::runtime_error("engine: GPU command buffer failed: " + msg);
        }
    }
    cb = nil;
    enc = nil;
}

template <typename T>
void EngineImpl::enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out) {
    begin();
    id<MTLComputePipelineState> ps = pipe(name, fcB, fcMode, fcFmt);
    fcB = -1; fcMode = 0; fcFmt = 0;
    [enc setComputePipelineState:ps];
    [enc setBytes:&args length:sizeof(T) atIndex:0];
    int i = 1;
    for (const B & b : bufs) [enc setBuffer:b.buf offset:b.off atIndex:i++];
    *out = ps;
}

template <typename T>
void EngineImpl::groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads) {
    if (gx == 0 || gy == 0) { fcB = -1; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void EngineImpl::threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty) {
    if (tx == 0 || ty == 0) { fcB = -1; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    const size_t w = ps.threadExecutionWidth;
    const size_t h = std::max<size_t>(1, ps.maxTotalThreadsPerThreadgroup / w);
    [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(std::min(w, tx), std::min(h, ty), 1)];
}

void EngineImpl::gemm(const char * name, B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc) {
    GemmArgs a{N, M, K, ldb, ldc, 0, 0, 0};
    groups(name, a, {bB, bA, bC}, (M + 63) / 64, (N + 63) / 64, 128);
}

// ----------------------------------------------------------------------------------------------------
void EngineImpl::load_hparams(const GGUF & g) {
    const std::string arch = g.str("general.architecture");
    if (arch != "qwen35") throw std::runtime_error("engine: unsupported architecture " + arch);
    auto key = [&](const char * k) { return arch + "." + k; };
    hp.D = (int) g.u64(key("embedding_length"));
    hp.FF = (int) g.u64(key("feed_forward_length"));
    hp.NH = (int) g.u64(key("attention.head_count"));
    hp.NKV = (int) g.u64(key("attention.head_count_kv"));
    hp.DH = (int) g.u64(key("attention.key_length"));
    hp.GKH = (int) g.u64(key("ssm.group_count"));
    hp.GVH = (int) g.u64(key("ssm.time_step_rank"));
    hp.DS = (int) g.u64(key("ssm.state_size"));
    hp.NCONV = (int) g.u64(key("ssm.conv_kernel"));
    hp.interval = (int) g.u64(key("full_attention_interval"), 4);
    hp.ropeDims = (int) g.u64(key("rope.dimension_count"));
    hp.ropeBase = (float) g.f64(key("rope.freq_base"));
    if (g.has(key("rope.dimension_sections"))) {
        const std::vector<int64_t> sec = g.int_array(key("rope.dimension_sections"));
        if (sec.size() < 3 || sec[0] + sec[1] + sec[2] != hp.ropeDims / 2 || (sec.size() > 3 && sec[3] != 0))
            throw std::runtime_error("engine: unexpected rope.dimension_sections");
        for (int i = 0; i < 3; ++i) hp.ropeSec[i] = (int) sec[i];
    }
    hp.eps = (float) g.f64(key("attention.layer_norm_rms_epsilon"));
    const int nextn = (int) g.u64(key("nextn_predict_layers"), 0);
    hp.nLayers = (int) g.u64(key("block_count")) - nextn;
    hp.vocab = (int) g.get("token_embd.weight").dims[1];

    if (hp.D != 5120 || hp.FF != 17408 || hp.NH != 24 || hp.NKV != 4 || hp.DH != 256 || hp.GKH != 16 || hp.GVH != 48 ||
        hp.DS != 128 || hp.NCONV != 4 || hp.ropeDims != 64 || nextn > 1 || hp.nLayers != 64 ||
        (int) g.u64(key("ssm.inner_size")) != hp.GVH * hp.DS || g.u64(key("attention.value_length")) != (uint64_t) hp.DH) {
        throw std::runtime_error("engine: this build is specialised for Qwen3.8-27B; unexpected model dimensions");
    }
    hasMtp = nextn == 1;
    if (mtpFile) {
        if (mtpFile->str("general.architecture") != arch || !mtpFile->find("blk." + std::to_string(hp.nLayers) + ".nextn.eh_proj.weight"))
            throw std::runtime_error("engine: " + mtpFile->path() + " does not hold a draft (MTP) block for this model");
        hasMtp = true;
    }
    if (g.has("prism.hadamard.version")) {
        if (g.u64("prism.hadamard.version") != 1 || g.u64("prism.hadamard.block_size") != 1024 ||
            g.str("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard" ||
            g.str("prism.hadamard.axis") != "input-last-dimension")
            throw std::runtime_error("engine: unsupported Hadamard folding (prism.hadamard) in this file");
        const std::string mode = g.str("prism.hadamard.sign_mode");
        if (mode == "explicit") {
            const std::vector<int64_t> widths = g.int_array("prism.hadamard.sign_widths"), vals = g.int_array("prism.hadamard.sign_values");
            size_t off = 0;
            for (int64_t w : widths) {
                if (w <= 0 || w % 1024 || off + (size_t) w > vals.size()) throw std::runtime_error("engine: bad prism.hadamard sign table");
                std::vector<float> & v = signVals[(uint32_t) w];
                v.resize((size_t) w);
                for (int64_t i = 0; i < w; ++i) v[i] = vals[off + i] < 0 ? -1.0f : 1.0f;
                off += (size_t) w;
            }
        } else if (mode != "identity") {
            throw std::runtime_error("engine: unsupported prism.hadamard.sign_mode " + mode);
        }
        for (const std::string & n : g.str_array("prism.hadamard.weight_names")) rotNames.insert(n);
        if (g.has("prism.hadamard.inverse_weight_names"))
            for (const std::string & n : g.str_array("prism.hadamard.inverse_weight_names")) {
                if (n != "token_embd.weight") throw std::runtime_error("engine: unsupported Hadamard-latent table " + n);
                embInv = true;
            }
        gdnGrouped = g.boolean("prism.hadamard.gdn_v_grouped", false);
    }
    D = hp.D; FF = hp.FF;
    DQ = hp.NH * hp.DH; DKV = hp.NKV * hp.DH;
    GQK = hp.GKH * hp.DS; GV = hp.GVH * hp.DS; GC = 2 * GQK + GV;
    GIN = GC + GV + 2 * hp.GVH;
    AIN = 2 * DQ + 2 * DKV;
    LDX = FF;
}

void EngineImpl::build_library() {
    NSString * src = [[NSString alloc] initWithBytes:kernels_metal_src length:kernels_metal_src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions * o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_0;
    o.preprocessorMacros = @{
        @"D": @(hp.D), @"FF": @(hp.FF), @"NH": @(hp.NH), @"NKV": @(hp.NKV), @"DH": @(hp.DH), @"GKH": @(hp.GKH),
        @"GVH": @(hp.GVH), @"DS": @(hp.DS), @"NCONV": @(hp.NCONV),
        @"AQ": @(AQ), @"AC": @(AC), @"ANSG": @(ANSG), @"GCOL": @(gcol), @"MVR": @(mvr),
    };
    NSError * err = nil;
    lib = [dev newLibraryWithSource:src options:o error:&err];
    if (!lib) throw std::runtime_error(std::string("engine: kernel compilation failed: ") + err.localizedDescription.UTF8String);
}

// ----------------------------------------------------------------------------------------------------
// Load the rows of several tensors (all K wide) as one matrix; adjacent tensors of one format share a segment.
const std::vector<float> & EngineImpl::signs(uint32_t K) {
    auto it = signVals.find(K);
    if (it == signVals.end()) {
        if (!signVals.empty() || K % 1024) throw std::runtime_error("engine: no Hadamard sign vector for width " + std::to_string(K));
        it = signVals.emplace(K, std::vector<float>(K, 1.0f)).first;   // sign_mode identity
    }
    return it->second;
}

// x -> H (D x) in place on n half rows, for the input of a Hadamard-folded matrix
void EngineImpl::rot(const Mat & M, B x, uint32_t ldx, int n) {
    if (!M.rot) return;
    id<MTLBuffer> sb = signBufs[M.K];
    if (!sb) {
        const std::vector<float> & v = signs(M.K);
        sb = new_buf(M.K * 4);
        memcpy(sb.contents, v.data(), (size_t) M.K * 4);
        signBufs[M.K] = sb;
    }
    HadArgs a{(uint32_t) n, ldx, 0, 0};
    groups("k_hadamard", a, {x, B(sb)}, M.K / 1024, n, 32);
}

Mat EngineImpl::load_mat(const std::vector<const GGTensor *> & ts, uint32_t K, bool mainFile) {
    Mat M;
    M.K = K;
    struct Part { const GGTensor * t; int fmt; size_t off; bool fold; };
    for (const GGTensor * t : ts) M.rot = M.rot || (mainFile && rotNames.count(t->name));
    const float * sgn = M.rot ? signs(K).data() : nullptr;
    std::vector<Part> parts;
    size_t off = 0;
    for (const GGTensor * t : ts) {
        if (t->dims.size() != 2 || t->dims[0] != K || K % 256 || t->dims[1] % 8)
            throw std::runtime_error("engine: unexpected shape for tensor " + t->name);
        const uint32_t rows = (uint32_t) t->dims[1];
        // a plain tensor next to folded ones is folded here (W -> W D H), which makes it dense
        const bool fold = M.rot && !rotNames.count(t->name);
        const int fmt = fold ? (native_fmt(t->type, K, true) == F_H ? F_H : F_Q8) : native_fmt(t->type, K, force8);
        if (M.segs.empty() || M.segs.back().fmt != fmt) {
            off = (off + 15) & ~(size_t) 15;
            Seg sg;
            sg.fmt = fmt; sg.row0 = M.rows; sg.off = off;
            M.segs.push_back(sg);
        }
        M.segs.back().rows += rows;
        parts.push_back({t, fmt, off, fold});
        off += (size_t) rows * fmt_row_bytes(fmt, K);
        fmtBytes[fmt] += (size_t) rows * fmt_row_bytes(fmt, K);
        M.rows += rows;
    }
    M.buf = new_buf(off + 65536);
    uint8_t * base = (uint8_t *) M.buf.contents;
    for (const Part & pt : parts) {
        const size_t rows = pt.t->dims[1], rowB = fmt_row_bytes(pt.fmt, K), per = 16;
        const uint8_t * src = pt.t->data;
        const uint32_t type = pt.t->type;
        const int fmt = pt.fmt;
        const bool fold = pt.fold;
        uint8_t * dst = base + pt.off;
        dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            std::vector<float> tmp(K);
            for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) {
                if (!fold) { encode_row(type, src, r, K, fmt, dst + r * rowB, tmp.data()); continue; }
                dequant_range(type, src, r * K, (r + 1) * K, tmp.data());
                for (size_t i = 0; i < K; ++i) tmp[i] *= sgn[i];
                fwht_blocks(tmp.data(), K, 1024);
                encode_f32(tmp.data(), K, fmt, dst + r * rowB);
            }
        });
    }
    return M;
}

void EngineImpl::load_weights(const GGUF & g) {
    const double t0 = now_s();
    auto copy_f32 = [&](const GGUF & s, const std::string & name, float * dst, size_t n) {
        const GGTensor & t = s.get(name);
        if (t.type != GG_F32 || t.nelements() != n) throw std::runtime_error("engine: unexpected type/shape for tensor " + t.name);
        memcpy(dst, t.data, n * 4);
    };
    auto check = [&](const Mat & M, uint32_t rows, const std::string & what) {
        if (M.rows != rows) throw std::runtime_error("engine: unexpected shape for " + what);
    };

    tokEmbd = &g.get("token_embd.weight");
    if (tokEmbd->dims.size() != 2 || tokEmbd->dims[0] != D || !dequant_supported(tokEmbd->type))
        throw std::runtime_error("engine: unsupported token embedding tensor");
    mtpEmbd = tokEmbd;

    // output head; if it is FP16 the drafts use an 8-bit copy
    head = load_mat({&g.get("output.weight")}, D);
    check(head, hp.vocab, "output.weight");
    if (hasMtp && mtpFile && getenv("QW_MTP_OWN")) {
        // experiment: the draft block uses the embeddings and the head of its own file
        mtpEmbd = &mtpFile->get("token_embd.weight");
        headDraft = load_mat({&mtpFile->get("output.weight")}, D, false);
        check(headDraft, hp.vocab, "output.weight (draft file)");
    } else if (hasMtp && head.direct()) {
        headDraft.K = D; headDraft.rows = hp.vocab;
        Seg sg;
        sg.fmt = F_Q8; sg.rows = hp.vocab;
        headDraft.segs.push_back(sg);
        headDraft.buf = new_buf((size_t) hp.vocab * fmt_row_bytes(F_Q8, D) + 65536);
        QArgs a{(uint32_t) hp.vocab, D, (uint32_t) fmt_row_bytes(F_Q8, D), 0};
        threads("k_f16_to_q8", a, {B(head.buf), B(headDraft.buf)}, D / 32, hp.vocab);
    } else {
        headDraft = head;
    }
    bOutNorm = new_buf(D * 4);
    copy_f32(g, "output_norm.weight", (float *) bOutNorm.contents, D);

    layers.resize(hp.nLayers + (hasMtp ? 1 : 0));
    nGdn = nAttn = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        LayerW & L = layers[il];
        const bool mtp = il == hp.nLayers;
        const GGUF & s = mtp && mtpFile ? *mtpFile : g;
        L.attn = mtp || (il + 1) % hp.interval == 0;
        const std::string p = "blk." + std::to_string(il) + ".";
        auto T = [&](const char * n) { return &s.get(p + n); };
        const bool mf = &s == &g;
        L.small = new_buf((2 * D + GC * hp.NCONV + 2 * hp.GVH + hp.DS + 2 * hp.DH + 3 * D) * 4);
        float * sm = (float *) L.small.contents;
        size_t so = 0;
        L.oN1 = so; so += D; L.oN2 = so; so += D;
        copy_f32(s, p + "attn_norm.weight", sm + L.oN1, D);
        copy_f32(s, p + "post_attention_norm.weight", sm + L.oN2, D);
        if (!L.attn) {
            L.gi = nGdn++;
            L.IN = load_mat({T("attn_qkv.weight"), T("attn_gate.weight"), T("ssm_beta.weight"), T("ssm_alpha.weight")}, D, mf);
            check(L.IN, GIN, p + "attn_qkv/attn_gate/ssm_beta/ssm_alpha");
            L.OUT = load_mat({T("ssm_out.weight")}, GV, mf);
            check(L.OUT, D, p + "ssm_out.weight");
            L.oConv = so; so += GC * hp.NCONV;
            L.oDt = so; so += hp.GVH; L.oA = so; so += hp.GVH; L.oSN = so; so += hp.DS;
            const GGTensor & tc = s.get(p + "ssm_conv1d.weight");
            if (tc.type != GG_F32 || tc.dims.size() != 2 || tc.dims[0] != (uint64_t) hp.NCONV || tc.dims[1] != GC)
                throw std::runtime_error("engine: unexpected shape for " + tc.name);
            memcpy(sm + L.oConv, tc.data, (size_t) GC * hp.NCONV * 4);
            copy_f32(s, p + "ssm_dt.bias", sm + L.oDt, hp.GVH);
            copy_f32(s, p + "ssm_a", sm + L.oA, hp.GVH);
            copy_f32(s, p + "ssm_norm.weight", sm + L.oSN, hp.DS);
        } else {
            L.ai = nAttn++;
            L.IN = load_mat({T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight")}, D, mf);
            check(L.IN, AIN, p + "attn_q/attn_k/attn_v");
            L.OUT = load_mat({T("attn_output.weight")}, DQ, mf);
            check(L.OUT, D, p + "attn_output.weight");
            L.oQN = so; so += hp.DH; L.oKN = so; so += hp.DH;
            copy_f32(s, p + "attn_q_norm.weight", sm + L.oQN, hp.DH);
            copy_f32(s, p + "attn_k_norm.weight", sm + L.oKN, hp.DH);
            if (mtp) {
                L.EH = load_mat({T("nextn.eh_proj.weight")}, 2 * D, mf);
                check(L.EH, D, p + "nextn.eh_proj.weight");
                L.oEN = so; so += D; L.oHN = so; so += D; L.oHeadN = so; so += D;
                copy_f32(s, p + "nextn.enorm.weight", sm + L.oEN, D);
                copy_f32(s, p + "nextn.hnorm.weight", sm + L.oHN, D);
                if (s.find(p + "nextn.shared_head_norm.weight")) copy_f32(s, p + "nextn.shared_head_norm.weight", sm + L.oHeadN, D);
                else memcpy(sm + L.oHeadN, bOutNorm.contents, D * 4);
                // FP16 copies of what prompt processing needs from this block
                L.ehH = new_buf((size_t) D * 2 * D * 2 + 65536, true);
                expand(L.EH, L.ehH, 0);
                L.kvH = new_buf((size_t) 2 * DKV * D * 2 + 65536, true);
                expand(L.IN, L.kvH, 0, 0, 1, 2 * DQ, 2 * DKV);
            }
        }
        L.G = load_mat({T("ffn_gate.weight")}, D, mf);
        L.U = load_mat({T("ffn_up.weight")}, D, mf);
        check(L.G, FF, p + "ffn_gate.weight");
        check(L.U, FF, p + "ffn_up.weight");
        L.DN = load_mat({T("ffn_down.weight")}, FF, mf);
        check(L.DN, D, p + "ffn_down.weight");
        if (L.G.rot != L.U.rot) throw std::runtime_error("engine: " + p + "ffn_gate and ffn_up must both be Hadamard-folded or neither");
        flush(false);
    }
    flush(true);

    wfIN = 0;
    wfOUT = wfIN + (size_t) GIN * D * 2;
    wfGU = wfOUT + (size_t) D * DQ * 2;
    wfDN = wfGU + (size_t) 2 * FF * D * 2;
    bWf = new_buf(wfDN + (size_t) D * FF * 2 + 65536, true);
    if (opt.verbose) {
        fprintf(stderr, "engine: weights loaded in %.2fs:", now_s() - t0);
        for (int f = 0; f < F_COUNT; ++f)
            if (fmtBytes[f]) fprintf(stderr, " %s %.2f GB;", fmt_name(f), (double) fmtBytes[f] / 1e9);
        fprintf(stderr, " draft block: %s\n", !hasMtp ? "none" : mtpFile ? mtpFile->path().c_str() : "built in");
    }
}

void EngineImpl::alloc_state() {
    NB_ = std::max(64, opt.batch);
    const size_t N = NB_;
    bS = new_buf((size_t) nGdn * GV * hp.DS * 4, true);
    bSnap = new_buf((size_t) nGdn * GV * hp.DS * 4, true);
    bHist = new_buf((size_t) nGdn * HSLOTS * GC * 4, true);
    bCQr = new_buf((size_t) nGdn * HSLOTS * GC * 4, true);
    bGBr = new_buf((size_t) nGdn * HSLOTS * 2 * hp.GVH * 4, true);
    kvK.resize(nAttn);
    kvV.resize(nAttn);

    bEmbF = new_buf(N * D * 4, true);
    bCur = new_buf(N * D * 4, true);
    bXh = new_buf(N * 2 * D * 2, true);
    bP = new_buf(N * GIN * 4, true);
    bCQ = new_buf(N * GC * 4, true);
    bGB = new_buf(N * 2 * hp.GVH * 4, true);
    bO = new_buf(N * GV * 4, true);
    bOh = new_buf(N * DQ * 2, true);
    bA = new_buf(N * D * 4, true);
    bH = new_buf(N * 2 * FF * 4, true);
    bAct = new_buf(N * FF * 2, true);
    bQG = new_buf(N * DQ * 2, true);
    bRope = new_buf(N * 64 * 4, true);
    bHf = new_buf(N * D * 4, true);
    bLogits = new_buf((size_t) BMAX * hp.vocab * 4, true);
    bDummy = new_buf(65536, true);

    bDCur = new_buf(BMAX * D * 4, true);
    bDXh = new_buf((size_t) BMAX * LDX * 2, true);
    bDAct = new_buf((size_t) BMAX * FF * 2, true);
    bDP = new_buf((size_t) BMAX * GIN * 4, true);
    bDO = new_buf((size_t) BMAX * GV * 4, true);
    bDQG = new_buf((size_t) BMAX * DQ * 2, true);
    bDH = new_buf(BMAX * D * 4, true);
    bDRope = new_buf(BMAX * 64 * 4, true);
    bDG = new_buf((size_t) BMAX * FF * 4, true);
    bDraft = new_buf((size_t) hp.vocab * 4, true);
    bMCur = new_buf((BMAX + 1) * D * 4, true);
    bMEmb = new_buf((BMAX + 1) * D * 4, true);
    bMHin = new_buf((BMAX + 1) * D * 4, true);
    bMH = new_buf((BMAX + 1) * D * 4, true);
    hTail.assign((size_t) BMAX * D, 0.0f);
    reset();
}

// ----------------------------------------------------------------------------------------------------
// checkpoints: the delta-net state is not rewindable, so the prompt cache keeps snapshots of it
// ----------------------------------------------------------------------------------------------------
void EngineImpl::save_checkpoint(bool promptEnd) {
    const int pos = (int) seq.size();
    if (pos == 0 || gdnPos != pos) return;
    make_checkpoint(pos, (const float *) bS.contents, hTail.data() + (size_t) curRow * D, promptEnd ? logits() : nullptr);
}

// Snapshot at `pos`: delta-net states S, the trunk output h of position pos - 1 and, for a prompt end, the
// logits.  The convolution history of the positions before `pos` must still be in the ring.
void EngineImpl::make_checkpoint(int pos, const float * S, const float * h, const float * lg) {
    for (size_t i = 0; i < ckpts.size();) {
        if (ckpts[i].pos == pos) ckpts.erase(ckpts.begin() + i);
        else ++i;
    }
    Checkpoint c;
    c.pos = pos;
    c.promptEnd = lg != nullptr;
    const size_t ns = (size_t) nGdn * GV * hp.DS;
    c.S.resize(ns);
    float * dst = c.S.data();
    const int ng = nGdn;
    dispatch_apply(ng, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const size_t per = ns / ng;
        memcpy(dst + i * per, S + i * per, per * 4);
    });
    const int nh = hp.NCONV - 1;
    c.hist.resize((size_t) nGdn * nh * GC);
    const float * H = (const float *) bHist.contents;
    for (int g = 0; g < nGdn; ++g)
        for (int j = 0; j < nh; ++j) {
            const int p = pos - nh + j;
            float * d = c.hist.data() + ((size_t) g * nh + j) * GC;
            if (p >= 0) memcpy(d, H + ((size_t) g * HSLOTS + (p & (HSLOTS - 1))) * GC, GC * 4);
            else memset(d, 0, GC * 4);
        }
    c.h.assign(h, h + D);
    if (lg) c.logits.assign(lg, lg + hp.vocab);
    ckpts.push_back(std::move(c));
    std::sort(ckpts.begin(), ckpts.end(), [](const Checkpoint & a, const Checkpoint & b) { return a.pos < b.pos; });
    // bound memory (about 160 MB each): keep the newest two, thin out the rest where they are densest
    while (ckpts.size() > 8) {
        size_t victim = 0;
        int best = INT32_MAX;
        for (size_t i = 0; i + 2 < ckpts.size(); ++i) {
            const int gap = ckpts[i].pos - (i ? ckpts[i - 1].pos : 0);
            if (gap < best) { best = gap; victim = i; }
        }
        ckpts.erase(ckpts.begin() + victim);
    }
}

// restore the newest checkpoint at or below maxPos; false if there is none
bool EngineImpl::restore_checkpoint(int maxPos, bool needLogits) {
    int best = -1;
    for (int i = (int) ckpts.size() - 1; i >= 0; --i) {
        if (ckpts[i].pos > maxPos) continue;
        if (needLogits && (ckpts[i].pos != maxPos || ckpts[i].logits.empty())) break;
        best = i;
        break;
    }
    if (best < 0) return false;
    const Checkpoint & c = ckpts[best];
    const size_t ns = c.S.size();
    float * S = (float *) bS.contents;
    const float * src = c.S.data();
    dispatch_apply(nGdn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const size_t per = ns / nGdn;
        memcpy(S + i * per, src + i * per, per * 4);
    });
    const int nh = hp.NCONV - 1;
    float * H = (float *) bHist.contents;
    for (int g = 0; g < nGdn; ++g)
        for (int j = 0; j < nh; ++j) {
            const int p = c.pos - nh + j;
            if (p >= 0) memcpy(H + ((size_t) g * HSLOTS + (p & (HSLOTS - 1))) * GC, c.hist.data() + ((size_t) g * nh + j) * GC, GC * 4);
        }
    seq.resize(c.pos);
    spos.resize(c.pos);
    gdnPos = c.pos;
    mtpPos = c.pos;
    passPos = c.pos - 1; passN = 1; curRow = 0;
    passTok[0] = seq.back();
    memcpy(hTail.data(), c.h.data(), D * 4);
    if (needLogits) memcpy(bLogits.contents, c.logits.data(), c.logits.size() * 4);
    ckpts.erase(ckpts.begin() + best + 1, ckpts.end());
    return true;
}

void EngineImpl::reset() {
    flush(true);
    ckpts.clear();
    seq.clear();
    spos.clear();
    gdnPos = 0;
    mtpPos = 0;
    passPos = 0; passN = 0; curRow = 0;
    memset(bS.contents, 0, bS.length);
    memset(bHist.contents, 0, bHist.length);
    std::fill(hTail.begin(), hTail.end(), 0.0f);
}

void EngineImpl::ensure_kv(int upto) {
    if (upto <= kvCap) return;
    int cap = std::max(kvCap, 8192);
    while (cap < upto + 256) cap *= 2;   // slack: attention reads whole key tiles
    flush(true);
    for (int v = 0; v < nAttn; ++v) {
        id<MTLBuffer> k = new_buf((size_t) cap * DKV * 2, true), vv = new_buf((size_t) cap * DKV * 2, true);
        if (kvCap > 0) {
            memcpy(k.contents, kvK[v].contents, (size_t) kvCap * DKV * 2);
            memcpy(vv.contents, kvV[v].contents, (size_t) kvCap * DKV * 2);
        }
        drop_buf(kvK[v]);
        drop_buf(kvV[v]);
        kvK[v] = k;
        kvV[v] = vv;
    }
    kvCap = cap;
    partChunks = cap / CHUNK_KEYS + 1;
    drop_buf(bPart);
    bPart = new_buf((size_t) hp.NKV * partChunks * AQ * (hp.DH + 4) * 4, true);
}

// ----------------------------------------------------------------------------------------------------
// small host-side helpers
// ----------------------------------------------------------------------------------------------------
void EngineImpl::embed_rows(const GGTensor * emb, const int32_t * toks, int n, float * dst) {
    const uint8_t * base = emb->data;
    const uint32_t type = emb->type;
    const uint32_t d = D;
    const int vocab = hp.vocab;
    const float * sg = emb == tokEmbd && embInv ? signs(D).data() : nullptr;
    // rows of image embeddings are used as they are
    std::vector<const float *> rowv(n, nullptr);
    std::vector<std::shared_ptr<const std::vector<float>>> hold;
    {
        std::lock_guard<std::mutex> lk(imgMu);
        for (int i = 0; i < n; ++i) {
            if (toks[i] >= 0) continue;
            const int code = -1 - toks[i], image = code / kMaxImageRows, row = code % kMaxImageRows;
            auto it = images.find(image);
            if (it == images.end() || (size_t) (row + 1) * d > it->second.rows->size())
                throw std::runtime_error("engine: the prompt refers to an image that is not loaded");
            hold.push_back(it->second.rows);
            rowv[i] = it->second.rows->data() + (size_t) row * d;
        }
    }
    const float * const * imgRow = rowv.data();
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const int32_t t = toks[i];
        if (t < 0 && imgRow[i]) { memcpy(dst + i * d, imgRow[i], d * 4); return; }
        if (t < 0 || t >= vocab) { memset(dst + i * d, 0, d * 4); return; }
        dequant_range(type, base, (size_t) t * d, (size_t) (t + 1) * d, dst + i * d);
        if (sg) {
            // a Hadamard-latent table stores rotated rows: h = s * (H z)
            fwht_blocks(dst + i * d, d, 1024);
            for (uint32_t k = 0; k < d; ++k) dst[i * d + k] *= sg[k];
        }
    });
}

void EngineImpl::set_image(int image, int nx, int ny, std::vector<float> rows) {
    if (image < 0 || image >= kMaxImages || nx <= 0 || ny <= 0 || (size_t) nx * ny > (size_t) kMaxImageRows || rows.size() != (size_t) nx * ny * D)
        throw std::runtime_error("engine: bad image embedding");
    std::lock_guard<std::mutex> lk(imgMu);
    images[image] = Image{nx, ny, std::make_shared<const std::vector<float>>(std::move(rows))};
}

void EngineImpl::drop_image(int image) {
    std::lock_guard<std::mutex> lk(imgMu);
    images.erase(image);
}

// Rotary positions of n tokens at sequence indices idx0...  Tokens already in the sequence keep the positions
// they were given; later ones continue from its end (indices past the end are preceded by text tokens: drafts).
// A text token takes one position.  The rows of an image share the time position p of its first row, row r is at
// height p + r / nx and width p + r % nx, and the image takes max(nx, ny) positions.
void EngineImpl::positions(const int32_t * toks, int n, int idx0, RPos * out) {
    const int have = (int) seq.size();
    int32_t prevTok = 0;
    RPos prev{0, 0, 0, 0};
    if (have > 0 && idx0 > 0) {
        prevTok = seq[have - 1];
        prev = spos[have - 1];
        const int gap = idx0 - have;                 // text tokens between the sequence end and idx0
        if (gap > 0) { const int32_t p = prev.after + gap - 1; prev = RPos{p, p, p, p + 1}; prevTok = 0; }
    }
    std::lock_guard<std::mutex> lk(imgMu);
    for (int i = 0; i < n; ++i) {
        const int idx = idx0 + i;
        if (idx < have) { out[i] = spos[idx]; prevTok = seq[idx]; prev = out[i]; continue; }
        const int32_t t = toks[i];
        RPos p;
        if (t >= 0) {
            p = RPos{prev.after, prev.after, prev.after, prev.after + 1};
        } else {
            const int code = -1 - t, image = code / kMaxImageRows, row = code % kMaxImageRows;
            auto it = images.find(image);
            if (it == images.end()) throw std::runtime_error("engine: the prompt refers to an image that is not loaded");
            const int nx = it->second.nx, ny = it->second.ny;
            const bool cont = prevTok < 0 && (-1 - prevTok) / kMaxImageRows == image && (-1 - prevTok) % kMaxImageRows == row - 1;
            const int32_t base = cont ? prev.t : prev.after;
            p = RPos{base, base + row / nx, base + row % nx, base + std::max(nx, ny)};
        }
        out[i] = p; prev = p; prevTok = t;
    }
}

void EngineImpl::seq_push(const int32_t * toks, int n) {
    std::vector<RPos> p(n);
    positions(toks, n, (int) seq.size(), p.data());
    seq.insert(seq.end(), toks, toks + n);
    spos.insert(spos.end(), p.begin(), p.end());
}

// rope[t] = (cos, sin) of the hp.ropeDims / 2 rotary pairs of the token at sequence index idx0 + t.  Pair i turns
// with the time, height or width position (i % 3, interleaved; all equal for text).
void EngineImpl::fill_rope(id<MTLBuffer> buf, int idx0, int n, const int32_t * toks) {
    float * r = (float *) buf.contents;
    const int half = hp.ropeDims / 2;
    double freq[64];
    for (int i = 0; i < half; ++i) freq[i] = pow((double) hp.ropeBase, -(double) i / half);
    std::vector<RPos> rp(n);
    if (fakePos) for (int t = 0; t < n; ++t) rp[t] = RPos{idx0 + t, idx0 + t, idx0 + t, idx0 + t + 1};
    else positions(toks, n, idx0, rp.data());
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < half; ++i) {
            const int ax = i % 3;
            const int32_t pos = ax == 1 && i < 3 * hp.ropeSec[1] ? rp[t].h : ax == 2 && i < 3 * hp.ropeSec[2] ? rp[t].w : rp[t].t;
            const double th = (double) pos * freq[i];
            r[(size_t) t * 2 * half + 2 * i] = (float) cos(th);
            r[(size_t) t * 2 * half + 2 * i + 1] = (float) sin(th);
        }
}

// rows [rFrom, rFrom + rCount) of a matrix -> FP16 rows row0, row0 + step, .. of dst
void EngineImpl::expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t row0, uint32_t step, uint32_t rFrom, uint32_t rCount) {
    if (rCount == 0) rCount = M.rows - rFrom;
    for (const Seg & sg : M.segs) {
        const uint32_t lo = std::max(sg.row0, rFrom), hi = std::min(sg.row0 + sg.rows, rFrom + rCount);
        if (lo >= hi) continue;
        XArgs a{hi - lo, M.K, row0 + (lo - rFrom) * step, step};
        fc(0, 0, sg.fmt);
        threads("k_expand", a, {B(M.buf, sg.off + (size_t) (lo - sg.row0) * fmt_row_bytes(sg.fmt, M.K)), B(dst, dstOff)}, M.K / 32, hi - lo);
    }
}

// expand the weights of a layer into an FP16 buffer laid out [IN | OUT | gate/up interleaved | DN]
void EngineImpl::dequant(const LayerW & L, id<MTLBuffer> dst) {
    if (!L.IN.direct()) expand(L.IN, dst, wfIN);
    expand(L.OUT, dst, wfOUT);
    expand(L.G, dst, wfGU, 0, 2);
    expand(L.U, dst, wfGU, 1, 2);
    expand(L.DN, dst, wfDN);
}

// delta-net: gates, convolution + norms, history.  P rows = [q|k|v raw (GC) | z (GV) | beta | alpha]
void EngineImpl::gdn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B CQ, B GB, uint32_t slot0, uint32_t mask) {
    GatesArgs ga{(uint32_t) N, ldp, GC + GV, slot0, mask, 0, 0, 0};
    threads("k_gdn_gates", ga, {P, B(L.small, L.oDt * 4), B(L.small, L.oA * 4), GB}, hp.GVH, N);
    GPrepArgs pa{(uint32_t) N, pos0, ldp, slot0, mask, hp.eps, 0, 0};
    const size_t ho = (size_t) L.gi * HSLOTS * GC * 4;
    groups("k_gdn_prep", pa, {P, B(L.small, L.oConv * 4), B(bHist, ho), CQ}, GC / hp.DS, N, 32);
    const int cnt = std::min(N, HSLOTS);
    HistArgs ha{(uint32_t) N, (uint32_t) pos0, ldp, (uint32_t) (N - cnt)};
    threads("k_hist_store", ha, {P, B(bHist, ho)}, GC / 4, cnt);
}

// attention: q/k norm + rope, K/V into the cache.  P rows = [q|gate per head | k | v]
void EngineImpl::attn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B QG, id<MTLBuffer> rope, bool kvOnly) {
    APrepArgs a{(uint32_t) N, (uint32_t) pos0, ldp, kvOnly ? (uint32_t) hp.NH : 0u, 1.0f / sqrtf((float) hp.DH), hp.eps, 0, 0};
    groups("k_attn_prep", a, {P, B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(rope), QG, B(kvK[L.ai]), B(kvV[L.ai])},
           (kvOnly ? 0 : hp.NH) + 2 * hp.NKV, N, 32);
}

// ----------------------------------------------------------------------------------------------------
// prompt processing: N tokens at positions pos0.., one or two command buffers
// ----------------------------------------------------------------------------------------------------
void EngineImpl::forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits, int snapN) {
    pos0 += fakePos;
    ensure_kv(pos0 + N);
    profT = now_s();
    embed_rows(tokEmbd, toks, N, (float *) bEmbF.contents);
    memcpy(bCur.contents, bEmbF.contents, (size_t) N * D * 4);
    fill_rope(bRope, pos0, N, toks);
    prof("embed");

    for (int il = 0; il < hp.nLayers; ++il) {
        const LayerW & L = layers[il];
        id<MTLBuffer> wf = bWf;
        dequant(L, wf);
        prof("dequant");
        const B win = L.IN.direct() ? B(L.IN.buf, L.IN.segs[0].off) : B(wf, wfIN);
        NormArgs na{(uint32_t) N, hp.eps, il > 0 ? 1u : 0u, 0, D, 0, 0, 0};
        groups("k_add_norm", na, {B(bCur), B(bA), B(L.small, L.oN1 * 4), B(bXh), B(bDummy)}, N, 1, 32);
        rot(L.IN, B(bXh), D, N);
        prof("norm");
        if (!L.attn) {
            gemm("k_gemm_hh_f", B(bXh), win, B(bP), N, GIN, D, D, GIN);
            prof("gemm in");
            gdn_front(L, N, pos0, B(bP), GIN, B(bCQ), B(bGB), 0, 0xffffffffu);
            prof("gdn prep");
            GdnArgs ga{(uint32_t) N, 0, 0xffffffffu, (uint32_t) N, 0, GV, 1.0f / sqrtf((float) hp.DS), (uint32_t) snapN};
            groups("k_gdn", ga, {B(bCQ), B(bGB), B(bS, (size_t) L.gi * GV * hp.DS * 4), B(bO), B(bSnap, (size_t) L.gi * GV * hp.DS * 4)}, hp.DS / gcol, hp.GVH, 32);
            prof("gdn");
            GPostArgs pa{(uint32_t) N, GIN, GC, DQ, hp.eps, L.OUT.rot && gdnGrouped ? 1u : 0u, 0, 0};
            groups("k_gdn_post", pa, {B(bO), B(bP), B(L.small, L.oSN * 4), B(bOh)}, hp.GVH, N, 32);
            prof("gdn prep");
        } else {
            gemm("k_gemm_hh_f", B(bXh), win, B(bP), N, AIN, D, D, AIN);
            prof("gemm in");
            attn_front(L, N, pos0, B(bP), AIN, B(bQG), bRope, false);
            AttnArgs aa{(uint32_t) N, (uint32_t) pos0, AIN, 0};
            groups("k_attn_mpp", aa, {B(bQG), B(kvK[L.ai]), B(kvV[L.ai]), B(bP), B(bOh)}, (N + AQ - 1) / AQ, hp.NH, 32 * ANSG);
            prof("attention");
        }
        rot(L.OUT, B(bOh), DQ, N);
        gemm("k_gemm_hh_f", B(bOh), B(wf, wfOUT), B(bA), N, D, DQ, DQ, D);
        prof("gemm out");
        NormArgs nb{(uint32_t) N, hp.eps, 1, 0, D, 0, 0, 0};
        groups("k_add_norm", nb, {B(bCur), B(bA), B(L.small, L.oN2 * 4), B(bXh), B(bDummy)}, N, 1, 32);
        rot(L.G, B(bXh), D, N);
        prof("norm");
        gemm("k_gemm_hh_f", B(bXh), B(wf, wfGU), B(bH), N, 2 * FF, D, D, 2 * FF);
        prof("gemm gate/up");
        ActArgs ca{(uint32_t) N, 1, 0, 0};
        threads("k_act", ca, {B(bH), B(bAct), B(bAct)}, FF / 4, N);
        rot(L.DN, B(bAct), FF, N);
        prof("act");
        if (statOn) {
            flush(true);
            const __fp16 * ah = (const __fp16 *) bAct.contents;
            float mx = 0;
            for (size_t i = 0; i < (size_t) N * FF; ++i) mx = std::max(mx, fabsf((float) ah[i]));
            statMaxAct = std::max(statMaxAct, mx);
            fprintf(stderr, "[stat] layer %d max|act| %.1f\n", il, mx);
        }
        for (uint32_t k0 = 0; k0 < FF; k0 += DN_SLICE) {
            GemmSArgs sa{(uint32_t) N, D, FF, FF, D, k0, std::min((uint32_t) DN_SLICE, FF - k0), k0 > 0 ? 1u : 0u};
            groups("k_gemm_hh_f_s", sa, {B(bAct), B(wf, wfDN), B(bA)}, (D + 63) / 64, (N + 63) / 64, 128);
        }
        prof("gemm down");
        if ((il & 7) == 7) flush(false);
    }
    // final norm: h (f32) for the MTP head and the logits
    NormArgs nf{(uint32_t) N, hp.eps, 1, 1, D, 0, 0, 0};
    groups("k_add_norm", nf, {B(bCur), B(bA), B(bOutNorm), B(bXh), B(bHf)}, N, 1, 32);
    if (wantLogits) {
        rot(head, B(bXh, (size_t) (N - 1) * D * 2), D, 1);
        mv(1, 0, head, B(bXh, (size_t) (N - 1) * D * 2), D, B(bLogits), hp.vocab);
    }
    prof("head");
    flush(true);

    // MTP block: its KV cache needs every position.  Row n pairs embedding(x_n) with h_{n-1}.
    if (hasMtp) {
        if (mtpEmbd != tokEmbd) embed_rows(mtpEmbd, toks, N, (float *) bEmbF.contents);
        const LayerW & M = layers[hp.nLayers];
        // previous h: last trunk output before this batch
        float * hin = (float *) bH.contents;   // reuse a large scratch as [N][D] f32
        if (pos0 > 0) memcpy(hin, hTail.data() + (size_t) curRow * D, D * 4);
        else memset(hin, 0, D * 4);
        if (N > 1) memcpy(hin + D, bHf.contents, (size_t) (N - 1) * D * 4);
        NormArgs ne{(uint32_t) N, hp.eps, 0, 0, 2 * D, 0, 0, 0};
        groups("k_add_norm", ne, {B(bEmbF), B(bDummy), B(M.small, M.oEN * 4), B(bXh), B(bDummy)}, N, 1, 32);
        groups("k_add_norm", ne, {B(bH), B(bDummy), B(M.small, M.oHN * 4), B(bXh, D * 2), B(bDummy)}, N, 1, 32);
        gemm("k_gemm_hh_f", B(bXh), B(M.ehH), B(bCur), N, D, 2 * D, 2 * D, D);
        NormArgs nn{(uint32_t) N, hp.eps, 0, 0, D, 0, 0, 0};
        groups("k_add_norm", nn, {B(bCur), B(bDummy), B(M.small, M.oN1 * 4), B(bOh), B(bDummy)}, N, 1, 32);
        // only the K and V rows of the projection; P keeps the full row layout
        gemm("k_gemm_hh_f", B(bOh), B(M.kvH), B(bP, (size_t) 2 * DQ * 4), N, 2 * DKV, D, D, AIN);
        attn_front(M, N, pos0, B(bP), AIN, B(bQG), bRope, true);
        flush(true);
        prof("mtp");
    }

    // checkpoint inside the batch (the ring still holds the convolution history of its last positions)
    if (snapN > 0 && N - snapN <= HSLOTS - hp.NCONV)
        make_checkpoint(pos0 - fakePos + snapN, (const float *) bSnap.contents, (const float *) bHf.contents + (size_t) (snapN - 1) * D, nullptr);

    // the last trunk output becomes the tail of the sequence
    memcpy(hTail.data(), (const float *) bHf.contents + (size_t) (N - 1) * D, D * 4);
    pos0 -= fakePos;
    passPos = pos0 + N - 1; passN = 1; curRow = 0;
    passTok[0] = toks[N - 1];
    gdnPos = pos0 + N;
    mtpPos = pos0 + N;
}

// ----------------------------------------------------------------------------------------------------
// generation
// ----------------------------------------------------------------------------------------------------
// y[b][r] (op)= <W_r, x_b> for rows [rFrom, rFrom + rCount) of W and Bn right-hand sides.  mode 0 stores f32,
// 1 adds, 3 stores silu(gate[b][r]) * <W_r, x_b> as halves.  y and gate point at row 0 of the outputs.
void EngineImpl::mv(int Bn, int mode, const Mat & W, B x, uint32_t ldx, B y, uint32_t ldy, id<MTLBuffer> gate, uint32_t rFrom, uint32_t rCount) {
    if (rCount == 0) rCount = W.rows - rFrom;
    MvArgs a{W.K, ldx, ldy, 0};
    for (const Seg & sg : W.segs) {
        const uint32_t lo = std::max(sg.row0, rFrom), hi = std::min(sg.row0 + sg.rows, rFrom + rCount);
        if (lo >= hi) continue;
        const B w(W.buf, sg.off + (size_t) (lo - sg.row0) * fmt_row_bytes(sg.fmt, W.K));
        fc(Bn, mode, sg.fmt);
        if (mode == 3) groups("d_mv", a, {w, x, B(gate, (size_t) lo * 4), B(y.buf, y.off + (size_t) lo * 2)}, (hi - lo) / mvr, 1, 32);
        else groups("d_mv", a, {w, x, B(y.buf, y.off + (size_t) lo * 4), B(bDummy)}, (hi - lo) / mvr, 1, 32);
    }
}

void EngineImpl::dec_attention(const LayerW & L, int Bn, int pos0, B P, uint32_t ldp, B outH, uint32_t ldo) {
    attn_front(L, Bn, pos0, P, ldp, B(bDQG), bDRope, false);
    const int nChunks = (pos0 + Bn + CHUNK_KEYS - 1) / CHUNK_KEYS;
    DAttnArgs a{(uint32_t) pos0, (uint32_t) nChunks, CHUNK_KEYS, ldp, ldo, 0, 0, 0};
    fc(Bn);
    groups("d_attn_chunk", a, {B(bDQG), B(kvK[L.ai]), B(kvV[L.ai]), B(bPart)}, nChunks, hp.NKV, 32 * ANSG);
    groups("d_attn_merge", a, {B(bPart), P, outH}, hp.NH, Bn, 32);
}

void EngineImpl::dec_ffn(const LayerW & L, int Bn, B cur) {
    DNormArgs na{D, LDX, 0, hp.eps};
    fc(Bn);
    groups("d_norm", na, {cur, B(L.small, L.oN2 * 4), B(bDXh), B(bDummy)}, 1, 1, D / 8);
    rot(L.G, B(bDXh), LDX, Bn);
    mv(Bn, 0, L.G, B(bDXh), LDX, B(bDG), FF);
    mv(Bn, 3, L.U, B(bDXh), LDX, B(bDAct), FF, bDG);
    rot(L.DN, B(bDAct), FF, Bn);
    mv(Bn, 1, L.DN, B(bDAct), FF, cur, D);
}

// Evaluate Bn tokens at positions pos..: the first nTrue are certain, the rest are drafts.
// The delta-net state first replays the accepted tokens of the previous pass (gdnPos..pos-1).
void EngineImpl::run_pass(const int32_t * toks, int Bn, int pos, int nTrue) {
    ensure_kv(pos + Bn);
    profT = now_s();
    embed_rows(tokEmbd, toks, Bn, (float *) bDCur.contents);
    fill_rope(bDRope, pos, Bn, toks);
    const int R = pos - gdnPos;
    if (R < 0 || R + Bn > HSLOTS) throw std::runtime_error("engine: internal error (replay window)");

    for (int il = 0; il < hp.nLayers; ++il) {
        const LayerW & L = layers[il];
        DNormArgs na{D, LDX, 0, hp.eps};
        fc(Bn);
        groups("d_norm", na, {B(bDCur), B(L.small, L.oN1 * 4), B(bDXh), B(bDummy)}, 1, 1, D / 8);
        rot(L.IN, B(bDXh), LDX, Bn);
        if (!L.attn) {
            mv(Bn, 0, L.IN, B(bDXh), LDX, B(bDP), GIN);
            const size_t ro = (size_t) L.gi * HSLOTS * GC * 4, go = (size_t) L.gi * HSLOTS * 2 * hp.GVH * 4;
            gdn_front(L, Bn, pos, B(bDP), GIN, B(bCQr, ro), B(bGBr, go), (uint32_t) pos, HSLOTS - 1);
            GdnArgs ga{(uint32_t) (R + Bn), (uint32_t) gdnPos, HSLOTS - 1, (uint32_t) (R + nTrue), (uint32_t) R, GV,
                       1.0f / sqrtf((float) hp.DS), 0};
            groups("k_gdn", ga, {B(bCQr, ro), B(bGBr, go), B(bS, (size_t) L.gi * GV * hp.DS * 4), B(bDO), B(bSnap, (size_t) L.gi * GV * hp.DS * 4)}, hp.DS / gcol, hp.GVH, 32);
            GPostArgs pa{(uint32_t) Bn, GIN, GC, LDX, hp.eps, L.OUT.rot && gdnGrouped ? 1u : 0u, 0, 0};
            groups("k_gdn_post", pa, {B(bDO), B(bDP), B(L.small, L.oSN * 4), B(bDXh)}, hp.GVH, Bn, 32);
            rot(L.OUT, B(bDXh), LDX, Bn);
            mv(Bn, 1, L.OUT, B(bDXh), LDX, B(bDCur), D);
        } else {
            mv(Bn, 0, L.IN, B(bDXh), LDX, B(bDP), AIN);
            dec_attention(L, Bn, pos, B(bDP), AIN, B(bDXh), LDX);
            rot(L.OUT, B(bDXh), LDX, Bn);
            mv(Bn, 1, L.OUT, B(bDXh), LDX, B(bDCur), D);
        }
        dec_ffn(L, Bn, B(bDCur));
        if (profOn) prof(L.attn ? "attn layer" : "gdn layer");
    }
    DNormArgs nf{D, LDX, 1, hp.eps};
    fc(Bn);
    groups("d_norm", nf, {B(bDCur), B(bOutNorm), B(bDXh), B(bDH)}, 1, 1, D / 8);
    rot(head, B(bDXh), LDX, Bn);
    mv(Bn, 0, head, B(bDXh), LDX, B(bLogits), hp.vocab);
    flush(true);
    prof("head");

    gdnPos = pos + nTrue;
    memcpy(hTail.data(), bDH.contents, (size_t) Bn * D * 4);
    passPos = pos; passN = Bn; curRow = nTrue - 1;
    for (int i = 0; i < Bn; ++i) passTok[i] = toks[i];
}

// MTP block on n rows at positions pos0..: row i pairs embedding(toks[i]) with h[i] (the trunk output of
// the previous position).  Every row refreshes the block's KV cache; with `full` the last row runs the
// whole block and the draft head, and its argmax is returned (its output h is left in bMH).
int32_t EngineImpl::mtp_run(const float * h, const int32_t * toks, int n, int pos0, bool full) {
    const LayerW & M = layers[hp.nLayers];
    ensure_kv(pos0 + n);
    embed_rows(mtpEmbd, toks, n, (float *) bMEmb.contents);
    memcpy(bMHin.contents, h, (size_t) n * D * 4);
    fill_rope(bDRope, pos0, n, toks);
    DNormArgs ne{D, LDX, 0, hp.eps};
    fc(n);
    groups("d_norm", ne, {B(bMEmb), B(M.small, M.oEN * 4), B(bDXh), B(bDummy)}, 1, 1, D / 8);
    fc(n);
    groups("d_norm", ne, {B(bMHin), B(M.small, M.oHN * 4), B(bDXh, D * 2), B(bDummy)}, 1, 1, D / 8);
    mv(n, 0, M.EH, B(bDXh), LDX, B(bMCur), D);
    fc(n);
    groups("d_norm", ne, {B(bMCur), B(M.small, M.oN1 * 4), B(bDXh), B(bDummy)}, 1, 1, D / 8);
    if (n > 1 || !full) {
        // K / V rows only, for every row
        mv(n, 0, M.IN, B(bDXh), LDX, B(bDP), AIN, nil, 2 * DQ, 2 * DKV);
        attn_front(M, n, pos0, B(bDP), AIN, B(bDQG), bDRope, true);
    }
    if (!full) { flush(true); return -1; }
    // the whole block for the last row
    const int r = n - 1;
    const B cur(bMCur, (size_t) r * D * 4), xh(bDXh, (size_t) r * LDX * 2), P(bDP, (size_t) r * AIN * 4);
    mv(1, 0, M.IN, xh, LDX, P, AIN);
    {
        // dec_attention on one row (buffers offset to row r)
        APrepArgs a{1, (uint32_t) (pos0 + r), AIN, 0, 1.0f / sqrtf((float) hp.DH), hp.eps, 0, 0};
        groups("k_attn_prep", a, {P, B(M.small, M.oQN * 4), B(M.small, M.oKN * 4), B(bDRope, (size_t) r * 64 * 4), B(bDQG),
                                  B(kvK[M.ai]), B(kvV[M.ai])}, hp.NH + 2 * hp.NKV, 1, 32);
        const int nChunks = (pos0 + r + 1 + CHUNK_KEYS - 1) / CHUNK_KEYS;
        DAttnArgs da{(uint32_t) (pos0 + r), (uint32_t) nChunks, CHUNK_KEYS, AIN, LDX, 0, 0, 0};
        fc(1);
        groups("d_attn_chunk", da, {B(bDQG), B(kvK[M.ai]), B(kvV[M.ai]), B(bPart)}, nChunks, hp.NKV, 32 * ANSG);
        groups("d_attn_merge", da, {B(bPart), P, xh}, hp.NH, 1, 32);
    }
    mv(1, 1, M.OUT, xh, LDX, cur, D);
    dec_ffn(M, 1, cur);
    DNormArgs nf{D, LDX, 1, hp.eps};
    fc(1);
    groups("d_norm", nf, {cur, B(M.small, M.oHeadN * 4), B(bDXh), B(bMH)}, 1, 1, D / 8);
    rot(headDraft, B(bDXh), LDX, 1);
    mv(1, 0, headDraft, B(bDXh), LDX, B(bDraft), hp.vocab);
    flush(true);
    // argmax and its probability under the draft head
    const float * l = (const float *) bDraft.contents;
    float mx = 0;
    vDSP_Length at = 0;
    vDSP_maxvi(l, 1, &mx, &at, hp.vocab);
    const float neg = -mx;
    draftTmp.resize(hp.vocab);
    vDSP_vsadd(l, 1, &neg, draftTmp.data(), 1, hp.vocab);
    const int nn = hp.vocab;
    vvexpf(draftTmp.data(), draftTmp.data(), &nn);
    float z = 0;
    vDSP_sve(draftTmp.data(), 1, &z, hp.vocab);
    draftProb = 1.0f / z;
    return (int32_t) at;
}

// Bring the recurrent state up to the end of the sequence: replay accepted drafts into the delta-net
// state and give the MTP block's KV cache the true inputs of those positions.
void EngineImpl::settle() {
    const int pos = (int) seq.size();
    const int R = pos - gdnPos;
    for (int il = 0; il < hp.nLayers && R > 0; ++il) {
        const LayerW & L = layers[il];
        if (L.attn) continue;
        const size_t ro = (size_t) L.gi * HSLOTS * GC * 4, go = (size_t) L.gi * HSLOTS * 2 * hp.GVH * 4;
        GdnArgs ga{(uint32_t) R, (uint32_t) gdnPos, HSLOTS - 1, (uint32_t) R, (uint32_t) R, GV, 1.0f, 0};
        groups("k_gdn", ga, {B(bCQr, ro), B(bGBr, go), B(bS, (size_t) L.gi * GV * hp.DS * 4), B(bDO), B(bSnap, (size_t) L.gi * GV * hp.DS * 4)}, hp.DS / gcol, hp.GVH, 32);
    }
    flush(true);
    mtp_catch_up(nullptr, false);
    gdnPos = pos;
}

// Give the MTP block the true inputs of the positions it has not seen yet (accepted drafts of the last
// pass): row p pairs token p with the trunk output of p - 1.  With `next` the token about to be appended
// is added as the last row, and with `full` its draft successor is returned.
int32_t EngineImpl::mtp_catch_up(const int32_t * next, bool full) {
    const int pos = (int) seq.size();
    if (!hasMtp) return -1;
    std::vector<float> hin((size_t) (BMAX + 1) * D);
    int32_t mt[BMAX + 1];
    int nr = 0;
    const int p0 = mtpPos;
    if (pos + (next ? 1 : 0) - p0 > BMAX) throw std::runtime_error("engine: internal error (MTP backlog)");
    for (int p = p0; p < pos + (next ? 1 : 0); ++p) {
        const int row = p - 1 - passPos;
        if (p > 0) {
            if (row < 0 || row >= passN) throw std::runtime_error("engine: internal error (MTP catch-up)");
            memcpy(hin.data() + (size_t) nr * D, hTail.data() + (size_t) row * D, D * 4);
        }
        mt[nr++] = p < pos ? seq[p] : *next;
    }
    if (nr == 0) return -1;
    const int32_t d = mtp_run(hin.data(), mt, nr, p0, full);
    mtpPos = p0 + nr;
    return d;
}

void EngineImpl::prof_report(const char * what, int n) {
    if (!profOn) return;
    double tot = 0;
    for (auto & kv : profAcc) tot += kv.second;
    fprintf(stderr, "[prof] %s: %d tokens, %.1f ms\n", what, n, tot * 1e3);
    std::vector<std::pair<double, std::string>> v;
    for (auto & kv : profAcc) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (auto & e : v) fprintf(stderr, "[prof]   %-14s %8.2f ms  %5.1f%%\n", e.second.c_str(), e.first * 1e3, 100 * e.first / tot);
    profAcc.clear();
}

// ----------------------------------------------------------------------------------------------------
bool EngineImpl::set_prompt(const std::vector<int32_t> & tokens, const std::function<bool(int, int)> & progress) {
    if (tokens.empty()) throw std::runtime_error("engine: empty prompt");
    if ((int) tokens.size() > opt.max_ctx) throw std::runtime_error("engine: prompt exceeds the context limit");
    @autoreleasepool {
    touch_use();
    const double t0 = now_s();
    size_t common = 0;
    while (common < seq.size() && common < tokens.size() && seq[common] == tokens[common]) ++common;
    flush(true);
    tm = EngineTimings{};
    // the same prompt again (regenerate): the prompt-end checkpoint carries its logits
    if (common == tokens.size() && restore_checkpoint((int) common, true)) {
        tm.prompt_cached = (int) common;
        tm.prompt_ms = (now_s() - t0) * 1e3;
        return true;
    }
    // otherwise at least the last prompt token must be evaluated to produce logits
    const size_t keep = std::min(common, tokens.size() - 1);
    if (keep < seq.size()) {
        const double tr = now_s();
        const size_t had = seq.size();
        if (keep == 0 || !restore_checkpoint((int) keep)) reset();
        if (opt.verbose) fprintf(stderr, "engine: rollback %zu -> %zu tokens (common prefix %zu) in %.1f ms\n",
                                 had, seq.size(), common, (now_s() - tr) * 1e3);
    } else {
        settle();
    }
    const size_t start = seq.size();
    const int total = (int) (tokens.size() - start);
    tm.prompt_cached = (int) start;
    int done = 0;
    while (done < total) {
        const int left = total - done;
        const bool viaDecode = left <= 3 * BMAX;
        const int n = viaDecode ? std::min(BMAX, left) : std::min(NB_, left);
        const bool last = done + n == total;
        const double tb = now_s();
        const int pos = (int) seq.size();
        if (viaDecode) {
            // a short tail: remember the state before it (see TAIL below)
            if (done == 0 && pos > 0 && (ckpts.empty() || ckpts.back().pos != pos)) save_checkpoint(false);
            // the MTP cache is kept in step by the catch-up after the tokens are in the sequence
            mtp_catch_up(tokens.data() + start + done, false);
            run_pass(tokens.data() + start + done, n, pos, n);
        } else {
            // TAIL: chat templates rewrite the last few tokens of a prompt on the next turn (the generation
            // prompt), and the delta-net state cannot be rewound, so the batch that ends the prompt also
            // snapshots the state TAIL tokens before its end
            const int TAIL = 8;
            forward_batch(tokens.data() + start + done, n, pos, last, last && n > TAIL ? n - TAIL : 0);
        }
        seq_push(tokens.data() + start + done, n);
        if (viaDecode) mtp_catch_up(nullptr, false);
        done += n;
        prof_report(viaDecode ? "decode (prompt tail)" : "prefill batch", n);
        const double tc = now_s();
        if (last) save_checkpoint(true);
        else if (!viaDecode && (ckpts.empty() || (int) seq.size() - ckpts.back().pos >= 8192)) save_checkpoint(false);
        if (opt.verbose) fprintf(stderr, "engine: %s %d tokens in %.1f ms, checkpoint %.1f ms\n", viaDecode ? "decoded" : "batch of", n,
                                 (tc - tb) * 1e3, (now_s() - tc) * 1e3);
        tm.prompt_tokens = done;
        tm.prompt_ms = (now_s() - t0) * 1e3;
        if (!last && progress && !progress(done, total)) return false;
    }
    tm.prompt_ms = (now_s() - t0) * 1e3;
    return true;
    }
}

void EngineImpl::append(int32_t token) {
    if ((int) seq.size() >= opt.max_ctx) throw std::runtime_error("engine: context is full");
    if (token < 0 || token >= hp.vocab) throw std::runtime_error("engine: append() takes vocabulary tokens only");
    touch_use();
    const int pos = (int) seq.size();
    // a verified draft: its logits are already there
    if (statOn && pos == passPos + curRow + 1 && curRow + 1 < passN && passTok[curRow + 1] != token)
        fprintf(stderr, "[draft] row %d p=%.3f rejected\n", curRow + 1, passProb[curRow + 1]);
    if (pos == passPos + curRow + 1 && curRow + 1 < passN && passTok[curRow + 1] == token) {
        ++curRow;
        ++statAccepted;
        ++statAc[curRow];
        if (statOn) fprintf(stderr, "[draft] row %d p=%.3f accepted\n", curRow, passProb[curRow]);
        seq_push(&token, 1);
        return;
    }
    @autoreleasepool {
        int32_t toks[BMAX];
        toks[0] = token;
        int n = 1;
        const int room = std::min(opt.max_ctx - pos, BMAX);
        const int nDraft = hasMtp ? std::max(0, std::min(opt.draft, room - 1)) : 0;
        // the MTP block first sees the true inputs up to this token, then drafts its successors
        // (the first draft is always worth its cost; later ones only while the chain is likely to hold)
        int32_t d = mtp_catch_up(&token, nDraft > 0);
        float joint = 1.0f;
        while (nDraft > 0 && d >= 0) {
            passProb[n] = draftProb;
            ++statDr[n];
            toks[n++] = d;
            joint *= draftProb;
            if (n > nDraft || joint < draftMin) break;
            d = mtp_run((const float *) bMH.contents, &toks[n - 1], 1, pos + n - 1, true);
        }
        prof("draft");
        run_pass(toks, n, pos, 1);
        ++statPasses;
        statDrafted += n - 1;
        prof_report("pass", n);
    }
    seq_push(&token, 1);
}

EngineImpl::EngineImpl(const GGUF & gguf, const EngineOptions & o) : opt(o) {
    profOn = getenv("QW_PROF") != nullptr;
    statOn = getenv("QW_STATS") != nullptr;
    if (getenv("QW_AQ")) AQ = atoi(getenv("QW_AQ"));
    if (getenv("QW_AC")) AC = atoi(getenv("QW_AC"));
    if (getenv("QW_ASG")) ANSG = atoi(getenv("QW_ASG"));
    if (getenv("QW_DRAFT_MIN")) draftMin = (float) atof(getenv("QW_DRAFT_MIN"));
    if (getenv("QW_GCOL")) gcol = atoi(getenv("QW_GCOL"));
    if (getenv("QW_MVR")) mvr = atoi(getenv("QW_MVR"));
    if (getenv("QW_FAKEPOS")) fakePos = atoi(getenv("QW_FAKEPOS"));
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("engine: no Metal device");
    queue = [dev newCommandQueue];
    {
        MTLResidencySetDescriptor * d = [MTLResidencySetDescriptor new];
        d.label = @"qwen";
        d.initialCapacity = 512;
        NSError * err = nil;
        rset = [dev newResidencySetWithDescriptor:d error:&err];
        if (rset) [queue addResidencySet:rset];
        else if (opt.verbose) fprintf(stderr, "engine: no residency set (%s)\n", err.localizedDescription.UTF8String);
    }
    force8 = getenv("QW_FORCE_Q8") != nullptr;
    if (!opt.mtp_model.empty()) mtpFile = std::make_unique<GGUF>(opt.mtp_model);
    load_hparams(gguf);
    build_library();
    load_weights(gguf);
    alloc_state();
    // warm up: build every pipeline and fault in the scratch buffers so the first request is not slow
    {
        const double t0 = now_s();
        std::vector<int32_t> warm(96);
        for (size_t i = 0; i < warm.size(); ++i) warm[i] = (int32_t) (1000 + 37 * i);
        const bool p = profOn;
        profOn = false;
        set_prompt(warm, nullptr);
        for (int i = 0; i < 6; ++i) append(warm[i]);
        for (int n : {5, 3, 2}) {
            std::vector<int32_t> w2(warm.begin(), warm.begin() + n);
            set_prompt(w2, nullptr);
            for (int i = 0; i < 3; ++i) append(warm[i]);
            reset();
        }
        // Drafting pays while the chance that a draft is accepted exceeds what it costs relative to a pass:
        // an extra token in a pass costs GPU arithmetic that does not shrink with the weight format, so
        // low-bit files (cheap passes) should draft less eagerly.  Measure both on this machine.
        if (hasMtp && opt.draft > 0 && !getenv("QW_DRAFT_MIN")) {
            set_prompt(warm, nullptr);
            const int userDraft = opt.draft;
            int k = 0;
            auto time_append = [&](int nd) {
                opt.draft = nd;
                draftMin = 0.0f;
                double best = 1e9;
                for (int rep = 0; rep < 4; ++rep) {
                    const long before = statPasses;
                    const double t = now_s();
                    append(warm[40 + k++]);
                    if (statPasses > before) best = std::min(best, now_s() - t);
                }
                return best;
            };
            const double t1 = time_append(0), t4 = time_append(BMAX - 1);
            opt.draft = userDraft;
            const double extra = (t4 - t1) / (BMAX - 1);
            draftMin = (float) std::max(0.1, std::min(0.9, extra / t1));
            if (opt.verbose) fprintf(stderr, "engine: pass %.1f ms, +%.1f ms per drafted token -> draft threshold %.2f\n", t1 * 1e3, extra * 1e3, draftMin);
            reset();
        }
        statPasses = statDrafted = statAccepted = 0;
        for (int i = 0; i < BMAX; ++i) statDr[i] = statAc[i] = 0;
        profOn = p;
        if (opt.verbose) fprintf(stderr, "engine: warm-up %.2fs\n", now_s() - t0);
    }
    touch_use();
    if (rset) {
        // warm-keeping workload: a small GEMM on its own queue and buffers
        id<MTLCommandQueue> hbQueue = [dev newCommandQueue];
        id<MTLComputePipelineState> hbPipe = pipe("k_gemm_hh_f");
        static const uint32_t hn = 256, hm = 512, hk = 2304;
        id<MTLBuffer> hbB = [dev newBufferWithLength:hn * hk * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbA = [dev newBufferWithLength:hm * hk * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbC = [dev newBufferWithLength:hn * hm * 4 options:MTLResourceStorageModeShared];
        heartbeat = std::thread([this, hbQueue, hbPipe, hbB, hbA, hbC] {
            int tick = 0;
            while (!hbStop.load()) {
                const double idle = now_s() - lastUse.load();
                const bool active = opt.keep_wired_s <= 0 || idle < (double) opt.keep_wired_s;
                if (active && tick % 5 == 0) {
                    std::lock_guard<std::mutex> lk(rsetMu);
                    [rset requestResidency];
                }
                // after idling the GPU drops to a low power state and the next batch runs ~2x slower for a
                // few hundred milliseconds; a tiny periodic workload prevents that
                if (idle > 0.05 && idle < (double) opt.keep_warm_s) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> c = [hbQueue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        [e setComputePipelineState:hbPipe];
                        GemmArgs a{hn, hm, hk, hk, hm, 0, 0, 0};
                        [e setBytes:&a length:sizeof(a) atIndex:0];
                        [e setBuffer:hbB offset:0 atIndex:1];
                        [e setBuffer:hbA offset:0 atIndex:2];
                        [e setBuffer:hbC offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(hm / 64, hn / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                        [c commit];
                    }
                }
                ++tick;
                usleep(100 * 1000);
            }
            if (opt.verbose && statPasses)
                fprintf(stderr, "engine: %ld passes, %ld drafted, %ld accepted (by draft position: %ld/%ld %ld/%ld %ld/%ld)\n", statPasses,
                        statDrafted, statAccepted, statAc[1], statDr[1], statAc[2], statDr[2], statAc[3], statDr[3]);
        });
    }
}

std::unique_ptr<Engine> Engine::create(const GGUF & gguf, const EngineOptions & opt) {
    @autoreleasepool {
        return std::make_unique<EngineImpl>(gguf, opt);
    }
}

}  // namespace qw
