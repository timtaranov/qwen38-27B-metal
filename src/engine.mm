// Qwen3.8-27B inference engine for Apple M5 Max (Metal 4.1).
//
// Two execution paths share one recurrent state and attention cache:
//   * prefill - Metal 4.1 INT8 GEMMs over 2-pass Hadamard-rotated weights (kept resident on >= 80 GB Macs
//               unless --low-mem is set, which falls back to FP16).  Lossy: see docs/design.md.
//   * decode  - Tiled hardware matmul2d kernels (F_Q8T, F_N4L, F_N4TL, F_N5L, F_Q8ST, F_H) with 3-way Split-K
//               on ffn_down, fused residual/norm/unit-sums, 4-bit MTP drafter + GPU argmax, and context 4-gram
//               chain extension up to BMAX = 16 tokens per pass.  All drafts are verified by the target model.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>

#include "engine.h"
#include "gguf.h"
#include "weights.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "kernels_metal.h"   // generated: kernels_metal_src[] / kernels_metal_src_len

namespace qw {

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- argument structs (must match kernels.metal) -------------------------------------------------
struct XArgs { uint32_t rows, K, dstRow0, dstStep; };
struct XHadArgs { uint32_t rows, K, KS, nb, dstRow0, pad0, pad1, pad2; };
struct HadArgs { uint32_t N, lds, pad0, pad1; };
struct GemmArgs { uint32_t N, M, K, ldb, ldc, pad0, pad1, pad2; };
struct GemmSArgs { uint32_t N, M, K, ldb, ldc, k0, ks, acc; };
struct GemmI8Args { uint32_t N, M, K, ldc, k0, ks, nb, acc, n0, pad0, pad1, pad2; };
struct QuantHQ8Args { uint32_t N, K, KS, pad; };
struct NormArgs { uint32_t N; float eps; uint32_t hasAdd, wantF, ldo, emitXS, pad1, pad2; };
struct GatesArgs { uint32_t N, ldp, col, slot0, mask, pad0, pad1, pad2; };
struct GPrepArgs { uint32_t N; int32_t pos0; uint32_t ldp, slot0, mask; float eps; uint32_t pad0, pad1; };
struct HistArgs { uint32_t N, pos0, ldp, n0; };
struct GdnArgs { uint32_t nSteps, slot0, mask, storeAfter, outFrom, ldo; float scale; uint32_t snapAfter; };
struct GdnChunkArgs { uint32_t nChunks, ldo; float scale; uint32_t pad0; };
struct GPostArgs { uint32_t N, ldp, zcol, ldo; float eps; uint32_t grouped, pad1, pad2; };
struct ActArgs { uint32_t N, pad0, pad1, pad2; };
struct APrepArgs { uint32_t N, pos0, ldp, u0; float qscale, eps; uint32_t pad0, pad1; };
struct AttnArgs { uint32_t N, pos0, ldp, pad; };
struct DAttnArgs { uint32_t pos0, nChunks, chunkKeys, ldp, ldo, pad0, pad1, pad2; };
struct MvArgs { uint32_t K, ldx, ldy, Bn; };
struct ArgmaxArgs { uint32_t V, nGroups, pad0, pad1; };

struct B {
    id<MTLBuffer> buf;
    size_t off = 0;
    B(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
};

const int HSLOTS = 64;     // position ring slots (power of two; >= 2 * BMAX)
const int BMAX = 32;       // max tokens per generation pass (kernels.metal)
const int CHUNK_KEYS = 1024;
const int DN_SLICE = 4352; // FF / 4 (34 * 128)

// ---- 2-pass orthogonal Butterfly-Hadamard + INT8 quantizer (CPU, load time; matches kernels.metal) ----
static inline float rad_sign_cpu(uint32_t idx, uint32_t salt) {
    uint32_t h = (idx ^ salt) * 2654435761u;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

static inline void fwht128_cpu(float * v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float sc = 0.08838834764831845f; // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) v[i] *= sc;
}

static void had2_quant_slice_cpu(const float * src, uint32_t ks, int8_t * dstQ, float * dstS, float * t1, float * t2) {
    const uint32_t Bn = ks / 128;
    for (uint32_t b = 0; b < Bn; ++b) {
        float * p = t1 + b * 128;
        for (uint32_t i = 0; i < 128; ++i) p[i] = src[b * 128 + i] * rad_sign_cpu(b * 128 + i, 0u);
        fwht128_cpu(p);
    }
    for (uint32_t b = 0; b < Bn; ++b) {
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t bp = (b + 17u * lane) % Bn;
            memcpy(t2 + bp * 128 + lane * 4, t1 + b * 128 + lane * 4, 16);
        }
    }
    float mx = 0.0f;
    for (uint32_t b = 0; b < Bn; ++b) {
        float * p = t2 + b * 128;
        for (uint32_t i = 0; i < 128; ++i) p[i] *= rad_sign_cpu(b * 128 + i, 0x9E3779B9u);
        fwht128_cpu(p);
        for (uint32_t i = 0; i < 128; ++i) mx = std::max(mx, fabsf(p[i]));
    }
    *dstS = mx * (1.0f / 127.0f);
    const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    for (uint32_t i = 0; i < ks; ++i)
        dstQ[i] = (int8_t) std::max(-127, std::min(127, (int) lrintf(t2[i] * inv)));
}

static uint32_t ng_hash(int32_t a, int32_t b, int32_t c, int32_t d) {
    uint64_t h = (uint64_t)(uint32_t) a * 0x9E3779B185EBCA87ull;
    h = (h ^ (uint64_t)(uint32_t) b) * 0xC2B2AE3D27D4EB4Full;
    h = (h ^ (uint64_t)(uint32_t) c) * 0x165667B19E3779F9ull;
    h ^= (uint64_t)(uint32_t) d;
    h ^= h >> 33;
    return (uint32_t) h & 0xFFFFu;
}

static const char * mm_kname(int fmt, int Bn) {
    const int b = Bn <= 8 ? 0 : Bn <= 16 ? 1 : Bn <= 24 ? 2 : 3;
    static const char * k8[4]   = {"d_mm8_8",    "d_mm8_16",    "d_mm8_24",    "d_mm8_32"};
    static const char * k4[4]   = {"d_mm4_8",    "d_mm4_16",    "d_mm4_24",    "d_mm4_32"};
    static const char * k4k[4]  = {"d_mm4k_8",   "d_mm4k_16",   "d_mm4k_24",   "d_mm4k_32"};
    static const char * kn4t[4] = {"d_mm_n4t_8", "d_mm_n4t_16", "d_mm_n4t_24", "d_mm_n4t_32"};
    static const char * k5k[4]  = {"d_mm_q5k_8", "d_mm_q5k_16", "d_mm_q5k_24", "d_mm_q5k_32"};
    static const char * k6k[4]  = {"d_mm_q6k_8", "d_mm_q6k_16", "d_mm_q6k_24", "d_mm_q6k_32"};
    static const char * kn5[4]  = {"d_mm_n5_8",  "d_mm_n5_16",  "d_mm_n5_24",  "d_mm_n5_32"};
    static const char * k8s[4]  = {"d_mm8s_8",   "d_mm8s_16",   "d_mm8s_24",   "d_mm8s_32"};
    static const char * kh[4]   = {"d_mmh_8",    "d_mmh_16",    "d_mmh_24",    "d_mmh_32"};
    switch (fmt) {
        case F_Q8T:  return k8[b];
        case F_N4L:  return k4[b];
        case F_Q4KT: return k4k[b];
        case F_N4TL: return kn4t[b];
        case F_Q5KT: return k5k[b];
        case F_Q6KT: return k6k[b];
        case F_N5L:  return kn5[b];
        case F_Q8ST: return k8s[b];
        case F_H:    return kh[b];
        default:     return nullptr;
    }
}

static inline size_t mm_nthreads(int fmt, int Bn) {
    if (fmt == F_N4TL || fmt == F_Q5KT || fmt == F_Q6KT) return 128;
    return Bn <= 16 ? 64 : 128;
}

static const char * mv1_kname(int fmt) {
    switch (fmt) {
        case F_Q8T:  return "d_mv1_q8t";
        case F_N4L:  return "d_mv1_n4l";
        case F_Q4KT: return "d_mv1_q4kt";
        case F_N4TL: return "d_mv1_n4tl";
        case F_Q5KT: return "d_mv1_q5kt";
        case F_Q6KT: return "d_mv1_q6kt";
        default:     return nullptr;
    }
}

// ---- model description -----------------------------------------------------------------------------
struct HParams {
    int D = 0, FF = 0, NH = 0, NKV = 0, DH = 0, GKH = 0, GVH = 0, DS = 0, NCONV = 0;
    int nLayers = 0, interval = 4, vocab = 0, ropeDims = 0;
    float eps = 1e-6f, ropeBase = 10000.0f;
    int ropeSec[3] = {11, 11, 10};
};

struct Seg {
    int fmt = F_H;
    uint32_t rows = 0, row0 = 0;
    size_t off = 0;
};
struct Mat {
    id<MTLBuffer> buf;
    std::vector<Seg> segs;
    uint32_t rows = 0, K = 0;
    bool rot = false;
    bool direct() const { return segs.size() == 1 && segs[0].fmt == F_H; }
};
struct PMat {
    id<MTLBuffer> q, sc;
    uint32_t rows = 0, rowsPad = 0, K = 0, ks = 0, nb = 0;
};

struct LayerW {
    bool attn = false;
    int gi = -1;
    int ai = -1;
    Mat IN, OUT, GU, DN;
    PMat pIN, pOUT, pGU, pDN;
    Mat EH;                          // MTP block: eh_proj [D x 2D]
    id<MTLBuffer> kvH, ehH;          // MTP block: FP16 copies for prompt processing
    id<MTLBuffer> small;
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
    void load_hparams(const GGUF & g);
    void build_library();
    void load_weights(const GGUF & g);
    void alloc_state();
    id<MTLBuffer> new_buf(size_t bytes, bool touch = false);
    id<MTLComputePipelineState> pipe(const char * name, int fcB = -1, int fcMode = 0, int fcFmt = 0);
    Mat load_mat(const std::vector<const GGTensor *> & ts, uint32_t K, bool mainFile = true, PMat * outP = nullptr, uint32_t pKs = 0, bool force4 = false, bool forceGen8 = false);
    void xhad_mat(const Mat & M, id<MTLBuffer> dstQ, id<MTLBuffer> dstS, uint32_t pKs, uint32_t rowsPad);
    // Hadamard-folded weights (GGUF "prism.hadamard")
    std::set<std::string> rotNames;
    std::map<uint32_t, std::vector<float>> signVals;
    std::map<uint32_t, id<MTLBuffer>> signBufs;
    bool embInv = false;
    bool gdnGrouped = false;
    const std::vector<float> & signs(uint32_t K);
    void rot(const Mat & M, B x, uint32_t ldx, int n);

    void begin();
    void flush(bool wait);
    void par() { nextPar = true; }
    template <typename T>
    void enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out);
    template <typename T>
    void groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t threads);
    template <typename T>
    void threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty);
    void gemm(const char * name, B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc);
    void gemm_i8(const PMat & W, B xQ, B xS, B bC, uint32_t N, uint32_t ldc, bool halfOut = false);
    int AQ = 32, AC = 128, ANSG = 4;
    int gcol = 8;
    int mvr = 2;
    int m8t = 64;
    int fakePos = 0;
    int commitEvery = 4;
    bool tiled = true;
    bool fastPrefill = false;
    bool ontheflyPrefill = false;
    bool kv8 = false;
    bool gen8 = false;
    bool skAttn = true;
    bool gdnChunk = true;
    bool useSerial = false;
    bool noBarrier = true;
    bool nextPar = false;
    bool draft4 = true;
    bool lookupOn = true;
    int mm8Force = -1;
    bool useMm8 = false;
    int fcB = -1, fcMode = 0, fcFmt = 0;
    void fc(int b, int mode = 0, int fmt = 0) { fcB = b; fcMode = mode; fcFmt = fmt; }

    void ensure_kv(int upto);
    void embed_rows(const GGTensor * emb, const int32_t * toks, int n, float * dst);
    void fill_rope(id<MTLBuffer> buf, int idx0, int n, const int32_t * toks);
    struct Image { int nx = 0, ny = 0; std::shared_ptr<const std::vector<float>> rows; };
    std::mutex imgMu;
    std::map<int, Image> images;
    struct RPos { int32_t t, h, w, after; };
    std::vector<RPos> spos;
    void positions(const int32_t * toks, int n, int idx0, RPos * out);
    void seq_push(const int32_t * toks, int n);
    void expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t row0 = 0, uint32_t step = 1, uint32_t rFrom = 0, uint32_t rCount = 0);
    void dequant(const LayerW & L, id<MTLBuffer> dst);
    void forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits, int snapN);
    void gdn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B CQ, B GB, uint32_t slot0, uint32_t mask);
    void attn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B QG, id<MTLBuffer> rope, bool kvOnly, bool prefillQ8 = false);
    void resnorm_dec(int Bn, B cur, bool hasAdd, B add, B w, B outH, uint32_t ldo, B outF, bool emitXS);
    void mv(int Bn, int mode, const Mat & W, B x, uint32_t ldx, B y, uint32_t ldy, uint32_t rFrom = 0, uint32_t rCount = 0, bool xsReady = false);
    void dec_attention(const LayerW & L, int Bn, int pos0, B P, uint32_t ldp, B outH, uint32_t ldo);
    void dec_ffn(const LayerW & L, int Bn, B cur, bool hasAdd, B add);
    void run_pass(const int32_t * toks, int Bn, int pos, int nTrue);
    int32_t mtp_run(const float * h, const int32_t * toks, int n, int pos0, bool full);
    void settle();
    int32_t mtp_catch_up(const int32_t * next, bool full);

    // Context 4-gram index for coding chain extension (4-slot hash table)
    int32_t ngTab[65536][4];
    int ngIndexed = 0;
    int lastPassAcc = 0, curPassAcc = 0;
    void ng_advance();
    int ng_lookup(const int32_t * tail, int tailLen, int maxPos, int * outLen) const;

    bool profOn = false, statOn = false;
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
    const GGTensor * mtpEmbd = nullptr;
    std::unique_ptr<GGUF> mtpFile;
    bool hasMtp = false;
    bool force8 = false;
    size_t fmtBytes[F_COUNT] = {};

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;
    std::vector<id<MTLCommandBuffer>> inflight;

    uint32_t D = 0, FF = 0, DQ = 0, DKV = 0, GQK = 0, GV = 0, GC = 0, GIN = 0, GIN_PAD = 0, AIN = 0, LDX = 0;
    int nGdn = 0, nAttn = 0;

    std::vector<LayerW> layers;
    Mat head, headDraft;
    id<MTLBuffer> bOutNorm;
    id<MTLBuffer> bWf;
    size_t wfIN = 0, wfOUT = 0, wfGU = 0, wfDN = 0;

    id<MTLBuffer> bS, bSnap, bHist, bCQr, bGBr;
    int gdnPos = 0, mtpPos = 0, kvCap = 0;
    std::vector<id<MTLBuffer>> kvK, kvV, kvKs, kvVs;
    std::vector<int32_t> seq;

    int passPos = 0, passN = 0, curRow = 0;
    int32_t passTok[BMAX] = {};
    std::vector<float> hTail;
    long statPasses = 0, statDrafted = 0, statAccepted = 0;
    long statDr[BMAX] = {}, statAc[BMAX] = {};
    float passProb[BMAX] = {};
    bool passMm8[BMAX + 1] = {};
    float passCost[BMAX + 1] = {};
    float mtpCost = 2.0f;
    float draftProb = 0;
    float draftMin = 0.2f;

    struct Checkpoint {
        int pos = 0;
        bool promptEnd = false;
        std::vector<float> S, hist, h, logits;
    };
    std::vector<Checkpoint> ckpts;
    void save_checkpoint(bool promptEnd);
    void make_checkpoint(int pos, const float * S, const float * h, const float * lg);
    bool restore_checkpoint(int maxPos, bool needLogits = false);

    struct StashedSession {
        std::vector<int32_t> seq;
        std::vector<RPos> spos;
        std::vector<Checkpoint> ckpts;
        int gdnPos = 0, mtpPos = 0, passPos = 0, passN = 0, curRow = 0;
        int32_t passTok[BMAX] = {};
        std::vector<float> hTail, S, hist, logits;
        int kvLen = 0;
        std::vector<std::vector<uint8_t>> kvK, kvV, kvKs, kvVs;
        size_t bytes = 0;
    };
    std::vector<StashedSession> stash;     // least recently used first
    size_t stash_budget() const;
    void stash_current(bool keepActive);
    void restore_stashed(size_t idx);
    void reset_active();

    int NB_ = 0;
    id<MTLBuffer> bEmbF, bCur, bXh, bP, bCQ, bGB, bO, bOh, bA, bH, bAct, bQG, bQGS, bRope, bHf, bLogits, bDummy;
    id<MTLBuffer> bXQ, bXSPf, bPXQ, bPXS;
    id<MTLBuffer> bDCur, bDXh, bDAct, bDP, bDO, bDA, bDQG, bDH, bDRope, bDGU, bXS, bPart, bDraft, bMCur, bMEmb, bMHin, bMH;
    id<MTLBuffer> bArgIdx, bArgMax, bArgSum;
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
        enc = useSerial ? [cb computeCommandEncoder]
                        : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        noBarrier = true;
    }
}

void EngineImpl::flush(bool wait) {
    if (cb) {
        [enc endEncoding];
        [cb commit];
        inflight.push_back(cb);
        cb = nil;
        enc = nil;
    }
    if (wait && !inflight.empty()) {
        std::string firstErr;
        for (id<MTLCommandBuffer> c : inflight) {
            [c waitUntilCompleted];
            if (firstErr.empty() && c.status == MTLCommandBufferStatusError)
                firstErr = c.error ? c.error.localizedDescription.UTF8String : "unknown";
        }
        inflight.clear();
        if (!firstErr.empty()) throw std::runtime_error("engine: GPU command buffer failed: " + firstErr);
    }
}

template <typename T>
void EngineImpl::enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out) {
    begin();
    if (!useSerial && !noBarrier && !nextPar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    noBarrier = false;
    nextPar = false;
    id<MTLComputePipelineState> ps = pipe(name, fcB, fcMode, fcFmt);
    fcB = -1; fcMode = 0; fcFmt = 0;
    [enc setComputePipelineState:ps];
    [enc setBytes:&args length:sizeof(T) atIndex:0];
    int i = 1;
    for (const B & b : bufs) [enc setBuffer:(b.buf ? b.buf : bDummy) offset:(b.buf ? b.off : 0) atIndex:i++];
    *out = ps;
}

template <typename T>
void EngineImpl::groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads) {
    if (gx == 0 || gy == 0) { fcB = -1; nextPar = false; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void EngineImpl::threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty) {
    if (tx == 0 || ty == 0) { fcB = -1; nextPar = false; return; }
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

void EngineImpl::gemm_i8(const PMat & W, B xQ, B xS, B bC, uint32_t N, uint32_t ldc, bool halfOut) {
    const size_t gx = W.rowsPad / 128;
    const uint32_t nFull = (N / 128) * 128;
    const uint32_t rem = N - nFull;
    for (uint32_t u = 0; u < W.nb; ++u) {
        if (nFull > 0) {
            const char * kn = halfOut ? "k_gemm_i8_h" : "k_gemm_i8";
            GemmI8Args a{N, W.rowsPad, W.K, ldc, u * W.ks, W.ks, W.nb, u > 0 ? 1u : 0u, 0, 0, 0, 0};
            groups(kn, a, {xQ, xS, B(W.q), B(W.sc), bC}, gx, nFull / 128, 256);
        }
        if (rem > 0) {
            if (nFull > 0) par();
            const char * kn = rem <= 32 ? (halfOut ? "k_gemm_i8_h32" : "k_gemm_i8_32")
                                        : (halfOut ? "k_gemm_i8_h64" : "k_gemm_i8_64");
            const size_t gy = rem <= 64 ? 1 : 2;
            GemmI8Args a{N, W.rowsPad, W.K, ldc, u * W.ks, W.ks, W.nb, u > 0 ? 1u : 0u, nFull, 0, 0, 0};
            groups(kn, a, {xQ, xS, B(W.q), B(W.sc), bC}, gx, gy, 128);
        }
    }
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
    GIN_PAD = (GIN + 127) & ~127u;
    AIN = 2 * DQ + 2 * DKV;
    LDX = FF;
}

void EngineImpl::build_library() {
    NSString * src = [[NSString alloc] initWithBytes:kernels_metal_src length:kernels_metal_src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions * o = [MTLCompileOptions new];
    if (@available(macOS 27.0, *)) {
    } else {
        throw std::runtime_error("engine: this build needs macOS 27 or later (its kernels use Metal 4.1)");
    }
    o.languageVersion = MTLLanguageVersion4_1;
    o.preprocessorMacros = @{
        @"D": @(hp.D), @"FF": @(hp.FF), @"NH": @(hp.NH), @"NKV": @(hp.NKV), @"DH": @(hp.DH), @"GKH": @(hp.GKH),
        @"GVH": @(hp.GVH), @"DS": @(hp.DS), @"NCONV": @(hp.NCONV),
        @"AQ": @(AQ), @"AC": @(AC), @"ANSG": @(ANSG), @"GCOL": @(gcol), @"MVR": @(mvr), @"M8T": @(m8t), @"BMAX": @(BMAX),
    };
    NSError * err = nil;
    lib = [dev newLibraryWithSource:src options:o error:&err];
    if (!lib) throw std::runtime_error(std::string("engine: kernel compilation failed: ") + err.localizedDescription.UTF8String);
}

// ----------------------------------------------------------------------------------------------------
const std::vector<float> & EngineImpl::signs(uint32_t K) {
    auto it = signVals.find(K);
    if (it == signVals.end()) {
        if (!signVals.empty() || K % 1024) throw std::runtime_error("engine: no Hadamard sign vector for width " + std::to_string(K));
        it = signVals.emplace(K, std::vector<float>(K, 1.0f)).first;
    }
    return it->second;
}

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

void EngineImpl::xhad_mat(const Mat & M, id<MTLBuffer> dstQ, id<MTLBuffer> dstS, uint32_t pKs, uint32_t rowsPad) {
    const uint32_t nb = M.K / pKs;
    for (size_t si = 0; si < M.segs.size(); ++si) {
        const Seg & sg = M.segs[si];
        if (si > 0) par();
        const uint32_t gx = (si + 1 == M.segs.size() && rowsPad > M.rows) ? (rowsPad - sg.row0) : sg.rows;
        XHadArgs a{sg.rows, M.K, pKs, nb, sg.row0, 0, 0, 0};
        fc(0, 0, sg.fmt);
        groups("k_xhad", a, {B(M.buf, sg.off), B(dstQ), B(dstS)}, gx, nb, 256);
    }
}

Mat EngineImpl::load_mat(const std::vector<const GGTensor *> & ts, uint32_t K, bool mainFile, PMat * outP, uint32_t pKs, bool force4, bool forceGen8) {
    Mat M;
    M.K = K;
    struct Part { const GGTensor * t; int fmt; size_t off; uint32_t row0; uint32_t segRow0; bool fold; bool isRotated; };
    for (const GGTensor * t : ts) M.rot = M.rot || (mainFile && rotNames.count(t->name));
    const float * sgn = M.rot ? signs(K).data() : nullptr;
    std::vector<Part> parts;
    size_t off = 0;
    for (const GGTensor * t : ts) {
        if (t->dims.size() != 2 || t->dims[0] != K || K % 256 || t->dims[1] % 8)
            throw std::runtime_error("engine: unexpected shape for tensor " + t->name);
        const uint32_t rows = (uint32_t) t->dims[1];
        const bool isRotated = mainFile && rotNames.count(t->name);
        const bool fold = M.rot && !isRotated;
        int fmt = (force4 && K <= FF) ? F_N4
                : (fold ? (native_fmt(t->type, K, true) == F_H ? F_H : F_Q8)
                        : native_fmt(t->type, K, force8));
        if (forceGen8 && fmt == F_H) fmt = F_Q8;
        if (tiled && rows % m8t == 0) {
            if (force4) {
                if (fmt == F_N4 && K <= FF) fmt = F_N4L;
            } else {
                if (fmt == F_Q8) fmt = F_Q8T;
                else if (fmt == F_N4 && K <= FF) fmt = (t->type == GG_Q4_K && !fold && K % 256 == 0) ? F_Q4KT : F_N4L;
                else if (fmt == F_N4T && K <= FF) fmt = F_N4TL;
                else if (fmt == F_N5 && K <= FF) fmt = (t->type == GG_Q5_K && !fold && K % 256 == 0) ? F_Q5KT : F_N5L;
                else if (fmt == F_Q8S && K <= FF) fmt = (t->type == GG_Q6_K && !fold && K % 256 == 0) ? F_Q6KT : F_Q8ST;
            }
        }
        if (M.segs.empty() || M.segs.back().fmt != fmt) {
            off = (off + 15) & ~(size_t) 15;
            Seg sg;
            sg.fmt = fmt; sg.row0 = M.rows; sg.off = off;
            M.segs.push_back(sg);
        }
        const uint32_t segRow0 = M.segs.back().row0;
        const size_t segOff = M.segs.back().off;
        M.segs.back().rows += rows;
        parts.push_back({t, fmt, fmt_is_tiled(fmt) ? segOff : off, M.rows, segRow0, fold, isRotated});
        off += (size_t) rows * fmt_row_bytes(fmt, K);
        fmtBytes[fmt] += (size_t) rows * fmt_row_bytes(fmt, K);
        M.rows += rows;
    }
    M.buf = new_buf(off + 65536);
    uint8_t * base = (uint8_t *) M.buf.contents;
    const bool gpuXhad = outP && pKs > 0 && !M.rot;
    int8_t * pqBase = nullptr;
    float * psBase = nullptr;
    uint32_t pNb = 0;
    if (outP && pKs > 0) {
        pNb = K / pKs;
        outP->rows = M.rows;
        outP->rowsPad = (M.rows + 127) & ~127u;
        outP->K = K; outP->ks = pKs; outP->nb = pNb;
        outP->q = new_buf((size_t) outP->rowsPad * K + 4096);
        outP->sc = new_buf((size_t) outP->rowsPad * pNb * 4 + 4096);
        if (!gpuXhad) {
            pqBase = (int8_t *) outP->q.contents;
            psBase = (float *) outP->sc.contents;
            if (outP->rowsPad > M.rows) {
                memset(pqBase + (size_t) M.rows * K, 0, (size_t) (outP->rowsPad - M.rows) * K);
                memset(psBase + (size_t) M.rows * pNb, 0, (size_t) (outP->rowsPad - M.rows) * pNb * 4);
            }
        }
    }
    const size_t T = (size_t) m8t;
    for (const Part & pt : parts) {
        const size_t rows = pt.t->dims[1], per = 16;
        const uint8_t * src = pt.t->data;
        const uint32_t type = pt.t->type, row0 = pt.row0, segRelRow0 = pt.row0 - pt.segRow0;
        const int fmt = pt.fmt;
        const bool directK = fmt == F_Q4KT || fmt == F_Q5KT || fmt == F_Q6KT;
        const int baseFmt = fmt == F_Q8T ? F_Q8 : fmt == F_N4L ? F_N4 : fmt == F_N4TL ? F_N4T : fmt == F_N5L ? F_N5 : fmt == F_Q8ST ? F_Q8S : fmt;
        const size_t rowB = directK ? 0 : fmt_row_bytes(baseFmt, K);
        const bool isTiled = fmt_is_tiled(fmt);
        const bool fold = pt.fold, isRotated = pt.isRotated;
        uint8_t * dst = base + pt.off;
        dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            std::vector<float> tmp(directK ? 0 : K), ptmp(pqBase ? K : 0), t1(pqBase ? pKs : 0), t2(pqBase ? pKs : 0);
            std::vector<uint8_t> rowbuf((isTiled && !directK) ? rowB : 0);
            for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) {
                if (pqBase) {
                    dequant_range(type, src, r * K, (r + 1) * K, ptmp.data());
                    if (isRotated && sgn) {
                        fwht_blocks(ptmp.data(), K, 1024);
                        for (size_t i = 0; i < K; ++i) ptmp[i] *= sgn[i];
                    }
                    const size_t gr = (size_t) row0 + r;
                    for (uint32_t u = 0; u < pNb; ++u) {
                        had2_quant_slice_cpu(ptmp.data() + (size_t) u * pKs, pKs,
                                             pqBase + gr * K + (size_t) u * pKs,
                                             psBase + gr * pNb + u,
                                             t1.data(), t2.data());
                    }
                }
                if (fmt == F_Q4KT) { pack_q4kt_row(src, r, r + segRelRow0, K, T, dst); continue; }
                if (fmt == F_Q5KT) { pack_q5kt_row(src, r, r + segRelRow0, K, T, dst); continue; }
                if (fmt == F_Q6KT) { pack_q6kt_row(src, r, r + segRelRow0, K, T, dst); continue; }
                uint8_t * target = isTiled ? rowbuf.data() : (dst + r * rowB);
                if (!fold) {
                    encode_row(type, src, r, K, baseFmt, target, tmp.data());
                } else {
                    dequant_range(type, src, r * K, (r + 1) * K, tmp.data());
                    for (size_t i = 0; i < K; ++i) tmp[i] *= sgn[i];
                    fwht_blocks(tmp.data(), K, 1024);
                    encode_f32(tmp.data(), K, baseFmt, target);
                }
                if (isTiled) pack_tiled_row(fmt, rowbuf.data(), r + segRelRow0, K, T, dst);
            }
        });
    }
    if (gpuXhad) xhad_mat(M, outP->q, outP->sc, pKs, outP->rowsPad);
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

    head = load_mat({&g.get("output.weight")}, D);
    check(head, hp.vocab, "output.weight");
    if (hasMtp && mtpFile && getenv("QW_MTP_OWN")) {
        mtpEmbd = &mtpFile->get("token_embd.weight");
        headDraft = load_mat({&mtpFile->get("output.weight")}, D, false, nullptr, 0, draft4);
        check(headDraft, hp.vocab, "output.weight (draft file)");
    } else if (hasMtp && draft4 && !head.rot) {
        headDraft = load_mat({&g.get("output.weight")}, D, true, nullptr, 0, true);
        check(headDraft, hp.vocab, "output.weight (4-bit draft head)");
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
        const bool fp = fastPrefill && !mtp;
        const bool m4 = mtp && draft4 && rotNames.empty();
        L.small = new_buf((2 * D + GC * hp.NCONV + 2 * hp.GVH + hp.DS + 2 * hp.DH + 3 * D) * 4);
        float * sm = (float *) L.small.contents;
        size_t so = 0;
        L.oN1 = so; so += D; L.oN2 = so; so += D;
        copy_f32(s, p + "attn_norm.weight", sm + L.oN1, D);
        copy_f32(s, p + "post_attention_norm.weight", sm + L.oN2, D);
        if (!L.attn) {
            L.gi = nGdn++;
            L.IN = load_mat({T("attn_qkv.weight"), T("attn_gate.weight"), T("ssm_beta.weight"), T("ssm_alpha.weight")}, D, mf, fp ? &L.pIN : nullptr, D);
            check(L.IN, GIN, p + "attn_qkv/attn_gate/ssm_beta/ssm_alpha");
            L.OUT = load_mat({T("ssm_out.weight")}, GV, mf, fp ? &L.pOUT : nullptr, GV);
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
            L.IN = load_mat({T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight")}, D, mf, fp ? &L.pIN : nullptr, D, m4, gen8 && !mtp);
            check(L.IN, AIN, p + "attn_q/attn_k/attn_v");
            L.OUT = load_mat({T("attn_output.weight")}, DQ, mf, fp ? &L.pOUT : nullptr, DQ, m4, gen8 && !mtp);
            check(L.OUT, D, p + "attn_output.weight");
            L.oQN = so; so += hp.DH; L.oKN = so; so += hp.DH;
            copy_f32(s, p + "attn_q_norm.weight", sm + L.oQN, hp.DH);
            copy_f32(s, p + "attn_k_norm.weight", sm + L.oKN, hp.DH);
            if (mtp) {
                L.EH = load_mat({T("nextn.eh_proj.weight")}, 2 * D, mf, nullptr, 0, m4);
                check(L.EH, D, p + "nextn.eh_proj.weight");
                L.oEN = so; so += D; L.oHN = so; so += D; L.oHeadN = so; so += D;
                copy_f32(s, p + "nextn.enorm.weight", sm + L.oEN, D);
                copy_f32(s, p + "nextn.hnorm.weight", sm + L.oHN, D);
                if (s.find(p + "nextn.shared_head_norm.weight")) copy_f32(s, p + "nextn.shared_head_norm.weight", sm + L.oHeadN, D);
                else memcpy(sm + L.oHeadN, bOutNorm.contents, D * 4);
                L.ehH = new_buf((size_t) D * 2 * D * 2 + 65536, true);
                expand(L.EH, L.ehH, 0);
                L.kvH = new_buf((size_t) 2 * DKV * D * 2 + 65536, true);
                expand(L.IN, L.kvH, 0, 0, 1, 2 * DQ, 2 * DKV);
            }
        }
        L.GU = load_mat({T("ffn_gate.weight"), T("ffn_up.weight")}, D, mf, fp ? &L.pGU : nullptr, D, m4);
        check(L.GU, 2 * FF, p + "ffn_gate/ffn_up");
        L.DN = load_mat({T("ffn_down.weight")}, FF, mf, fp ? &L.pDN : nullptr, DN_SLICE, m4);
        check(L.DN, D, p + "ffn_down.weight");
        flush(false);
    }
    flush(true);

    if (!fastPrefill && !ontheflyPrefill) {
        wfIN = 0;
        wfOUT = wfIN + (size_t) GIN * D * 2;
        wfGU = wfOUT + (size_t) D * DQ * 2;
        wfDN = wfGU + (size_t) 2 * FF * D * 2;
        bWf = new_buf(wfDN + (size_t) D * FF * 2 + 65536, true);
    }
    if (opt.verbose) {
        fprintf(stderr, "engine: weights loaded in %.2fs:", now_s() - t0);
        for (int f = 0; f < F_COUNT; ++f)
            if (fmtBytes[f]) fprintf(stderr, " %s %.2f GB;", fmt_name(f), (double) fmtBytes[f] / 1e9);
        fprintf(stderr, " prefill: %s;%s%s draft block: %s\n",
                fastPrefill ? "int8-hadamard" : ontheflyPrefill ? "int8-hadamard (on-the-fly)" : "fp16",
                kv8 ? " kv8;" : "", gen8 ? " gen8;" : "",
                !hasMtp ? "none" : mtpFile ? mtpFile->path().c_str() : "built in");
    }
}

void EngineImpl::alloc_state() {
    NB_ = (std::max(128, opt.batch) + 127) & ~127;
    const size_t N = NB_;
    bS = new_buf((size_t) nGdn * GV * hp.DS * 4, true);
    bSnap = new_buf((size_t) nGdn * GV * hp.DS * 4, true);
    bHist = new_buf((size_t) nGdn * HSLOTS * GC * 4, true);
    bCQr = new_buf((size_t) nGdn * HSLOTS * GC * 4, true);
    bGBr = new_buf((size_t) nGdn * HSLOTS * 2 * hp.GVH * 4, true);
    kvK.resize(nAttn);
    kvV.resize(nAttn);
    kvKs.resize(nAttn);
    kvVs.resize(nAttn);

    bEmbF = new_buf(N * D * 4, true);
    bCur = new_buf(N * D * 4, true);
    bXh = new_buf(N * 2 * D * 2, true);
    bP = new_buf(N * GIN_PAD * 4, true);
    bCQ = new_buf(N * GC * 4, true);
    bGB = new_buf(N * 2 * hp.GVH * 4, true);
    bO = new_buf(N * GV * 4, true);
    bOh = new_buf(N * DQ * 2, true);
    bA = new_buf(N * D * 4, true);
    const bool i8Prefill = fastPrefill || ontheflyPrefill;
    bH = new_buf(N * 2 * FF * (i8Prefill ? 2 : 4), true);
    if (!i8Prefill) bAct = new_buf(N * FF * 2, true);
    if (i8Prefill) {
        bXQ = new_buf(N * FF, true);
        bXSPf = new_buf(N * 8 * 4, true);
    }
    if (ontheflyPrefill) {
        const size_t maxRows = (2 * FF + 127) & ~(size_t) 127;
        bPXQ = new_buf(maxRows * D + 65536, true);
        bPXS = new_buf(maxRows * 8 * 4 + 4096, true);
    }
    bQG = new_buf(((size_t) N * hp.NH + 64) * hp.DH * 2, true);
    if (kv8) bQGS = new_buf(((size_t) N * hp.NH + 64) * 2, true);
    bRope = new_buf(N * 64 * 4, true);
    bHf = new_buf(N * D * 4, true);
    bLogits = new_buf((size_t) BMAX * hp.vocab * 4, true);

    bDCur = new_buf(BMAX * D * 4, true);
    bDXh = new_buf((size_t) (BMAX + 8) * LDX * 2, true);
    bDAct = new_buf((size_t) (BMAX + 8) * FF * 2, true);
    bDP = new_buf((size_t) BMAX * GIN_PAD * 4, true);
    bDO = new_buf((size_t) BMAX * GV * 4, true);
    bDA = new_buf((size_t) BMAX * D * 4, true);
    bDQG = new_buf((size_t) BMAX * DQ * 2, true);
    bDH = new_buf(BMAX * D * 4, true);
    bDRope = new_buf(BMAX * 64 * 4, true);
    bDGU = new_buf((size_t) BMAX * 2 * FF * 4, true);
    bXS = new_buf(((size_t) (FF / 32) * BMAX + 16) * 4, true);
    bDraft = new_buf((size_t) hp.vocab * 4, true);
    bMCur = new_buf((BMAX + 1) * D * 4, true);
    bMEmb = new_buf((BMAX + 1) * D * 4, true);
    bMHin = new_buf((BMAX + 1) * D * 4, true);
    bMH = new_buf((BMAX + 1) * D * 4, true);
    bArgIdx = new_buf(64 * 4, true);
    bArgMax = new_buf(64 * 4, true);
    bArgSum = new_buf(64 * 4, true);
    hTail.assign((size_t) BMAX * D, 0.0f);
    reset();
}

// ----------------------------------------------------------------------------------------------------
// checkpoints
// ----------------------------------------------------------------------------------------------------
void EngineImpl::save_checkpoint(bool promptEnd) {
    const int pos = (int) seq.size();
    if (pos == 0 || gdnPos != pos) return;
    make_checkpoint(pos, (const float *) bS.contents, hTail.data() + (size_t) curRow * D, promptEnd ? logits() : nullptr);
}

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
    while (ckpts.size() > 12) {
        size_t victim = 0;
        int best = INT32_MAX;
        for (size_t i = 0; i + 2 < ckpts.size(); ++i) {
            const int gap = ckpts[i].pos - (i ? ckpts[i - 1].pos : 0);
            if (gap < best) { best = gap; victim = i; }
        }
        ckpts.erase(ckpts.begin() + victim);
    }
}

// Memory for conversations set aside: an eighth of the machine's, at most 16 GB, or 4 GB with --low-mem
size_t EngineImpl::stash_budget() const {
    const size_t ram = (size_t) [NSProcessInfo processInfo].physicalMemory;
    return std::min(ram / 8, (size_t) (opt.low_mem ? 4 : 16) << 30);
}

// Copy the current conversation aside.  Without keepActive its snapshots are moved instead of copied, and the
// caller replaces the active state.
void EngineImpl::stash_current(bool keepActive) {
    if (seq.size() < 256 || opt.kv_sessions <= 1) return;
    settle();
    const size_t ckB = ((size_t) nGdn * GV * hp.DS + (size_t) nGdn * (hp.NCONV - 1) * GC + D + hp.vocab) * 4;
    const size_t fixedB = ((size_t) nGdn * GV * hp.DS + (size_t) nGdn * HSLOTS * GC + hTail.size() + hp.vocab) * 4
                        + (size_t) nAttn * 2 * seq.size() * (DKV * (kv8 ? 1 : 2) + (kv8 ? hp.NKV * 2 : 0));
    const size_t budget = stash_budget();
    if (fixedB > budget) return;
    StashedSession s;
    s.ckpts = keepActive ? ckpts : std::move(ckpts);
    // too large with all its snapshots: thin them out, keeping the two latest
    while (s.ckpts.size() > 2 && fixedB + s.ckpts.size() * ckB > budget)
        s.ckpts.erase(s.ckpts.begin() + (ptrdiff_t) ((s.ckpts.size() - 2) / 2));
    s.bytes = fixedB + s.ckpts.size() * ckB;
    if (s.bytes > budget) return;
    size_t total = s.bytes;
    for (const auto & o : stash) total += o.bytes;
    while (!stash.empty() && (total > budget || (int) stash.size() >= opt.kv_sessions - 1)) {
        total -= stash.front().bytes;
        stash.erase(stash.begin());
    }
    s.seq = seq;
    s.spos = spos;
    s.gdnPos = gdnPos;
    s.mtpPos = mtpPos;
    s.passPos = passPos;
    s.passN = passN;
    s.curRow = curRow;
    memcpy(s.passTok, passTok, sizeof(passTok));
    s.hTail = hTail;
    const size_t ns = (size_t) nGdn * GV * hp.DS;
    s.S.assign((const float *) bS.contents, (const float *) bS.contents + ns);
    const size_t nh = (size_t) nGdn * HSLOTS * GC;
    s.hist.assign((const float *) bHist.contents, (const float *) bHist.contents + nh);
    s.logits.assign(logits(), logits() + hp.vocab);
    s.kvLen = (int) seq.size();
    const size_t elemB = kv8 ? 1 : 2;
    const size_t kvB = (size_t) s.kvLen * DKV * elemB;
    const size_t scB = (size_t) s.kvLen * hp.NKV * 2;
    s.kvK.resize(nAttn); s.kvV.resize(nAttn);
    if (kv8) { s.kvKs.resize(nAttn); s.kvVs.resize(nAttn); }
    for (int v = 0; v < nAttn; ++v) {
        s.kvK[v].resize(kvB); memcpy(s.kvK[v].data(), kvK[v].contents, kvB);
        s.kvV[v].resize(kvB); memcpy(s.kvV[v].data(), kvV[v].contents, kvB);
        if (kv8) {
            s.kvKs[v].resize(scB); memcpy(s.kvKs[v].data(), kvKs[v].contents, scB);
            s.kvVs[v].resize(scB); memcpy(s.kvVs[v].data(), kvVs[v].contents, scB);
        }
    }
    stash.push_back(std::move(s));
}

void EngineImpl::restore_stashed(size_t idx) {
    StashedSession s = std::move(stash[idx]);
    stash.erase(stash.begin() + (ptrdiff_t) idx);
    stash_current(/*keepActive=*/false);
    ensure_kv(s.kvLen + 256);
    seq = std::move(s.seq);
    spos = std::move(s.spos);
    ckpts = std::move(s.ckpts);
    gdnPos = s.gdnPos;
    mtpPos = s.mtpPos;
    passPos = s.passPos;
    passN = s.passN;
    curRow = s.curRow;
    memcpy(passTok, s.passTok, sizeof(passTok));
    hTail = std::move(s.hTail);
    memcpy(bS.contents, s.S.data(), s.S.size() * 4);
    memcpy(bHist.contents, s.hist.data(), s.hist.size() * 4);
    memcpy((float *) bLogits.contents + (size_t) curRow * hp.vocab, s.logits.data(), s.logits.size() * 4);
    const size_t elemB = kv8 ? 1 : 2;
    const size_t kvB = (size_t) s.kvLen * DKV * elemB;
    const size_t scB = (size_t) s.kvLen * hp.NKV * 2;
    for (int v = 0; v < nAttn; ++v) {
        memcpy(kvK[v].contents, s.kvK[v].data(), kvB);
        memcpy(kvV[v].contents, s.kvV[v].data(), kvB);
        if (kv8) {
            memcpy(kvKs[v].contents, s.kvKs[v].data(), scB);
            memcpy(kvVs[v].contents, s.kvVs[v].data(), scB);
        }
    }
    memset(ngTab, -1, sizeof(ngTab));
    ngIndexed = 0;
    ng_advance();
    lastPassAcc = 0;
    curPassAcc = 0;
}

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
    ngIndexed = std::min(ngIndexed, c.pos);
    lastPassAcc = 0;
    curPassAcc = 0;
    gdnPos = c.pos;
    mtpPos = c.pos;
    passPos = c.pos - 1; passN = 1; curRow = 0;
    passTok[0] = seq.back();
    memcpy(hTail.data(), c.h.data(), D * 4);
    if (needLogits) memcpy(bLogits.contents, c.logits.data(), c.logits.size() * 4);
    ckpts.erase(ckpts.begin() + best + 1, ckpts.end());
    return true;
}

void EngineImpl::reset_active() {
    flush(true);
    ckpts.clear();
    seq.clear();
    spos.clear();
    gdnPos = 0;
    mtpPos = 0;
    passPos = 0; passN = 0; curRow = 0;
    memset(ngTab, -1, sizeof(ngTab));
    ngIndexed = 0;
    lastPassAcc = 0;
    curPassAcc = 0;
    memset(bS.contents, 0, bS.length);
    memset(bHist.contents, 0, bHist.length);
    std::fill(hTail.begin(), hTail.end(), 0.0f);
}

void EngineImpl::reset() {
    stash.clear();
    reset_active();
}

void EngineImpl::ng_advance() {
    const int n = (int) seq.size();
    if (ngIndexed > n) ngIndexed = n;
    for (int i = std::max(3, ngIndexed); i < n; ++i) {
        const int32_t a = seq[i - 3], b = seq[i - 2], c = seq[i - 1], d = seq[i];
        if ((a | b | c | d) < 0) continue;
        const uint32_t h = ng_hash(a, b, c, d);
        if (ngTab[h][0] < 0 || i - ngTab[h][0] >= 4) {
            ngTab[h][3] = ngTab[h][2];
            ngTab[h][2] = ngTab[h][1];
            ngTab[h][1] = ngTab[h][0];
        }
        ngTab[h][0] = i;
    }
    ngIndexed = n;
}

int EngineImpl::ng_lookup(const int32_t * tail, int tailLen, int maxPos, int * outLen) const {
    *outLen = 0;
    if (tailLen < 4) return -1;
    const int32_t a = tail[tailLen - 4], b = tail[tailLen - 3], c = tail[tailLen - 2], d = tail[tailLen - 1];
    if ((a | b | c | d) < 0) return -1;
    const uint32_t h = ng_hash(a, b, c, d);
    int bestP = -1, bestL = 0;
    const int lim = std::min(maxPos, (int) seq.size());
    for (int slot = 0; slot < 4; ++slot) {
        const int p = ngTab[h][slot];
        if (p < 3 || p + 1 >= lim) continue;
        if (seq[p] != d || seq[p - 1] != c || seq[p - 2] != b || seq[p - 3] != a) continue;
        if (seq[p + 1] < 0 || seq[p + 1] >= hp.vocab) continue;
        int L = 4;
        while (L < tailLen && p >= L && seq[p - L] == tail[tailLen - 1 - L]) ++L;
        if (L > bestL) { bestL = L; bestP = p; }
    }
    *outLen = bestL;
    return bestP;
}

void EngineImpl::ensure_kv(int upto) {
    if (upto <= kvCap) return;
    int cap = std::max(kvCap, 8192);
    while (cap < upto + 256) cap *= 2;
    cap = std::min(cap, (opt.max_ctx + 1024 + 256 + 255) & ~255);
    if (cap < upto + 256) throw std::runtime_error("engine: attention cache request beyond the context limit");
    flush(true);
    const size_t elemB = kv8 ? 1 : 2;
    for (int v = 0; v < nAttn; ++v) {
        id<MTLBuffer> k = new_buf((size_t) cap * DKV * elemB, true), vv = new_buf((size_t) cap * DKV * elemB, true);
        if (kvCap > 0) {
            memcpy(k.contents, kvK[v].contents, (size_t) kvCap * DKV * elemB);
            memcpy(vv.contents, kvV[v].contents, (size_t) kvCap * DKV * elemB);
        }
        drop_buf(kvK[v]);
        drop_buf(kvV[v]);
        kvK[v] = k;
        kvV[v] = vv;
        if (kv8) {
            id<MTLBuffer> ks = new_buf((size_t) cap * hp.NKV * 2, true), vs = new_buf((size_t) cap * hp.NKV * 2, true);
            if (kvCap > 0) {
                memcpy(ks.contents, kvKs[v].contents, (size_t) kvCap * hp.NKV * 2);
                memcpy(vs.contents, kvVs[v].contents, (size_t) kvCap * hp.NKV * 2);
            }
            drop_buf(kvKs[v]);
            drop_buf(kvVs[v]);
            kvKs[v] = ks;
            kvVs[v] = vs;
        }
    }
    kvCap = cap;
    partChunks = std::max(66, cap / CHUNK_KEYS + 2);
    drop_buf(bPart);
    bPart = new_buf((size_t) partChunks * BMAX * hp.NH * (hp.DH + 4) * 4, true);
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
    bool anyImg = false;
    for (int i = 0; i < n; ++i) if (toks[i] < 0) { anyImg = true; break; }
    if (!anyImg && n <= BMAX) {
        for (int i = 0; i < n; ++i) {
            const int32_t t = toks[i];
            float * o = dst + (size_t) i * d;
            if (t >= vocab) { memset(o, 0, d * 4); continue; }
            dequant_range(type, base, (size_t) t * d, (size_t) (t + 1) * d, o);
            if (sg) {
                fwht_blocks(o, d, 1024);
                for (uint32_t k = 0; k < d; ++k) o[k] *= sg[k];
            }
        }
        return;
    }
    std::vector<const float *> rowv(anyImg ? n : 0, nullptr);
    std::vector<std::shared_ptr<const std::vector<float>>> hold;
    if (anyImg) {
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
    const float * const * imgRow = anyImg ? rowv.data() : nullptr;
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const int32_t t = toks[i];
        if (t < 0 && imgRow && imgRow[i]) { memcpy(dst + i * d, imgRow[i], d * 4); return; }
        if (t < 0 || t >= vocab) { memset(dst + i * d, 0, d * 4); return; }
        dequant_range(type, base, (size_t) t * d, (size_t) (t + 1) * d, dst + i * d);
        if (sg) {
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

void EngineImpl::positions(const int32_t * toks, int n, int idx0, RPos * out) {
    const int have = (int) seq.size();
    int32_t prevTok = 0;
    RPos prev{0, 0, 0, 0};
    if (have > 0 && idx0 > 0) {
        prevTok = seq[have - 1];
        prev = spos[have - 1];
        const int gap = idx0 - have;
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

void EngineImpl::fill_rope(id<MTLBuffer> buf, int idx0, int n, const int32_t * toks) {
    float * r = (float *) buf.contents;
    const int half = hp.ropeDims / 2;
    double freq[64];
    for (int i = 0; i < half; ++i) freq[i] = pow((double) hp.ropeBase, -(double) i / half);
    std::vector<RPos> rp(n);
    if (fakePos) for (int t = 0; t < n; ++t) rp[t] = RPos{idx0 + t, idx0 + t, idx0 + t, idx0 + t + 1};
    else positions(toks, n, idx0, rp.data());
    const int s1 = 3 * hp.ropeSec[1], s2 = 3 * hp.ropeSec[2];
    if (n >= 128) {
        const RPos * rpp = rp.data();
        const double * fq = freq;
        const size_t per = 64, nch = (size_t) (n + per - 1) / per;
        dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            const int t0 = (int) (ci * per), t1 = std::min(n, t0 + (int) per);
            for (int t = t0; t < t1; ++t) {
                float * row = r + (size_t) t * 2 * half;
                for (int i = 0; i < half; ++i) {
                    const int ax = i % 3;
                    const int32_t pos = ax == 1 && i < s1 ? rpp[t].h : ax == 2 && i < s2 ? rpp[t].w : rpp[t].t;
                    double s, c;
                    __sincos((double) pos * fq[i], &s, &c);
                    row[2 * i] = (float) c;
                    row[2 * i + 1] = (float) s;
                }
            }
        });
        return;
    }
    for (int t = 0; t < n; ++t) {
        float * row = r + (size_t) t * 2 * half;
        for (int i = 0; i < half; ++i) {
            const int ax = i % 3;
            const int32_t pos = ax == 1 && i < s1 ? rp[t].h : ax == 2 && i < s2 ? rp[t].w : rp[t].t;
            double s, c;
            __sincos((double) pos * freq[i], &s, &c);
            row[2 * i] = (float) c;
            row[2 * i + 1] = (float) s;
        }
    }
}

void EngineImpl::expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t row0, uint32_t step, uint32_t rFrom, uint32_t rCount) {
    if (rCount == 0) rCount = M.rows - rFrom;
    for (const Seg & sg : M.segs) {
        const uint32_t lo = std::max(sg.row0, rFrom), hi = std::min(sg.row0 + sg.rows, rFrom + rCount);
        if (lo >= hi) continue;
        if (fmt_is_tiled(sg.fmt)) {
            if ((lo - sg.row0) % m8t != 0) throw std::runtime_error("engine: unaligned tiled expand");
            const size_t tileBytes = (size_t) m8t * fmt_row_bytes(sg.fmt, M.K);
            const size_t tileOff = (size_t) ((lo - sg.row0) / m8t) * tileBytes;
            XArgs a{hi - lo, M.K, row0 + (lo - rFrom) * step, step};
            fc(0, 0, sg.fmt);
            threads("k_expand", a, {B(M.buf, sg.off + tileOff), B(dst, dstOff)}, M.K / 32, hi - lo);
        } else {
            XArgs a{hi - lo, M.K, row0 + (lo - rFrom) * step, step};
            fc(0, 0, sg.fmt);
            threads("k_expand", a, {B(M.buf, sg.off + (size_t) (lo - sg.row0) * fmt_row_bytes(sg.fmt, M.K)), B(dst, dstOff)}, M.K / 32, hi - lo);
        }
    }
}

void EngineImpl::dequant(const LayerW & L, id<MTLBuffer> dst) {
    bool prev = false;
    if (!L.IN.direct()) { expand(L.IN, dst, wfIN); prev = true; }
    if (prev) par();
    expand(L.OUT, dst, wfOUT);
    par();
    expand(L.GU, dst, wfGU);
    par();
    expand(L.DN, dst, wfDN);
}

void EngineImpl::gdn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B CQ, B GB, uint32_t slot0, uint32_t mask) {
    GatesArgs ga{(uint32_t) N, ldp, GC + GV, slot0, mask, 0, 0, 0};
    threads("k_gdn_gates", ga, {P, B(L.small, L.oDt * 4), B(L.small, L.oA * 4), GB}, hp.GVH, N);
    par();
    GPrepArgs pa{(uint32_t) N, pos0, ldp, slot0, mask, hp.eps, 0, 0};
    const size_t ho = (size_t) L.gi * HSLOTS * GC * 4;
    groups("k_gdn_prep", pa, {P, B(L.small, L.oConv * 4), B(bHist, ho), CQ}, GC / hp.DS, N, 32);
    const int cnt = std::min(N, HSLOTS);
    // k_gdn_prep reads the NCONV - 1 ring slots before pos0: overlap the two only while the store cannot reach them
    if (cnt + hp.NCONV - 1 <= HSLOTS) par();
    HistArgs ha{(uint32_t) N, (uint32_t) pos0, ldp, (uint32_t) (N - cnt)};
    threads("k_hist_store", ha, {P, B(bHist, ho)}, GC / 4, cnt);
}

void EngineImpl::attn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B QG, id<MTLBuffer> rope, bool kvOnly, bool prefillQ8) {
    APrepArgs a{(uint32_t) N, (uint32_t) pos0, ldp, kvOnly ? (uint32_t) hp.NH : 0u, 1.0f / sqrtf((float) hp.DH), hp.eps, (kv8 && prefillQ8) ? 1u : 0u, 0};
    const size_t gx = (kvOnly ? 0 : hp.NH) + 2 * hp.NKV;
    if (kv8) {
        groups("k_attn_prep8", a, {P, B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(rope), QG,
                                   B(kvK[L.ai]), B(kvV[L.ai]), B(kvKs[L.ai]), B(kvVs[L.ai]), B(bQGS)}, gx, N, 32);
    } else {
        groups("k_attn_prep", a, {P, B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(rope), QG, B(kvK[L.ai]), B(kvV[L.ai])}, gx, N, 32);
    }
}

// ----------------------------------------------------------------------------------------------------
// prompt processing
// ----------------------------------------------------------------------------------------------------
void EngineImpl::forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits, int snapN) {
    pos0 += fakePos;
    ensure_kv(pos0 + N);
    profT = now_s();
    embed_rows(tokEmbd, toks, N, (float *) bEmbF.contents);
    memcpy(bCur.contents, bEmbF.contents, (size_t) N * D * 4);
    fill_rope(bRope, pos0, N, toks);
    prof("embed");
    const uint32_t gqa = hp.NH / hp.NKV;
    const uint32_t qt = 64 / gqa, qt8 = 32 / gqa;

    if (fastPrefill || ontheflyPrefill) {
        auto prepP = [&](const Mat & M, const PMat & resident, uint32_t pKs, bool canPar) -> PMat {
            if (!ontheflyPrefill) return resident;
            PMat tmp;
            tmp.rows = M.rows;
            tmp.rowsPad = (M.rows + 127) & ~127u;
            tmp.K = M.K; tmp.ks = pKs; tmp.nb = M.K / pKs;
            tmp.q = bPXQ; tmp.sc = bPXS;
            if (canPar) par();
            xhad_mat(M, bPXQ, bPXS, pKs, tmp.rowsPad);
            return tmp;
        };
        for (int il = 0; il < hp.nLayers; ++il) {
            const LayerW & L = layers[il];
            NormArgs na{(uint32_t) N, hp.eps, il > 0 ? 1u : 0u, 0, D, 0, 0, 0};
            groups("k_resnorm_q8", na, {B(bCur), B(bA), B(L.small, L.oN1 * 4), B(bXQ), B(bXSPf)}, N, 1, 256);
            prof("norm");
            const PMat pIN = prepP(L.IN, L.pIN, D, !profOn);
            if (ontheflyPrefill && profOn) prof("xhad");
            if (!L.attn) {
                gemm_i8(pIN, B(bXQ), B(bXSPf), B(bP), N, GIN_PAD);
                prof("gemm in");
                gdn_front(L, N, pos0, B(bP), GIN_PAD, B(bCQ), B(bGB), 0, 0xffffffffu);
                prof("gdn prep");
                const size_t sOff = (size_t) L.gi * GV * hp.DS * 4;
                const int lim = (snapN > 0 && snapN < N) ? (snapN - 1) : N;
                const int nCh = (gdnChunk && lim >= 64) ? (lim / 32) : 0;
                const int doneSt = nCh * 32;
                if (nCh > 0) {
                    const size_t chB = ((size_t) nCh * hp.GVH * 32 * hp.DS * 2 + 255) & ~(size_t) 255;
                    const size_t oW = 0, oUt = chB, oKd = 2 * chB, oQd = 3 * chB, oM = 4 * chB;
                    const size_t oG = (oM + (size_t) nCh * hp.GVH * 32 * 32 * 2 + 255) & ~(size_t) 255;
                    GdnChunkArgs ca{(uint32_t) nCh, GV, 1.0f / sqrtf((float) hp.DS), 0};
                    groups("k_gdn_wy", ca, {B(bCQ), B(bGB), B(bH, oW), B(bH, oUt), B(bH, oKd), B(bH, oQd), B(bH, oM), B(bH, oG)}, nCh, hp.GVH, 128);
                    groups("k_gdn_scan", ca, {B(bH, oW), B(bH, oUt), B(bH, oKd), B(bH, oQd), B(bH, oM), B(bH, oG), B(bS, sOff), B(bO)}, 2, hp.GVH, 128);
                }
                if (doneSt < N) {
                    const uint32_t rem = (uint32_t) (N - doneSt);
                    const uint32_t sn = (snapN > doneSt) ? (uint32_t) (snapN - doneSt) : 0u;
                    GdnArgs ga{rem, (uint32_t) doneSt, 0xffffffffu, rem, 0, GV, 1.0f / sqrtf((float) hp.DS), sn};
                    groups("k_gdn", ga, {B(bCQ), B(bGB), B(bS, sOff), B(bO, (size_t) doneSt * GV * 4), B(bSnap, sOff)}, hp.DS / gcol, hp.GVH, 32);
                }
                prof("gdn");
                if (!(L.OUT.rot && gdnGrouped)) {
                    GPostArgs pa{(uint32_t) N, GIN_PAD, GC, DQ, hp.eps, 0, 0, 0};
                    groups("k_gdn_post_q8", pa, {B(bO), B(bP), B(L.small, L.oSN * 4), B(bXQ), B(bXSPf)}, N, 1, 256);
                    prof("gdn prep");
                } else {
                    GPostArgs pa{(uint32_t) N, GIN_PAD, GC, DQ, hp.eps, 1u, 0, 0};
                    groups("k_gdn_post", pa, {B(bO), B(bP), B(L.small, L.oSN * 4), B(bOh)}, hp.GVH, N, 32);
                    prof("gdn prep");
                    groups("k_quant_h_q8", QuantHQ8Args{(uint32_t) N, DQ, DQ, 0}, {B(bOh), B(bXQ), B(bXSPf)}, N, 1, 256);
                }
            } else {
                gemm_i8(pIN, B(bXQ), B(bXSPf), B(bP), N, AIN);
                prof("gemm in");
                attn_front(L, N, pos0, B(bP), AIN, B(bQG), bRope, false, /*prefillQ8=*/true);
                AttnArgs aa{(uint32_t) N, (uint32_t) pos0, AIN, 0};
                if (kv8) {
                    groups("k_attn_mpp8", aa, {B(bQG), B(bQGS), B(kvK[L.ai]), B(kvV[L.ai]), B(kvKs[L.ai]), B(kvVs[L.ai]), B(bP), B(bOh)},
                           (N + qt8 - 1) / qt8, hp.NKV, 256);
                } else {
                    groups("k_attn_mpp", aa, {B(bQG), B(kvK[L.ai]), B(kvV[L.ai]), B(bP), B(bOh)},
                           (N + qt - 1) / qt, hp.NKV, 256);
                }
                prof("attention");
                groups("k_quant_h_q8", QuantHQ8Args{(uint32_t) N, DQ, DQ, 0}, {B(bOh), B(bXQ), B(bXSPf)}, N, 1, 256);
            }
            const PMat pOUT = prepP(L.OUT, L.pOUT, L.attn ? DQ : GV, !profOn);
            if (ontheflyPrefill && profOn) prof("xhad");
            gemm_i8(pOUT, B(bXQ), B(bXSPf), B(bA), N, D);
            prof("gemm out");
            NormArgs nb{(uint32_t) N, hp.eps, 1, 0, D, 0, 0, 0};
            groups("k_resnorm_q8", nb, {B(bCur), B(bA), B(L.small, L.oN2 * 4), B(bXQ), B(bXSPf)}, N, 1, 256);
            prof("norm");
            const PMat pGU = prepP(L.GU, L.pGU, D, !profOn);
            if (ontheflyPrefill && profOn) prof("xhad");
            gemm_i8(pGU, B(bXQ), B(bXSPf), B(bH), N, 2 * FF, /*halfOut=*/true);
            prof("gemm gate/up");
            groups("k_act_q8", ActArgs{(uint32_t) N, 0, 0, 0}, {B(bH), B(bXQ), B(bXSPf)}, N, FF / DN_SLICE, 256);
            prof("act");
            const PMat pDN = prepP(L.DN, L.pDN, DN_SLICE, !profOn);
            if (ontheflyPrefill && profOn) prof("xhad");
            gemm_i8(pDN, B(bXQ), B(bXSPf), B(bA), N, D);
            prof("gemm down");
            if (il == 1 || (il & 7) == 7) flush(false);
        }
    } else {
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
                const size_t sOff = (size_t) L.gi * GV * hp.DS * 4;
                const int lim = (snapN > 0 && snapN < N) ? (snapN - 1) : N;
                const int nCh = (gdnChunk && lim >= 64) ? (lim / 32) : 0;
                const int doneSt = nCh * 32;
                if (nCh > 0) {
                    const size_t chB = ((size_t) nCh * hp.GVH * 32 * hp.DS * 2 + 255) & ~(size_t) 255;
                    const size_t oW = 0, oUt = chB, oKd = 2 * chB, oQd = 3 * chB, oM = 4 * chB;
                    const size_t oG = (oM + (size_t) nCh * hp.GVH * 32 * 32 * 2 + 255) & ~(size_t) 255;
                    GdnChunkArgs ca{(uint32_t) nCh, GV, 1.0f / sqrtf((float) hp.DS), 0};
                    groups("k_gdn_wy", ca, {B(bCQ), B(bGB), B(bH, oW), B(bH, oUt), B(bH, oKd), B(bH, oQd), B(bH, oM), B(bH, oG)}, nCh, hp.GVH, 128);
                    groups("k_gdn_scan", ca, {B(bH, oW), B(bH, oUt), B(bH, oKd), B(bH, oQd), B(bH, oM), B(bH, oG), B(bS, sOff), B(bO)}, 2, hp.GVH, 128);
                }
                if (doneSt < N) {
                    const uint32_t rem = (uint32_t) (N - doneSt);
                    const uint32_t sn = (snapN > doneSt) ? (uint32_t) (snapN - doneSt) : 0u;
                    GdnArgs ga{rem, (uint32_t) doneSt, 0xffffffffu, rem, 0, GV, 1.0f / sqrtf((float) hp.DS), sn};
                    groups("k_gdn", ga, {B(bCQ), B(bGB), B(bS, sOff), B(bO, (size_t) doneSt * GV * 4), B(bSnap, sOff)}, hp.DS / gcol, hp.GVH, 32);
                }
                prof("gdn");
                GPostArgs pa{(uint32_t) N, GIN, GC, DQ, hp.eps, L.OUT.rot && gdnGrouped ? 1u : 0u, 0, 0};
                groups("k_gdn_post", pa, {B(bO), B(bP), B(L.small, L.oSN * 4), B(bOh)}, hp.GVH, N, 32);
                prof("gdn prep");
            } else {
                gemm("k_gemm_hh_f", B(bXh), win, B(bP), N, AIN, D, D, AIN);
                prof("gemm in");
                attn_front(L, N, pos0, B(bP), AIN, B(bQG), bRope, false, /*prefillQ8=*/true);
                AttnArgs aa{(uint32_t) N, (uint32_t) pos0, AIN, 0};
                if (kv8) {
                    groups("k_attn_mpp8", aa, {B(bQG), B(bQGS), B(kvK[L.ai]), B(kvV[L.ai]), B(kvKs[L.ai]), B(kvVs[L.ai]), B(bP), B(bOh)},
                           (N + qt8 - 1) / qt8, hp.NKV, 256);
                } else {
                    groups("k_attn_mpp", aa, {B(bQG), B(kvK[L.ai]), B(kvV[L.ai]), B(bP), B(bOh)},
                           (N + qt - 1) / qt, hp.NKV, 256);
                }
                prof("attention");
            }
            rot(L.OUT, B(bOh), DQ, N);
            gemm("k_gemm_hh_f", B(bOh), B(wf, wfOUT), B(bA), N, D, DQ, DQ, D);
            prof("gemm out");
            NormArgs nb{(uint32_t) N, hp.eps, 1, 0, D, 0, 0, 0};
            groups("k_add_norm", nb, {B(bCur), B(bA), B(L.small, L.oN2 * 4), B(bXh), B(bDummy)}, N, 1, 32);
            rot(L.GU, B(bXh), D, N);
            prof("norm");
            gemm("k_gemm_hh_f", B(bXh), B(wf, wfGU), B(bH), N, 2 * FF, D, D, 2 * FF);
            prof("gemm gate/up");
            ActArgs ca{(uint32_t) N, 0, 0, 0};
            threads("k_act", ca, {B(bH), B(bAct)}, FF / 4, N);
            rot(L.DN, B(bAct), FF, N);
            prof("act");
            for (uint32_t k0 = 0; k0 < FF; k0 += DN_SLICE) {
                GemmSArgs sa{(uint32_t) N, D, FF, FF, D, k0, std::min((uint32_t) DN_SLICE, FF - k0), k0 > 0 ? 1u : 0u};
                groups("k_gemm_hh_f_s", sa, {B(bAct), B(wf, wfDN), B(bA)}, (D + 63) / 64, (N + 63) / 64, 128);
            }
            prof("gemm down");
            if (il == 1 || (il & 7) == 7) flush(false);
        }
    }

    // final norm: h (f32) for the MTP head and logits
    NormArgs nf{(uint32_t) N, hp.eps, 1, 1, D, 0, 0, 0};
    groups("d_resnorm", nf, {B(bCur), B(bA), B(bOutNorm), B(bXh), B(bHf), B(bXS)}, N, 1, 256);
    if (wantLogits) {
        rot(head, B(bXh, (size_t) (N - 1) * D * 2), D, 1);
        useMm8 = passMm8[1];
        mv(1, 0, head, B(bXh, (size_t) (N - 1) * D * 2), D, B(bLogits), hp.vocab);
    }
    prof("head");
    flush(true);

    if (hasMtp) {
        if (mtpEmbd != tokEmbd) embed_rows(mtpEmbd, toks, N, (float *) bEmbF.contents);
        const LayerW & M = layers[hp.nLayers];
        float * hin = (float *) bH.contents;
        if (pos0 > 0) memcpy(hin, hTail.data() + (size_t) curRow * D, D * 4);
        else memset(hin, 0, D * 4);
        if (N > 1) memcpy(hin + D, bHf.contents, (size_t) (N - 1) * D * 4);
        NormArgs ne{(uint32_t) N, hp.eps, 0, 0, 2 * D, 0, 0, 0};
        groups("d_resnorm", ne, {B(bEmbF), B(bDummy), B(M.small, M.oEN * 4), B(bXh), B(bDummy), B(bXS)}, N, 1, 256);
        par();
        groups("d_resnorm", ne, {B(bH), B(bDummy), B(M.small, M.oHN * 4), B(bXh, D * 2), B(bDummy), B(bXS)}, N, 1, 256);
        gemm("k_gemm_hh_f", B(bXh), B(M.ehH), B(bCur), N, D, 2 * D, 2 * D, D);
        NormArgs nn{(uint32_t) N, hp.eps, 0, 0, D, 0, 0, 0};
        groups("d_resnorm", nn, {B(bCur), B(bDummy), B(M.small, M.oN1 * 4), B(bOh), B(bDummy), B(bXS)}, N, 1, 256);
        gemm("k_gemm_hh_f", B(bOh), B(M.kvH), B(bP, (size_t) 2 * DQ * 4), N, 2 * DKV, D, D, AIN);
        attn_front(M, N, pos0, B(bP), AIN, B(bQG), bRope, true);
        flush(true);
        prof("mtp");
    }

    if (snapN > 0 && N - snapN <= HSLOTS - hp.NCONV)
        make_checkpoint(pos0 - fakePos + snapN, (const float *) bSnap.contents, (const float *) bHf.contents + (size_t) (snapN - 1) * D, nullptr);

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
void EngineImpl::resnorm_dec(int Bn, B cur, bool hasAdd, B add, B w, B outH, uint32_t ldo, B outF, bool emitXS) {
    NormArgs a{(uint32_t) Bn, hp.eps, hasAdd ? 1u : 0u, outF.buf ? 1u : 0u, ldo, emitXS ? 1u : 0u, 0, 0};
    groups("d_resnorm", a, {cur, add, w, outH, outF, B(bXS)}, Bn, 1, 256);
}

void EngineImpl::mv(int Bn, int mode, const Mat & W, B x, uint32_t ldx, B y, uint32_t ldy, uint32_t rFrom, uint32_t rCount, bool xsReady) {
    if (rCount == 0) rCount = W.rows - rFrom;
    MvArgs a{W.K, ldx, ldy, (uint32_t) Bn};
    bool didXS = xsReady;
    bool prevCanPar = false;
    for (const Seg & sg : W.segs) {
        const uint32_t lo = std::max(sg.row0, rFrom), hi = std::min(sg.row0 + sg.rows, rFrom + rCount);
        if (lo >= hi) continue;
        const uint32_t nr = hi - lo;
        const bool isTile = fmt_is_tiled(sg.fmt);
        const size_t segByteOff = isTile
            ? (size_t) ((lo - sg.row0) / m8t) * (size_t) m8t * fmt_row_bytes(sg.fmt, W.K)
            : (size_t) (lo - sg.row0) * fmt_row_bytes(sg.fmt, W.K);
        const B w(W.buf, sg.off + segByteOff);
        const bool canSplit = W.segs.size() == 1 && rFrom == 0 && rCount == W.rows && y.off == 0 && Bn <= BMAX;
        const bool split3 = canSplit && W.K == FF && W.rows == D;
        const bool split2 = canSplit && !split3 && skAttn && W.rows == D && (W.K == DQ || W.K == 2 * D);

        // Dedicated coalesced 4-SG SIMD mat-vec for Bn == 1 when !useMm8 (e.g. MTP drafter and --draft 0)
        if (Bn == 1 && mode == 0 && !useMm8 && (nr % 32 == 0) && ((lo - sg.row0) % m8t == 0)) {
            if (const char * k1 = mv1_kname(sg.fmt)) {
                if (split3 || split2) {
                    const uint32_t sk = split3 ? 3u : 2u;
                    MvArgs sa{W.K, ldx, ldy, 1u | (sk << 16)};
                    groups(k1, sa, {w, x, B(bDGU)}, nr / 32, sk, 128);
                    const uint32_t n4f = ldy / 4;
                    threads(split3 ? "d_reduce3" : "d_reduce2", ActArgs{n4f, n4f, 0, 0}, {B(bDGU), y}, n4f, 1);
                    prevCanPar = false;
                } else {
                    if (prevCanPar) par();
                    const B out(y.buf, y.off + (size_t) (lo - rFrom) * 4);
                    groups(k1, a, {w, x, out}, nr / 32, 1, 128);
                    prevCanPar = true;
                }
                continue;
            }
        }

        const bool canMm = useMm8 && mode == 0 && (isTile || (sg.fmt == F_H && Bn >= 3)) && (nr % m8t == 0) && ((lo - sg.row0) % m8t == 0);
        if (canMm) {
            const char * kn = mm_kname(sg.fmt, Bn);
            const size_t nth = mm_nthreads(sg.fmt, Bn);
            const bool needXS = sg.fmt == F_N4L || sg.fmt == F_Q4KT || sg.fmt == F_N5L;
            bool ranXsum = false;
            if (needXS && !didXS) {
                fc(Bn);
                threads("d_xsum", a, {x, B(bXS)}, W.K / 32, Bn);
                didXS = true;
                ranXsum = true;
            }
            if (split3 || split2) {
                const uint32_t sk = split3 ? 3u : 2u;
                MvArgs sa{W.K, ldx, ldy, (uint32_t) Bn | (sk << 16)};
                if (needXS) groups(kn, sa, {w, x, B(bDGU), B(bXS)}, nr / m8t, sk, nth);
                else groups(kn, sa, {w, x, B(bDGU)}, nr / m8t, sk, nth);
                const uint32_t n4f = (uint32_t) ((size_t) Bn * ldy / 4);
                threads(split3 ? "d_reduce3" : "d_reduce2", ActArgs{n4f, n4f, 0, 0}, {B(bDGU), y}, n4f, 1);
                prevCanPar = false;
            } else {
                if (prevCanPar && !ranXsum) par();
                const B out(y.buf, y.off + (size_t) (lo - rFrom) * 4);
                if (needXS) groups(kn, a, {w, x, out, B(bXS)}, nr / m8t, 1, nth);
                else groups(kn, a, {w, x, out}, nr / m8t, 1, nth);
                prevCanPar = true;
            }
            continue;
        }
        // Fallback d_mv (capped to 16-token chunks so local float acc[16] never spills)
        for (int b0 = 0; b0 < Bn; b0 += 16) {
            if (prevCanPar) par();
            const int nb = std::min(16, Bn - b0);
            MvArgs ma{W.K, ldx, ldy, (uint32_t) nb};
            const B xb(x.buf, x.off + (size_t) b0 * ldx * 2);
            const B yb(y.buf, y.off + ((size_t) b0 * ldy + (lo - rFrom)) * 4);
            fc(nb, mode, sg.fmt);
            groups("d_mv", ma, {w, xb, yb}, nr / mvr, 1, 32);
            prevCanPar = true;
        }
    }
}

void EngineImpl::dec_attention(const LayerW & L, int Bn, int pos0, B P, uint32_t ldp, B outH, uint32_t ldo) {
    attn_front(L, Bn, pos0, P, ldp, B(bDQG), bDRope, false);
    const int totalKeys = pos0 + Bn;
    const int rows = Bn * (hp.NH / hp.NKV), nTiles = (rows + AQ - 1) / AQ;
    const int qGroups = hp.NKV * nTiles;
    const int targetChunks = std::max(1, (64 + qGroups - 1) / qGroups);
    int ck = ((totalKeys + targetChunks - 1) / targetChunks + AC - 1) / AC * AC;
    ck = std::max(256, std::min(CHUNK_KEYS, ck));
    const int nChunks = std::min(partChunks, std::max(1, (totalKeys + ck - 1) / ck));
    if (nChunks * ck < totalKeys) ck = ((totalKeys + nChunks - 1) / nChunks + AC - 1) / AC * AC;
    DAttnArgs a{(uint32_t) pos0, (uint32_t) nChunks, (uint32_t) ck, ldp, ldo, 0, 0, 0};
    fc(Bn);
    if (kv8) {
        groups("d_attn_chunk8", a, {B(bDQG), B(kvK[L.ai]), B(kvV[L.ai]), B(kvKs[L.ai]), B(kvVs[L.ai]), B(bPart), P, outH}, nChunks, qGroups, 32 * ANSG);
    } else {
        groups("d_attn_chunk", a, {B(bDQG), B(kvK[L.ai]), B(kvV[L.ai]), B(bPart), P, outH}, nChunks, qGroups, 32 * ANSG);
    }
    if (nChunks > 1) {
        fc(Bn);
        groups("d_attn_merge", a, {B(bPart), P, outH}, hp.NH, Bn, 32);
    }
}

void EngineImpl::dec_ffn(const LayerW & L, int Bn, B cur, bool hasAdd, B add) {
    resnorm_dec(Bn, cur, hasAdd, add, B(L.small, L.oN2 * 4), B(bDXh), LDX, B(nil), /*emitXS=*/!L.GU.rot);
    rot(L.GU, B(bDXh), LDX, Bn);
    mv(Bn, 0, L.GU, B(bDXh), LDX, B(bDGU), 2 * FF, 0, 0, /*xsReady=*/!L.GU.rot);
    groups("d_swiglu_xs", ActArgs{(uint32_t) Bn, 0, 0, 0}, {B(bDGU), B(bDAct), B(bXS)}, FF / 128, Bn, 32);
    rot(L.DN, B(bDAct), FF, Bn);
    mv(Bn, 0, L.DN, B(bDAct), FF, B(bDA), D, 0, 0, /*xsReady=*/!L.DN.rot);
}

void EngineImpl::run_pass(const int32_t * toks, int Bn, int pos, int nTrue) {
    ensure_kv(pos + Bn);
    profT = now_s();
    useMm8 = passMm8[Bn];
    embed_rows(tokEmbd, toks, Bn, (float *) bDCur.contents);
    fill_rope(bDRope, pos, Bn, toks);
    const int R = pos - gdnPos;
    if (R < 0 || R + Bn > HSLOTS) throw std::runtime_error("engine: internal error (replay window)");

    for (int il = 0; il < hp.nLayers; ++il) {
        const LayerW & L = layers[il];
        resnorm_dec(Bn, B(bDCur), il > 0, B(bDA), B(L.small, L.oN1 * 4), B(bDXh), LDX, B(nil), /*emitXS=*/!L.IN.rot);
        rot(L.IN, B(bDXh), LDX, Bn);
        if (!L.attn) {
            mv(Bn, 0, L.IN, B(bDXh), LDX, B(bDP), GIN_PAD, 0, 0, /*xsReady=*/!L.IN.rot);
            const size_t ro = (size_t) L.gi * HSLOTS * GC * 4, go = (size_t) L.gi * HSLOTS * 2 * hp.GVH * 4;
            gdn_front(L, Bn, pos, B(bDP), GIN_PAD, B(bCQr, ro), B(bGBr, go), (uint32_t) pos, HSLOTS - 1);
            GdnArgs ga{(uint32_t) (R + Bn), (uint32_t) gdnPos, HSLOTS - 1, (uint32_t) (R + nTrue), (uint32_t) R, GV,
                       1.0f / sqrtf((float) hp.DS), 0};
            groups("k_gdn", ga, {B(bCQr, ro), B(bGBr, go), B(bS, (size_t) L.gi * GV * hp.DS * 4), B(bDO), B(bSnap, (size_t) L.gi * GV * hp.DS * 4)}, hp.DS / gcol, hp.GVH, 32);
            GPostArgs pa{(uint32_t) Bn, GIN_PAD, GC, LDX, hp.eps, L.OUT.rot && gdnGrouped ? 1u : 0u, 0, 0};
            groups("k_gdn_post", pa, {B(bDO), B(bDP), B(L.small, L.oSN * 4), B(bDXh)}, hp.GVH, Bn, 32);
            rot(L.OUT, B(bDXh), LDX, Bn);
            mv(Bn, 0, L.OUT, B(bDXh), LDX, B(bDA), D);
        } else {
            mv(Bn, 0, L.IN, B(bDXh), LDX, B(bDP), AIN, 0, 0, /*xsReady=*/!L.IN.rot);
            dec_attention(L, Bn, pos, B(bDP), AIN, B(bDXh), LDX);
            rot(L.OUT, B(bDXh), LDX, Bn);
            mv(Bn, 0, L.OUT, B(bDXh), LDX, B(bDA), D);
        }
        dec_ffn(L, Bn, B(bDCur), true, B(bDA));
        if (profOn) prof(L.attn ? "attn layer" : "gdn layer");
        else if (commitEvery > 0 && ((il + 1) % commitEvery == 0) && il + 1 < hp.nLayers) flush(false);
    }
    resnorm_dec(Bn, B(bDCur), true, B(bDA), B(bOutNorm), B(bDXh), LDX, B(bDH), /*emitXS=*/!head.rot);
    rot(head, B(bDXh), LDX, Bn);
    mv(Bn, 0, head, B(bDXh), LDX, B(bLogits), hp.vocab, 0, 0, /*xsReady=*/!head.rot);
    flush(true);
    prof("head");

    gdnPos = pos + nTrue;
    memcpy(hTail.data(), bDH.contents, (size_t) Bn * D * 4);
    passPos = pos; passN = Bn; curRow = nTrue - 1;
    for (int i = 0; i < Bn; ++i) passTok[i] = toks[i];
}

int32_t EngineImpl::mtp_run(const float * h, const int32_t * toks, int n, int pos0, bool full) {
    const LayerW & M = layers[hp.nLayers];
    ensure_kv(pos0 + n);
    useMm8 = passMm8[n];
    embed_rows(mtpEmbd, toks, n, (float *) bMEmb.contents);
    memcpy(bMHin.contents, h, (size_t) n * D * 4);
    fill_rope(bDRope, pos0, n, toks);
    resnorm_dec(n, B(bMEmb), false, B(nil), B(M.small, M.oEN * 4), B(bDXh), LDX, B(nil), false);
    par();
    resnorm_dec(n, B(bMHin), false, B(nil), B(M.small, M.oHN * 4), B(bDXh, D * 2), LDX, B(nil), false);
    mv(n, 0, M.EH, B(bDXh), LDX, B(bMCur), D);
    resnorm_dec(n, B(bMCur), false, B(nil), B(M.small, M.oN1 * 4), B(bDXh), LDX, B(nil), /*emitXS=*/true);
    if (n > 1 || !full) {
        mv(n, 0, M.IN, B(bDXh), LDX, B(bDP, (size_t) 2 * DQ * 4), AIN, 2 * DQ, 2 * DKV, /*xsReady=*/true);
        attn_front(M, n, pos0, B(bDP), AIN, B(bDQG), bDRope, true);
    }
    if (!full) { flush(true); return -1; }
    useMm8 = false;
    const int r = n - 1;
    const B cur(bMCur, (size_t) r * D * 4), xh(bDXh, (size_t) r * LDX * 2), P(bDP, (size_t) r * AIN * 4);
    mv(1, 0, M.IN, xh, LDX, P, AIN);
    {
        APrepArgs a{1, (uint32_t) (pos0 + r), AIN, 0, 1.0f / sqrtf((float) hp.DH), hp.eps, 0, 0};
        if (kv8) {
            groups("k_attn_prep8", a, {P, B(M.small, M.oQN * 4), B(M.small, M.oKN * 4), B(bDRope, (size_t) r * 64 * 4), B(bDQG),
                                       B(kvK[M.ai]), B(kvV[M.ai]), B(kvKs[M.ai]), B(kvVs[M.ai]), B(bQGS)}, hp.NH + 2 * hp.NKV, 1, 32);
        } else {
            groups("k_attn_prep", a, {P, B(M.small, M.oQN * 4), B(M.small, M.oKN * 4), B(bDRope, (size_t) r * 64 * 4), B(bDQG),
                                      B(kvK[M.ai]), B(kvV[M.ai])}, hp.NH + 2 * hp.NKV, 1, 32);
        }
        const int totalKeys = pos0 + r + 1;
        const int targetChunks = std::max(1, (64 + hp.NKV - 1) / hp.NKV);
        int ck = ((totalKeys + targetChunks - 1) / targetChunks + AC - 1) / AC * AC;
        ck = std::max(256, std::min(CHUNK_KEYS, ck));
        const int nChunks = std::min(partChunks, std::max(1, (totalKeys + ck - 1) / ck));
        if (nChunks * ck < totalKeys) ck = ((totalKeys + nChunks - 1) / nChunks + AC - 1) / AC * AC;
        DAttnArgs da{(uint32_t) (pos0 + r), (uint32_t) nChunks, (uint32_t) ck, AIN, LDX, 0, 0, 0};
        fc(1);
        if (kv8) {
            groups("d_attn_chunk8", da, {B(bDQG), B(kvK[M.ai]), B(kvV[M.ai]), B(kvKs[M.ai]), B(kvVs[M.ai]), B(bPart), P, xh}, nChunks, hp.NKV, 32 * ANSG);
        } else {
            groups("d_attn_chunk", da, {B(bDQG), B(kvK[M.ai]), B(kvV[M.ai]), B(bPart), P, xh}, nChunks, hp.NKV, 32 * ANSG);
        }
        if (nChunks > 1) {
            fc(1);
            groups("d_attn_merge", da, {B(bPart), P, xh}, hp.NH, 1, 32);
        }
    }
    mv(1, 0, M.OUT, xh, LDX, B(bDA), D);
    dec_ffn(M, 1, cur, true, B(bDA));
    resnorm_dec(1, cur, true, B(bDA), B(M.small, M.oHeadN * 4), B(bDXh), LDX, B(bMH), /*emitXS=*/!headDraft.rot);
    rot(headDraft, B(bDXh), LDX, 1);
    mv(1, 0, headDraft, B(bDXh), LDX, B(bDraft), hp.vocab, 0, 0, /*xsReady=*/!headDraft.rot);
    const uint32_t nGrp = 64;
    groups("k_argmax_part", ArgmaxArgs{(uint32_t) hp.vocab, nGrp, 0, 0}, {B(bDraft), B(bArgIdx), B(bArgMax), B(bArgSum)}, nGrp, 1, 256);
    flush(true);

    const int32_t * gi = (const int32_t *) bArgIdx.contents;
    const float * gm = (const float *) bArgMax.contents;
    const float * gs = (const float *) bArgSum.contents;
    float mx = -INFINITY; int best = 0;
    for (uint32_t g = 0; g < nGrp; ++g) if (gm[g] > mx) { mx = gm[g]; best = gi[g]; }
    float z = 0.0f;
    for (uint32_t g = 0; g < nGrp; ++g) z += gs[g] * expf(gm[g] - mx);
    draftProb = z > 0.0f ? (1.0f / z) : 0.0f;
    return best;
}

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
    // Multi-session stash: check if a stashed session shares a strictly longer prefix than active seq
    if (!stash.empty()) {
        size_t bestIdx = SIZE_MAX, bestCommon = common;
        for (size_t i = 0; i < stash.size(); ++i) {
            size_t c = 0;
            while (c < stash[i].seq.size() && c < tokens.size() && stash[i].seq[c] == tokens[c]) ++c;
            if (c > bestCommon) { bestCommon = c; bestIdx = i; }
        }
        if (bestIdx != SIZE_MAX) {
            restore_stashed(bestIdx);
            common = bestCommon;
        }
    }
    ensure_kv((int) tokens.size() + 1024);
    tm = EngineTimings{};
    if (common == tokens.size() && restore_checkpoint((int) common, true)) {
        tm.prompt_cached = (int) common;
        tm.prompt_ms = (now_s() - t0) * 1e3;
        return true;
    }
    const size_t keep = std::min(common, tokens.size() - 1);
    if (keep < seq.size()) {
        const double tr = now_s();
        const size_t had = seq.size();
        // more than half would be lost: set a copy aside, then keep what the snapshots allow of the common part
        if (common * 2 < seq.size()) stash_current(/*keepActive=*/true);
        if (keep == 0 || !restore_checkpoint((int) keep)) reset_active();
        if (opt.verbose) fprintf(stderr, "engine: rollback %zu -> %zu tokens (common prefix %zu) in %.1f ms\n",
                                 had, seq.size(), common, (now_s() - tr) * 1e3);
    } else {
        settle();
    }
    const size_t start = seq.size();
    const int total = (int) (tokens.size() - start);
    tm.prompt_cached = (int) start;
    int done = 0;
    bool afterBatch = false;
    while (done < total) {
        const int left = total - done;
        const bool viaDecode = (fastPrefill || ontheflyPrefill) ? (left <= BMAX) : (left <= 3 * BMAX);
        const int n = viaDecode ? std::min(BMAX, left) : std::min(NB_, left);
        const bool last = done + n == total;
        const double tb = now_s();
        const int pos = (int) seq.size();
        if (viaDecode) {
            // a snapshot where the passes start: the next turn rewrites the last tokens of this prompt, and a batch
            // that was not the last one has left none near the end
            if ((done == 0 || afterBatch) && pos > 0 && (ckpts.empty() || ckpts.back().pos != pos)) save_checkpoint(false);
            mtp_catch_up(tokens.data() + start + done, false);
            run_pass(tokens.data() + start + done, n, pos, n);
        } else {
            const int TAIL = 8;
            forward_batch(tokens.data() + start + done, n, pos, last, last && n > TAIL ? n - TAIL : 0);
        }
        seq_push(tokens.data() + start + done, n);
        afterBatch = !viaDecode;
        if (viaDecode) mtp_catch_up(nullptr, false);
        done += n;
        prof_report(viaDecode ? "decode (prompt tail)" : "prefill batch", n);
        const double tc = now_s();
        const int ckptStep = ((int) seq.size() < 16384) ? 2048 : 8192;
        if (last) save_checkpoint(true);
        else if (!viaDecode && (ckpts.empty() || (int) seq.size() - ckpts.back().pos >= ckptStep)) save_checkpoint(false);
        if (opt.verbose) fprintf(stderr, "engine: %s %d tokens in %.1f ms, checkpoint %.1f ms\n", viaDecode ? "decoded" : "batch of", n,
                                 (tc - tb) * 1e3, (now_s() - tc) * 1e3);
        tm.prompt_tokens = done;
        tm.prompt_ms = (now_s() - t0) * 1e3;
        if (!last && progress && !progress(done, total)) return false;
    }
    ng_advance();
    tm.prompt_ms = (now_s() - t0) * 1e3;
    return true;
    }
}

void EngineImpl::append(int32_t token) {
    if ((int) seq.size() >= opt.max_ctx) throw std::runtime_error("engine: context is full");
    if (token < 0 || token >= hp.vocab) throw std::runtime_error("engine: append() takes vocabulary tokens only");
    touch_use();
    ng_advance();
    const int pos = (int) seq.size();
    if (statOn && pos == passPos + curRow + 1 && curRow + 1 < passN && passTok[curRow + 1] != token)
        fprintf(stderr, "[draft] row %d p=%.3f rejected\n", curRow + 1, passProb[curRow + 1]);
    if (pos == passPos + curRow + 1 && curRow + 1 < passN && passTok[curRow + 1] == token) {
        ++curRow;
        ++curPassAcc;
        ++statAccepted;
        if (curRow < BMAX) ++statAc[curRow];
        if (statOn) fprintf(stderr, "[draft] row %d p=%.3f accepted\n", curRow, passProb[curRow]);
        seq_push(&token, 1);
        return;
    }
    lastPassAcc = curPassAcc;
    curPassAcc = 0;
    @autoreleasepool {
        int32_t toks[BMAX];
        toks[0] = token;
        int n = 1;
        const int room = std::min(opt.max_ctx - pos, BMAX);
        // Untiled d_mv files pay linear per-token cost past 4 tokens; cap MTP at 3 unless pass 8 is near-flat.
        const int effDraft = (passCost[8] > passCost[4] * 1.10f) ? std::min(opt.draft, 3) : opt.draft;
        const int nDraft = hasMtp ? std::max(0, std::min(effDraft, room - 1)) : 0;

        int32_t tail[32];
        int tailLen = 0;
        const int tStart = std::max(0, pos - 31);
        for (int i = tStart; i < pos; ++i) tail[tailLen++] = seq[i];
        tail[tailLen++] = token;
        int matchLen = 0;
        const int matchPos = (lookupOn && opt.draft > 0) ? ng_lookup(tail, tailLen, pos, &matchLen) : -1;

        // Zero-MTP-head burst when actively copying long verbatim code spans from context
        bool bursted = false;
        if (lookupOn && opt.draft > 0 && matchPos >= 0 && matchLen >= 16 && lastPassAcc >= 6 && matchPos + 4 < pos) {
            // collect the copy first: with fewer than three tokens of it the draft block drafts as usual
            int32_t bt[BMAX];
            float bp[BMAX];
            int nb = 1;
            float pJoint = 1.0f;
            for (int k = 0; nb < room && matchPos + 1 + k < pos; ++k) {
                const int32_t ct = seq[matchPos + 1 + k];
                if (ct < 0 || ct >= hp.vocab) break;
                pJoint *= 0.93f;
                const float marg = (passCost[nb + 1] - passCost[nb]) / std::max(10.0f, passCost[1]);
                if (nb >= 4 && pJoint < marg) break;
                bp[nb] = pJoint;
                bt[nb++] = ct;
            }
            bursted = nb >= 4;
            if (bursted) {
                if (hasMtp) mtp_catch_up(&token, false);   // keep MTP KV cache synchronized cheaply (~0.3 ms)
                for (; n < nb; ++n) { passProb[n] = bp[n]; ++statDr[n]; toks[n] = bt[n]; }
            }
        }
        if (!bursted) {
            int32_t d = mtp_catch_up(&token, nDraft > 0);
            float joint = 1.0f;
            while (nDraft > 0 && d >= 0) {
                passProb[n] = draftProb;
                if (n < BMAX) ++statDr[n];
                toks[n++] = d;
                joint *= draftProb * (n > 2 ? 0.92f : 1.0f);
                if (n > nDraft || n >= room) break;
                const float marg = ((passCost[n + 1] - passCost[n]) + mtpCost) / std::max(10.0f, passCost[1]);
                if (joint < std::max(draftMin, marg)) break;
                d = mtp_run((const float *) bMH.contents, &toks[n - 1], 1, pos + n - 1, true);
            }
            // Extend high-confidence MTP chains (or root matches) using context 4-grams while cost-effective
            if (lookupOn && opt.draft > 0 && n < room) {
                int32_t cTail[32];
                int cLen = 0;
                const int ctxNeed = std::min(pos, 32 - n);
                for (int i = pos - ctxNeed; i < pos; ++i) cTail[cLen++] = seq[i];
                for (int i = 0; i < n; ++i) cTail[cLen++] = toks[i];
                int cMatchLen = 0;
                const int cPos = ng_lookup(cTail, cLen, pos, &cMatchLen);
                const int minReq = (n > 1 && joint >= 0.25f) ? 6 : 10;
                if (cPos >= 0 && cMatchLen >= minReq) {
                    const int maxN = cMatchLen >= 12 ? room : std::min(room, 8);
                    float pExt = (n > 1) ? joint : 0.85f;
                    const float pStep = cMatchLen >= 12 ? 0.92f : 0.82f;
                    for (int k = 0; n < maxN && cPos + 1 + k < pos; ++k) {
                        const int32_t ct = seq[cPos + 1 + k];
                        if (ct < 0 || ct >= hp.vocab) break;
                        pExt *= pStep;
                        const float marg = (passCost[n + 1] - passCost[n]) / std::max(10.0f, passCost[1]);
                        if (pExt < std::max(0.08f, marg)) break;
                        passProb[n] = pExt;
                        if (n < BMAX) ++statDr[n];
                        toks[n++] = ct;
                    }
                }
            }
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
    if (getenv("QW_GCOL")) {
        gcol = atoi(getenv("QW_GCOL"));
        if (gcol <= 0 || gcol > 128 || (128 % gcol) != 0 || (gcol % 4) != 0)
            throw std::runtime_error("engine: QW_GCOL must be a multiple of 4 dividing 128");
    }
    if (getenv("QW_MVR")) mvr = atoi(getenv("QW_MVR"));
    if (getenv("QW_FAKEPOS")) fakePos = atoi(getenv("QW_FAKEPOS"));
    if (getenv("QW_TILED")) tiled = atoi(getenv("QW_TILED")) != 0;
    if (getenv("QW_MM8")) mm8Force = atoi(getenv("QW_MM8"));
    if (getenv("QW_DRAFT_Q8")) draft4 = atoi(getenv("QW_DRAFT_Q8")) == 0;
    if (getenv("QW_LOOKUP")) lookupOn = atoi(getenv("QW_LOOKUP")) != 0;
    if (getenv("QW_SERIAL")) useSerial = atoi(getenv("QW_SERIAL")) != 0;
    if (getenv("QW_SK_ATTN")) skAttn = atoi(getenv("QW_SK_ATTN")) != 0;
    if (getenv("QW_GDN_CHUNK")) gdnChunk = atoi(getenv("QW_GDN_CHUNK")) != 0;
    if (getenv("QW_COMMIT")) commitEvery = atoi(getenv("QW_COMMIT"));
    if (getenv("QW_SESSIONS")) opt.kv_sessions = atoi(getenv("QW_SESSIONS"));
    kv8 = opt.kv8 || (getenv("QW_KV8") && atoi(getenv("QW_KV8")) != 0);
    gen8 = opt.gen8 || (getenv("QW_GEN8") && atoi(getenv("QW_GEN8")) != 0);
    const bool precise = opt.precise || (getenv("QW_PRECISE") && atoi(getenv("QW_PRECISE")) != 0);
    const uint64_t physMem = [NSProcessInfo processInfo].physicalMemory;
    const bool lowMem = opt.low_mem || getenv("QW_LOW_MEM") || physMem < (80ull << 30);
    fastPrefill = !lowMem && !precise;
    ontheflyPrefill = lowMem && !precise;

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
    bDummy = new_buf(65536, true);
    force8 = getenv("QW_FORCE_Q8") != nullptr;
    if (!opt.mtp_model.empty()) mtpFile = std::make_unique<GGUF>(opt.mtp_model);
    load_hparams(gguf);
    if (!rotNames.empty() && ontheflyPrefill) ontheflyPrefill = false; // Hadamard-folded models use FP16 in --low-mem
    build_library();
    load_weights(gguf);
    alloc_state();

    // Parallel pipeline compilation & bucket cost calibration
    {
        const double t0 = now_s();
        const bool p = profOn;
        profOn = false;
        const size_t mmBytes = fmtBytes[F_Q8T] + fmtBytes[F_N4L] + fmtBytes[F_Q4KT] + fmtBytes[F_N4TL] + fmtBytes[F_Q5KT] + fmtBytes[F_Q6KT] + fmtBytes[F_N5L] + fmtBytes[F_Q8ST] + fmtBytes[F_H];
        const bool tryMm8 = mmBytes > 0 && mm8Force != 0;

        struct PipeSpec { const char * name; int b, mode, fmt; };
        std::vector<PipeSpec> specs = {
            {"d_resnorm", -1, 0, 0}, {"d_swiglu_xs", -1, 0, 0}, {"d_reduce2", -1, 0, 0}, {"d_reduce3", -1, 0, 0},
            {"k_gdn_gates", -1, 0, 0}, {"k_gdn_prep", -1, 0, 0}, {"k_hist_store", -1, 0, 0},
            {"k_gdn", -1, 0, 0}, {"k_gdn_wy", -1, 0, 0}, {"k_gdn_scan", -1, 0, 0}, {"k_gdn_post", -1, 0, 0},
            {kv8 ? "k_attn_prep8" : "k_attn_prep", -1, 0, 0},
            {kv8 ? "k_attn_mpp8" : "k_attn_mpp", -1, 0, 0},
            {"k_gemm_hh_f", -1, 0, 0}, {"k_argmax_part", -1, 0, 0},
        };
        if (!rotNames.empty()) specs.push_back({"k_hadamard", -1, 0, 0});
        if (fastPrefill || ontheflyPrefill) {
            specs.push_back({"k_gemm_i8", -1, 0, 0});
            specs.push_back({"k_gemm_i8_64", -1, 0, 0});
            specs.push_back({"k_gemm_i8_32", -1, 0, 0});
            specs.push_back({"k_gemm_i8_h", -1, 0, 0});
            specs.push_back({"k_gemm_i8_h64", -1, 0, 0});
            specs.push_back({"k_gemm_i8_h32", -1, 0, 0});
            specs.push_back({"k_resnorm_q8", -1, 0, 0});
            specs.push_back({"k_quant_h_q8", -1, 0, 0});
            specs.push_back({"k_gdn_post_q8", -1, 0, 0});
            specs.push_back({"k_act_q8", -1, 0, 0});
            for (int f = 0; f < F_COUNT; ++f)
                if (fmtBytes[f]) specs.push_back({"k_xhad", 0, 0, f});
        } else {
            specs.push_back({"k_add_norm", -1, 0, 0});
            specs.push_back({"k_act", -1, 0, 0});
            specs.push_back({"k_gemm_hh_f_s", -1, 0, 0});
        }
        if (fmtBytes[F_Q8T])  specs.push_back({"d_mv1_q8t", -1, 0, 0});
        if (fmtBytes[F_N4L])  specs.push_back({"d_mv1_n4l", -1, 0, 0});
        if (fmtBytes[F_Q4KT]) specs.push_back({"d_mv1_q4kt", -1, 0, 0});
        if (fmtBytes[F_N4TL]) specs.push_back({"d_mv1_n4tl", -1, 0, 0});
        if (fmtBytes[F_Q5KT]) specs.push_back({"d_mv1_q5kt", -1, 0, 0});
        if (fmtBytes[F_Q6KT]) specs.push_back({"d_mv1_q6kt", -1, 0, 0});
        if (tryMm8) {
            auto add4 = [&](const char * a, const char * b, const char * c, const char * d) {
                specs.push_back({a, -1, 0, 0}); specs.push_back({b, -1, 0, 0});
                specs.push_back({c, -1, 0, 0}); specs.push_back({d, -1, 0, 0});
            };
            if (fmtBytes[F_Q8T])  add4("d_mm8_8", "d_mm8_16", "d_mm8_24", "d_mm8_32");
            if (fmtBytes[F_N4L])  add4("d_mm4_8", "d_mm4_16", "d_mm4_24", "d_mm4_32");
            if (fmtBytes[F_Q4KT]) add4("d_mm4k_8", "d_mm4k_16", "d_mm4k_24", "d_mm4k_32");
            if (fmtBytes[F_N4TL]) add4("d_mm_n4t_8", "d_mm_n4t_16", "d_mm_n4t_24", "d_mm_n4t_32");
            if (fmtBytes[F_Q5KT]) add4("d_mm_q5k_8", "d_mm_q5k_16", "d_mm_q5k_24", "d_mm_q5k_32");
            if (fmtBytes[F_Q6KT]) add4("d_mm_q6k_8", "d_mm_q6k_16", "d_mm_q6k_24", "d_mm_q6k_32");
            if (fmtBytes[F_N5L])  add4("d_mm_n5_8", "d_mm_n5_16", "d_mm_n5_24", "d_mm_n5_32");
            if (fmtBytes[F_Q8ST]) add4("d_mm8s_8", "d_mm8s_16", "d_mm8s_24", "d_mm8s_32");
            if (fmtBytes[F_H])    add4("d_mmh_8", "d_mmh_16", "d_mmh_24", "d_mmh_32");
        }
        for (int n = 1; n <= BMAX; ++n) {
            specs.push_back({kv8 ? "d_attn_chunk8" : "d_attn_chunk", n, 0, 0});
            specs.push_back({"d_attn_merge", n, 0, 0});
            if (tryMm8 && (fmtBytes[F_N4L] || fmtBytes[F_Q4KT] || fmtBytes[F_N5L])) specs.push_back({"d_xsum", n, 0, 0});
            if (n <= 16) {
                for (int f = 0; f < F_COUNT; ++f)
                    if (fmtBytes[f] && (!tryMm8 || !fmt_is_tiled(f) || n <= 2))
                        specs.push_back({"d_mv", n, 0, f});
            }
        }
        std::vector<id<MTLComputePipelineState>> built(specs.size());
        std::vector<std::string> errs(specs.size());
        const PipeSpec * spData = specs.data();
        id<MTLComputePipelineState> __strong * builtData = built.data();
        std::string * errData = errs.data();
        id<MTLDevice> devLocal = dev;
        id<MTLLibrary> libLocal = lib;
        dispatch_apply(specs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            @autoreleasepool {
                const PipeSpec s = spData[idx];
                NSError * err = nil;
                id<MTLFunction> fn;
                if (s.b >= 0) {
                    MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
                    const uint32_t vals[3] = {(uint32_t) s.b, (uint32_t) s.mode, (uint32_t) s.fmt};
                    for (int i = 0; i < 3; ++i) [cv setConstantValue:&vals[i] type:MTLDataTypeUInt atIndex:i];
                    fn = [libLocal newFunctionWithName:[NSString stringWithUTF8String:s.name] constantValues:cv error:&err];
                } else {
                    fn = [libLocal newFunctionWithName:[NSString stringWithUTF8String:s.name]];
                }
                if (!fn) { errData[idx] = std::string("engine: missing kernel ") + s.name; return; }
                id<MTLComputePipelineState> ps = [devLocal newComputePipelineStateWithFunction:fn error:&err];
                if (!ps) { errData[idx] = std::string("engine: pipeline ") + s.name + ": " + (err ? err.localizedDescription.UTF8String : "error"); return; }
                builtData[idx] = ps;
            }
        });
        for (const std::string & e : errs) if (!e.empty()) throw std::runtime_error(e);
        for (size_t idx = 0; idx < specs.size(); ++idx) {
            char key[96];
            snprintf(key, sizeof key, "%s/%d/%d/%d", specs[idx].name, specs[idx].b, specs[idx].mode, specs[idx].fmt);
            pipes[key] = built[idx];
        }

        const int wPos = std::min(128, std::max(32, opt.max_ctx - BMAX - 8));
        std::vector<int32_t> warm((size_t) wPos + BMAX + 8);
        for (size_t i = 0; i < warm.size(); ++i) warm[i] = (int32_t) (1000 + (37 * i) % 30000);
        set_prompt(std::vector<int32_t>(warm.begin(), warm.begin() + wPos), nullptr);

        auto time_pass = [&](int n, bool mm) {
            passMm8[n] = mm;
            double best = 1e9;
            for (int r = 0; r < 2; ++r) {
                gdnPos = wPos;
                const double t1 = now_s();
                run_pass(warm.data() + wPos, n, wPos, 0);
                best = std::min(best, now_s() - t1);
            }
            return (float) (best * 1e3);
        };
        const int at[] = {1, 2, 4, 8, 9, 16, 17, 24, 25, BMAX};
        float cMv[BMAX + 1] = {}, cMm[BMAX + 1] = {};
        for (size_t k = 0; k < sizeof at / sizeof *at; ++k) {
            const int n = at[k];
            const bool skipMv = tryMm8 && n > 2 && cMm[2] <= cMv[2] * 1.15f;
            cMv[n] = skipMv ? 1e9f : time_pass(n, false);
            cMm[n] = tryMm8 ? time_pass(n, true) : cMv[n];
            if (k == 0) continue;
            for (int m = at[k - 1] + 1; m < n; ++m) {
                const float f = (float) (m - at[k - 1]) / (float) (n - at[k - 1]);
                cMv[m] = cMv[at[k - 1]] + f * (cMv[n] - cMv[at[k - 1]]);
                cMm[m] = cMm[at[k - 1]] + f * (cMm[n] - cMm[at[k - 1]]);
            }
        }
        for (int n = 1; n <= BMAX; ++n) {
            passMm8[n] = tryMm8 && (cMm[n] < cMv[n] || mm8Force > 0);
            passCost[n] = passMm8[n] ? cMm[n] : cMv[n];
            if (n > 1) passCost[n] = std::max(passCost[n], passCost[n - 1]);
        }
        if (hasMtp) {
            // Measure actual 1-step MTP draft latency
            double bestM = 1e9;
            for (int r = 0; r < 3; ++r) {
                const double t1 = now_s();
                mtp_run(hTail.data(), &warm[wPos], 1, wPos, true);
                bestM = std::min(bestM, now_s() - t1);
            }
            mtpCost = (float) (bestM * 1e3);
            if (opt.draft > 0 && !getenv("QW_DRAFT_MIN")) {
                const float extra = std::max(0.0f, (passCost[4] - passCost[1]) / 3.0f);
                draftMin = std::max(0.10f, std::min(0.85f, (extra + mtpCost) / std::max(10.0f, passCost[1])));
            }
        }
        if (opt.verbose) {
            fprintf(stderr, "engine: pass 1/2/4/8/16/%d (ms): %.1f%s / %.1f%s / %.1f%s / %.1f%s / %.1f%s / %.1f%s; mtp %.1f ms -> draft threshold %.2f\n",
                    BMAX, passCost[1], passMm8[1] ? "*" : "", passCost[2], passMm8[2] ? "*" : "",
                    passCost[4], passMm8[4] ? "*" : "", passCost[8], passMm8[8] ? "*" : "",
                    passCost[16], passMm8[16] ? "*" : "", passCost[BMAX], passMm8[BMAX] ? "*" : "", mtpCost, draftMin);
            fprintf(stderr, "engine: warm-up %.2fs\n", now_s() - t0);
        }
        reset();
        statPasses = statDrafted = statAccepted = 0;
        for (int i = 0; i < BMAX; ++i) statDr[i] = statAc[i] = 0;
        profOn = p;
    }
    touch_use();
    if (rset) {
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
