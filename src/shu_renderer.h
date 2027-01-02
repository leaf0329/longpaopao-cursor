#pragma once

#include "math3d.h"
#include "shu_pose.h"
#include "simd8.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <mutex>
#include <thread>
#include <vector>

namespace shu {

struct RenderOpts {
    BeanId bean          = BeanId::Shu; // Active character (Shu / Nian / Dusk / Ling Bean)
    int   width          = 200;    // Output buffer width (physical px)
    int   height         = 200;    // Output buffer height (physical px)
    float scale          = 1.0f;   // Character scale multiplier
    float cameraElevDeg  = 20.0f;  // Orthographic camera elevation angle (deg)
    float masterAlpha    = 1.0f;   // Overall alpha (for adjustable translucent fade)
    float subpixelX      = 0.0f;   // Fractional [-0.5, +0.5] subpixel X offset for silky slow glide
    float subpixelY      = 0.0f;   // Fractional [-0.5, +0.5] subpixel Y offset for silky slow glide
    float bodyReuseTolPx = 0.0f;   // Reuse the last raymarched body while nothing moved more than this (0 = off)
    uint64_t surfaceGen  = 0;      // Monotonic DIB generation for zero-cost unchanged-frame output reuse (0 = disabled)
    bool  stickerBorder  = true;   // Warm off-white Cat-Cursor style sticker halo (#F6F6F3)
    bool  groundShadow   = true;   // Soft contact drop shadow underneath
    bool  enableFx       = true;   // Floating Zzz / hearts / shock burst / zoomie trail
    bool  bgClearOpaque  = false;  // If true, composite onto opaque bgColor (for PNG preview)
    Color3 bgColor       = Color3::fromHex(0xEAEAEA);
};

enum MatId : uint8_t {
    MAT_NONE  = 0,
    MAT_BODY  = 1,
    MAT_HORN  = 2,
    MAT_BEAD  = 3,
    MAT_SPIKE = 4,
    MAT_FOOT  = 5,
    MAT_TAIL  = 6,
    MAT_CORD  = 7,
    MAT_TAG   = 8,
};

// Small persistent worker pool. Rows are handed out in small chunks on demand, so fast (P) and
// slow (E) cores finish together and nobody spins waiting for the thread that got the heavy rows.
class MiniPool {
public:
    explicit MiniPool(int maxWorkers = 4) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        int polite = (hw > 1) ? (hw / 2) : 1;
        workerCount_ = std::clamp(polite, 1, std::max(maxWorkers, 1));
        workers_.reserve(static_cast<size_t>(workerCount_ - 1));
        try {
            for (int i = 1; i < workerCount_; ++i) {
                workers_.emplace_back([this]() { workerLoop(); });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_.store(true);
            }
            cvStart_.notify_all();
            for (auto& th : workers_) {
                if (th.joinable()) th.join();
            }
            throw;
        }
    }

    ~MiniPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_.store(true);
        }
        cvStart_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    MiniPool(const MiniPool&) = delete;
    MiniPool& operator=(const MiniPool&) = delete;

    void parallelRows(int y0, int y1, int chunkRows, const std::function<void(int, int)>& fn) {
        int rows = y1 - y0 + 1;
        if (rows <= 0) return;
        int chunks = (rows + chunkRows - 1) / chunkRows;
        if (chunks <= 1 || workerCount_ <= 1) {
            fn(y0, y1);
            return;
        }
        jobFn_ = &fn;
        jobY0_ = y0;
        jobY1_ = y1;
        jobChunk_ = chunkRows;
        pending_.store(chunks, std::memory_order_release);
        // High half = generation, low half = chunks left. A successful CAS proves the job is still
        // live, because parallelRows() can't return before that chunk is reported done.
        ++gen_;
        ticket_.store((static_cast<uint64_t>(gen_) << 32) | static_cast<uint32_t>(chunks));
        if (sleepers_.load() > 0) {
            { std::lock_guard<std::mutex> lk(mtx_); }
            cvStart_.notify_all();
        }
        while (runOne()) {}
        // Brief spin for immediate worker finish, then real OS sleep if any worker was preempted!
        for (int spins = 0; spins < 240; ++spins) {
            if (pending_.load(std::memory_order_acquire) == 0) return;
            _mm_pause();
        }
        std::unique_lock<std::mutex> lk(doneMtx_);
        cvDone_.wait(lk, [&]() { return pending_.load(std::memory_order_acquire) == 0; });
    }

private:
    int workerCount_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cvStart_;
    std::mutex doneMtx_;
    std::condition_variable cvDone_;
    std::atomic<uint64_t> ticket_{0};
    std::atomic<int> pending_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    uint32_t gen_ = 0;
    const std::function<void(int, int)>* jobFn_ = nullptr;
    int jobY0_ = 0, jobY1_ = 0, jobChunk_ = 1;

    bool hasWork() const { return static_cast<uint32_t>(ticket_.load()) != 0; }

    bool runOne() {
        uint64_t t = ticket_.load();
        do {
            if (static_cast<uint32_t>(t) == 0) return false;
        } while (!ticket_.compare_exchange_weak(t, t - 1));
        int i = static_cast<int>(static_cast<uint32_t>(t)) - 1;
        int r0 = jobY0_ + i * jobChunk_;
        (*jobFn_)(r0, std::min(jobY1_, r0 + jobChunk_ - 1));
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(doneMtx_);
            cvDone_.notify_one();
        }
        return true;
    }

    void workerLoop() {
        while (!stop_.load()) {
            if (runOne()) continue;
            // Very short spin to bridge consecutive passes of one frame, then a real OS sleep.
            bool got = false;
            for (int i = 0; i < 64 && !got; ++i) {
                _mm_pause();
                got = hasWork();
            }
            if (got) continue;
            std::unique_lock<std::mutex> lk(mtx_);
            sleepers_.fetch_add(1);
            cvStart_.wait(lk, [&]() { return hasWork() || stop_.load(); });
            sleepers_.fetch_sub(1);
        }
    }
};

// Optimize hot 3D-SDF AVX2 renderer for maximum speed even when desktop cold UI code builds with /O1!
#if defined(_MSC_VER) && !defined(__clang__) && !defined(_DEBUG)
#pragma optimize("t", on)
#endif
class ShuRenderer {
public:
    static constexpr Color3 COL_BODY_BASE   = Color3::fromHex(0xF5F7F8);
    static constexpr Color3 COL_BODY_LIT    = Color3::fromHex(0xFFFFFF);
    static constexpr Color3 COL_BODY_SHAD   = Color3::fromHex(0xD4DCE3);

    static constexpr Color3 COL_YEL_BASE    = Color3::fromHex(0xE7D13D);
    static constexpr Color3 COL_YEL_LIT     = Color3::fromHex(0xF5E364);
    static constexpr Color3 COL_YEL_SHAD    = Color3::fromHex(0xC2AA22);

    static constexpr Color3 COL_HORN_MID    = Color3::fromHex(0x8E95D8);
    static constexpr Color3 COL_HORN_BLUE   = Color3::fromHex(0x2835A8);
    static constexpr Color3 COL_HORN_BLIT   = Color3::fromHex(0x3F4EC9);
    static constexpr Color3 COL_HORN_BSHAD  = Color3::fromHex(0x182180);

    static constexpr Color3 COL_TAIL_BASE   = Color3::fromHex(0x2333A6);
    static constexpr Color3 COL_TAIL_LIT    = Color3::fromHex(0x394BC9);
    static constexpr Color3 COL_TAIL_SHAD   = Color3::fromHex(0x141F72);
    static constexpr Color3 COL_TAIL_SWIRL  = Color3::fromHex(0x10185E);

    static constexpr Color3 COL_BEAD_BASE   = Color3::fromHex(0xE1EAE7);
    static constexpr Color3 COL_BEAD_LIT    = Color3::fromHex(0xFFFFFF);
    static constexpr Color3 COL_BEAD_SHAD   = Color3::fromHex(0xAEBFBA);

    static constexpr Color3 COL_CORD_BASE   = Color3::fromHex(0xF0F3F5);
    static constexpr Color3 COL_CORD_LIT    = Color3::fromHex(0xFFFFFF);
    static constexpr Color3 COL_CORD_SHAD   = Color3::fromHex(0xC3CCD4);

    static constexpr Color3 COL_TAG_BASE    = Color3::fromHex(0xDF4524);
    static constexpr Color3 COL_TAG_LIT     = Color3::fromHex(0xEE5934);
    static constexpr Color3 COL_TAG_SHAD    = Color3::fromHex(0xB43118);

    static constexpr Color3 COL_EYE_SAGE    = Color3::fromHex(0xACD0AA);
    static constexpr Color3 COL_INK_DARK    = Color3::fromHex(0x171B18);
    static constexpr Color3 COL_BROW_FILL   = Color3::fromHex(0xAEB5BC);
    static constexpr Color3 COL_BROW_EDGE   = Color3::fromHex(0x737B84);
    static constexpr Color3 COL_TONGUE      = Color3::fromHex(0xEA9282);
    static constexpr Color3 COL_BLUSH       = Color3::fromHex(0xF5A8A8);

    static constexpr Color3 COL_CHECK_FILL  = Color3::fromHex(0x969EA6);
    static constexpr Color3 COL_CHECK_EDGE  = Color3::fromHex(0x6B737C);

    static constexpr Color3 COL_OUTLINE     = Color3::fromHex(0x232020);
    static constexpr Color3 COL_STICKER     = Color3::fromHex(0xF6F6F3);

    // Nian Bean (年泡泡) signature warm-ivory & cinnabar-red palette (Ref: 171528 / 171550 / 171521)
    static constexpr Color3 COL_NIAN_BODY_BASE = Color3::fromHex(0xF7F4F0);
    static constexpr Color3 COL_NIAN_RED_BASE  = Color3::fromHex(0xC8352B);
    static constexpr Color3 COL_NIAN_RED_LIT   = Color3::fromHex(0xE4523E);
    static constexpr Color3 COL_NIAN_RED_SHAD  = Color3::fromHex(0x941E1B);
    static constexpr Color3 COL_NIAN_TAIL_BASE = Color3::fromHex(0xC4312C);
    static constexpr Color3 COL_NIAN_TAIL_LIT  = Color3::fromHex(0xDF4D3E);
    static constexpr Color3 COL_NIAN_TAIL_SHAD = Color3::fromHex(0x911B1C);
    static constexpr Color3 COL_NIAN_TAIL_SWRL = Color3::fromHex(0x480B0E);
    static constexpr Color3 COL_NIAN_BEAD_BASE = Color3::fromHex(0xF5E6B2);
    static constexpr Color3 COL_NIAN_BEAD_LIT  = Color3::fromHex(0xFFF9E2);
    static constexpr Color3 COL_NIAN_BEAD_SHAD = Color3::fromHex(0xC9B47A);
    static constexpr Color3 COL_NIAN_GOLD_BASE = Color3::fromHex(0xE8BC58);
    static constexpr Color3 COL_NIAN_GOLD_LIT  = Color3::fromHex(0xF8DA82);
    static constexpr Color3 COL_NIAN_GOLD_SHAD = Color3::fromHex(0xBE8E34);
    static constexpr Color3 COL_NIAN_CORD_BASE = Color3::fromHex(0x4B1615);
    static constexpr Color3 COL_NIAN_CORD_LIT  = Color3::fromHex(0x6E221F);
    static constexpr Color3 COL_NIAN_EYE_LILAC = Color3::fromHex(0xCC9FD4);
    static constexpr Color3 COL_NIAN_BROW_FILL = Color3::fromHex(0xC63C29);
    static constexpr Color3 COL_NIAN_BROW_EDGE = Color3::fromHex(0x8A1E18);
    static constexpr Color3 COL_NIAN_SASH_RED  = Color3::fromHex(0xC2382C);
    static constexpr Color3 COL_NIAN_DROOL     = Color3::fromHex(0x7CCEF8);

    // Dusk Bean (夕泡泡) canonical charcoal, jade-teal, parchment key-fret & persimmon-eye palette (Ref: 212957 / 213026 / 221729)
    static constexpr Color3 COL_DUSK_BODY_BASE = Color3::fromHex(0x52565B);
    static constexpr Color3 COL_DUSK_BODY_LIT  = Color3::fromHex(0x6C7178);
    static constexpr Color3 COL_DUSK_BODY_SHAD = Color3::fromHex(0x383B40);
    static constexpr Color3 COL_DUSK_TEAL_BASE = Color3::fromHex(0x2C968B);
    static constexpr Color3 COL_DUSK_TEAL_LIT  = Color3::fromHex(0x54BDAE);
    static constexpr Color3 COL_DUSK_TEAL_SHAD = Color3::fromHex(0x126163);
    static constexpr Color3 COL_DUSK_TAIL_SWRL = Color3::fromHex(0x0B3A3F);
    static constexpr Color3 COL_DUSK_RED_BASE  = Color3::fromHex(0xD03939);
    static constexpr Color3 COL_DUSK_RED_LIT   = Color3::fromHex(0xE8544A);
    static constexpr Color3 COL_DUSK_RED_SHAD  = Color3::fromHex(0x9A1F20);
    static constexpr Color3 COL_DUSK_GOLD_BASE = Color3::fromHex(0xE2B44F);
    static constexpr Color3 COL_DUSK_GOLD_LIT  = Color3::fromHex(0xF5D376);
    static constexpr Color3 COL_DUSK_GOLD_SHAD = Color3::fromHex(0xBA8B30);
    static constexpr Color3 COL_DUSK_FRET_BASE = Color3::fromHex(0xCCB599);
    static constexpr Color3 COL_DUSK_FRET_LIT  = Color3::fromHex(0xE2CEB4);
    static constexpr Color3 COL_DUSK_FRET_SHAD = Color3::fromHex(0x9F8A72);
    static constexpr Color3 COL_DUSK_EYE_TOP   = Color3::fromHex(0xD85F24);
    static constexpr Color3 COL_DUSK_EYE_BOT   = Color3::fromHex(0xF29538);
    static constexpr Color3 COL_DUSK_BROW_FILL = Color3::fromHex(0x38A89A);
    static constexpr Color3 COL_DUSK_BROW_EDGE = Color3::fromHex(0x12585A);
    static constexpr Color3 COL_DUSK_SHOCK_MTH = Color3::fromHex(0xDA8D7C);
    static constexpr Color3 COL_DUSK_BLUSH     = Color3::fromHex(0xD86E70);

    // Ling Bean (令泡泡) canonical mist-blue, periwinkle, deep-indigo spike & amber wine-gourd palette (Ref: 004502..004608)
    static constexpr Color3 COL_LING_BODY_BASE   = Color3::fromHex(0xC6D6E7);
    static constexpr Color3 COL_LING_BODY_LIT    = Color3::fromHex(0xDDEAF6);
    static constexpr Color3 COL_LING_BODY_SHAD   = Color3::fromHex(0x9FB5CE);
    static constexpr Color3 COL_LING_BLUE_BASE   = Color3::fromHex(0x728AE0);
    static constexpr Color3 COL_LING_BLUE_LIT    = Color3::fromHex(0x94ABF5);
    static constexpr Color3 COL_LING_BLUE_SHAD   = Color3::fromHex(0x4E63B5);
    static constexpr Color3 COL_LING_HORN_ROOT   = Color3::fromHex(0x8BA6EE);
    static constexpr Color3 COL_LING_HORN_TIP    = Color3::fromHex(0x586ED1);
    static constexpr Color3 COL_LING_SPIKE_BASE  = Color3::fromHex(0x4652B8);
    static constexpr Color3 COL_LING_SPIKE_LIT   = Color3::fromHex(0x6270D6);
    static constexpr Color3 COL_LING_SPIKE_SHAD  = Color3::fromHex(0x2E378A);
    static constexpr Color3 COL_LING_TAIL_BASE   = Color3::fromHex(0x6A82DE);
    static constexpr Color3 COL_LING_TAIL_LIT    = Color3::fromHex(0x8CA4F4);
    static constexpr Color3 COL_LING_TAIL_SHAD   = Color3::fromHex(0x465CB2);
    static constexpr Color3 COL_LING_TAIL_FOLD   = Color3::fromHex(0x323F92);
    static constexpr Color3 COL_LING_EMBLEM_WHT  = Color3::fromHex(0xF8FBFF);
    static constexpr Color3 COL_LING_EMBLEM_EDGE = Color3::fromHex(0x9CB2CA);
    static constexpr Color3 COL_LING_GOURD_BASE  = Color3::fromHex(0xD68E4E);
    static constexpr Color3 COL_LING_GOURD_LIT   = Color3::fromHex(0xEDA968);
    static constexpr Color3 COL_LING_GOURD_SHAD  = Color3::fromHex(0xA4622E);
    static constexpr Color3 COL_LING_CORK_BASE   = Color3::fromHex(0x7A5334);
    static constexpr Color3 COL_LING_CORK_LIT    = Color3::fromHex(0x9D6F4A);
    static constexpr Color3 COL_LING_CORK_SHAD   = Color3::fromHex(0x54361F);
    static constexpr Color3 COL_LING_CORD_BASE   = Color3::fromHex(0x8C6B4B);
    static constexpr Color3 COL_LING_CORD_LIT    = Color3::fromHex(0xB08D68);
    static constexpr Color3 COL_LING_CORD_SHAD   = Color3::fromHex(0x5E432B);
    static constexpr Color3 COL_LING_BEAD_BASE   = Color3::fromHex(0x7692E4);
    static constexpr Color3 COL_LING_BEAD_LIT    = Color3::fromHex(0xA6C0FF);
    static constexpr Color3 COL_LING_BEAD_SHAD   = Color3::fromHex(0x4A63B2);
    static constexpr Color3 COL_LING_TASSEL_BASE = Color3::fromHex(0xE2BC4B);
    static constexpr Color3 COL_LING_TASSEL_LIT  = Color3::fromHex(0xF7DA78);
    static constexpr Color3 COL_LING_TASSEL_SHAD = Color3::fromHex(0xB58C26);
    static constexpr Color3 COL_LING_EYE_TOP     = Color3::fromHex(0xB88AE8);
    static constexpr Color3 COL_LING_EYE_BOT     = Color3::fromHex(0xD8AEFA);
    static constexpr Color3 COL_LING_BROW_FILL   = Color3::fromHex(0x8D95CC);
    static constexpr Color3 COL_LING_BROW_EDGE   = Color3::fromHex(0x5B6398);
    static constexpr Color3 COL_LING_BLUSH       = Color3::fromHex(0xEB98AE);
    static constexpr Color3 COL_LING_TIPSY_MARK  = Color3::fromHex(0x9F7496);
    static constexpr Color3 COL_LING_TONGUE      = Color3::fromHex(0xEA8D88);

    // Returns true if outPixels was updated; returns false when surfaceGen-gated unchanged-frame reuse skipped work!
    bool render(const ShuPose& pose, const RenderOpts& opts, uint8_t* outPixels, bool outRGBA = false) {
        const int W = opts.width;
        const int H = opts.height;
        if (W <= 0 || H <= 0 || !outPixels) return false;

        ensureBuffers(W, H);
        const bool reuseBody = canReuseBody(pose, opts);
        if (!reuseBody) {
            prepareFrame(pose, opts);
            bodyPose_ = pose;
            bodyOpts_ = opts;
            bodyValid_ = true;
            compValid_ = false;
            sleepBaseValid_ = false;
        }

        const float smallK = (std::min(W, H) < 140)
            ? clampf(static_cast<float>(std::min(W, H)) / 156.0f, 0.35f, 1.0f) * 0.75f : 1.0f;
        const float inkPx = std::max(1.25f * smallK, 1.55f * (pxPerUnit_ / 72.0f));
        const float stickerPx = opts.stickerBorder ? std::max(2.0f * smallK, 2.75f * (pxPerUnit_ / 72.0f)) : 0.0f;
        const float outlinePadPx = inkPx + stickerPx + 2.0f;
        const float outlinePadWorld = outlinePadPx * invPxPerUnit_;

        // Farthest outline distance that still produces a visible pixel in the compositing pass
        const float reachWorld = std::max(inkPx + stickerPx + 0.80f, 1.20f) * invPxPerUnit_;

        // Update padded bounding spheres for exact continuous minDist outline tracing!
        for (int i = 0; i < NUM_PARTS; ++i) {
            float pr = partSphRad_[i] + outlinePadWorld;
            partPadRad_[i] = pr;
            partPadRadSq_[i] = pr * pr;
        }
        zBackAll_ = 1e6f;
        for (int i = 0; i < NUM_PARTS; ++i) {
            zBackAll_ = std::min(zBackAll_, partSphCam_[i].z - partPadRad_[i]);
        }
        const float allPadRad = allSphereRad_ + outlinePadWorld + blockRadius();
        const float allPadRadSq = allPadRad * allPadRad;

        int x0 = std::max(0, static_cast<int>(std::floor(charScreenCx_ - charScreenRad_ - outlinePadPx - 2.0f)));
        int x1 = std::min(W - 1, static_cast<int>(std::ceil(charScreenCx_ + charScreenRad_ + outlinePadPx + 2.0f)));
        int y0 = std::max(0, static_cast<int>(std::floor(charScreenCy_ - charScreenRad_ - outlinePadPx - 2.0f)));
        int y1 = std::min(H - 1, static_cast<int>(std::ceil(charScreenCy_ + charScreenRad_ + outlinePadPx + 2.0f)));

        if (!reuseBody) {
        std::fill(hitMask_.begin(), hitMask_.end(), uint8_t{0});
        std::fill(matBuf_.begin(), matBuf_.end(), static_cast<uint8_t>(MAT_NONE));
        std::fill(alphaBuf_.begin(), alphaBuf_.end(), 0.0f);
        std::fill(depthBuf_.begin(), depthBuf_.end(), -1e6f); // Camera Z (higher = closer!)
        std::fill(minDistPx_.begin(), minDistPx_.end(), 99.0f);

        // 1. Cone pre-march over 4x4 blocks: how far every ray of a block can skip through empty space
        const int cw = (W + 3) >> 2;
        const int ch = (H + 3) >> 2;
        const int cx0 = x0 >> 2, cx1 = x1 >> 2;
        const int cy0 = y0 >> 2, cy1 = y1 >> 2;
        std::fill(blocks_.begin(), blocks_.end(), Block{});

        // Collects block indices of a row range and hands them over 8 at a time
        auto forBlocks8 = [&](int r0, int r1, auto&& wanted, auto&& run) {
            float qx[8], qy[8];
            Block* qb[8];
            int n = 0;
            for (int by = r0; by <= r1; ++by) {
                for (int bx = cx0; bx <= cx1; ++bx) {
                    float cx = ((bx * 4 + 2.0f) - centerX_) * invPxPerUnit_;
                    float cy = (centerY_ - (by * 4 + 2.0f)) * invPxPerUnit_;
                    if (!wanted(bx, by, cx, cy)) continue;
                    qx[n] = cx; qy[n] = cy; qb[n] = &blocks_[by * cw + bx];
                    if (++n == 8) { run(n, qx, qy, qb); n = 0; }
                }
            }
            if (n) run(n, qx, qy, qb);
        };

        pool_.parallelRows(cy0, cy1, 4, [&](int r0, int r1) {
            forBlocks8(r0, r1,
                [&](int, int, float cx, float cy) {
                    float dx = cx - allSphereCam_.x, dy = cy - allSphereCam_.y;
                    return dx * dx + dy * dy <= allPadRadSq;
                },
                [&](int n, const float* qx, const float* qy, Block* const* qb) { coneMarch8(n, qx, qy, reachWorld, qb); });
        });

        // Interior blocks (all 4 neighbors hit at nearly the SAME depth) never need the outline distance
        for (int by = std::max(1, cy0); by <= std::min(ch - 2, cy1); ++by) {
            for (int bx = std::max(1, cx0); bx <= std::min(cw - 2, cx1); ++bx) {
                Block* b = &blocks_[by * cw + bx];
                auto sameDepth = [&](const Block& o) { return o.hit && std::fabs(o.hitZ - b->hitZ) < 0.12f; };
                b->interior = b->hit && sameDepth(b[-1]) && sameDepth(b[1]) && sameDepth(b[-cw]) && sameDepth(b[cw]);
            }
        }

        pool_.parallelRows(cy0, cy1, 4, [&](int r0, int r1) {
            forBlocks8(r0, r1,
                [&](int bx, int by, float, float) { return blocks_[by * cw + bx].active; },
                [&](int n, const float* qx, const float* qy, Block* const* qb) { boundBlocks8(n, qx, qy, reachWorld, qb); });
        });

        // 2. Full-resolution primary raymarch pass: two coherent 4x2 packets per block
        pool_.parallelRows(cy0, cy1, 2, [&](int r0, int r1) {
            for (int by = r0; by <= r1; ++by) {
                for (int bx = cx0; bx <= cx1; ++bx) {
                    const Block& b = blocks_[by * cw + bx];
                    if (!b.active) continue;
                    for (int half = 0; half < 2; ++half) {
                        float qx[8], qy[8];
                        for (int k = 0; k < 8; ++k) {
                            qx[k] = ((bx * 4 + (k & 3) + 0.5f) - centerX_) * invPxPerUnit_;
                            qy[k] = (centerY_ - (by * 4 + half * 2 + (k >> 2) + 0.5f)) * invPxPerUnit_;
                        }
                        RayHit hs[8];
                        F8 X = F8::load(qx), Y = F8::load(qy);
                        const float pad = b.interior ? 0.0f : reachWorld;
                        int hits = traceRays8(0xFF, X, Y, F8(b.zStart), F8(b.zEnd), b.parts, pad, true, hs);
                        if (b.interior && hits != 0xFF) {
                            // Rare: a ray slipped past the expected surface, so trace those rays through the whole scene
                            traceRays8(0xFF & ~hits, X, Y, F8(b.zStart), F8(zBackAll_), ALL_PARTS, pad, true, hs);
                        }
                        for (int k = 0; k < 8; ++k) {
                            int px = bx * 4 + (k & 3), py = by * 4 + half * 2 + (k >> 2);
                            if (px >= W || py >= H) continue;
                            const RayHit& h = hs[k];
                            int idx = py * W + px;
                            if (h.hit) {
                                hitMask_[idx] = 1;
                                matBuf_[idx] = h.mat;
                                depthBuf_[idx] = h.zCam;
                                aaNear_[idx] = h.zNear;
                                aaFar_[idx] = zBackAll_;
                                posBuf_[idx] = h.posLocal;
                                normBuf_[idx] = h.normalLoc;
                                alphaBuf_[idx] = 1.0f;
                                minDistPx_[idx] = 0.0f;
                                colBuf_[idx] = shadeHit(h, invPxPerUnit_, true);
                            } else if (h.minDist < reachWorld) {
                                minDistPx_[idx] = h.minDist * pxPerUnit_;
                                aaNear_[idx] = h.zNear;
                                aaFar_[idx] = h.zFar;
                            }
                        }
                    }
                }
            }
        });

        // 3. Lightweight Adaptive Anti-Aliasing (parallelized!):
        //    (a) 1-pixel thin outer perimeter (~450 px total!) gets true 2x2 subpixel coverage between body & ink!
        //    (b) True floating overlapping edges (foreground part floating in front of farther part) get soft AA!
        //    (c) Body face & checkerboard high-contrast pixels get ZERO-RAYMARCH 4x tangent-plane supersampling!
        static constexpr float OFF[4][2] = {{-0.25f, -0.25f}, {0.25f, -0.25f}, {-0.25f, 0.25f}, {0.25f, 0.25f}};
        int sy0 = std::max(1, y0), sy1 = std::min(H - 2, y1);
        int sx0 = std::max(1, x0), sx1 = std::min(W - 2, x1);

        // Snapshot primary pass colors so parallel neighbor reads in Pass 3 are 100% data-race free!
        if (sy0 <= sy1) {
            size_t copyStart = static_cast<size_t>(sy0 - 1) * W;
            size_t copyCount = static_cast<size_t>(sy1 - sy0 + 3) * W;
            std::memcpy(colSnap_.data() + copyStart, colBuf_.data() + copyStart, copyCount * sizeof(Color3));
        }

        pool_.parallelRows(sy0, sy1, 8, [&](int r0, int r1) {
            // Perimeter pixels are traced two at a time (2 x 4 subsamples = one 8-ray packet)
            float qx[8] = {}, qy[8] = {}, qz0[8] = {}, qz1[8] = {};
            uint32_t qParts = 0;
            int   qi[2], qn = 0;
            auto flushAA = [&]() {
                if (qn == 0) return;
                RayHit hs[8];
                traceRays8((1 << (qn * 4)) - 1, F8::load(qx), F8::load(qy), F8::load(qz0), F8::load(qz1), qParts, 0.0f, false, hs);
                qParts = 0;
                for (int j = 0; j < qn; ++j) {
                    Color3 acc{0, 0, 0};
                    float aAcc = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        const RayHit& sh = hs[j * 4 + k];
                        if (sh.hit) {
                            acc = acc + shadeHit(sh, invPxPerUnit_ * 0.55f, false);
                            aAcc += 1.0f;
                        }
                    }
                    if (aAcc > 0.0f) {
                        colBuf_[qi[j]] = acc * (1.0f / aAcc);
                        alphaBuf_[qi[j]] = aAcc * 0.25f;
                    } else {
                        alphaBuf_[qi[j]] = 0.0f;
                    }
                }
                qn = 0;
            };
            for (int py = r0; py <= r1; ++py) {
                for (int px = sx0; px <= sx1; ++px) {
                    int idx = py * W + px;
                    uint8_t hm = hitMask_[idx];

                    // Check if on 1px outer silhouette perimeter (hit pixel touching miss OR miss pixel < 1.1px from hit)
                    bool onOuterPerim = false;
                    if (hm == 1) {
                        if (hitMask_[idx - 1] == 0 || hitMask_[idx + 1] == 0 ||
                            hitMask_[idx - W] == 0 || hitMask_[idx + W] == 0) {
                            onOuterPerim = true;
                        }
                    } else if (minDistPx_[idx] < 1.15f) {
                        if (hitMask_[idx - 1] == 1 || hitMask_[idx + 1] == 1 ||
                            hitMask_[idx - W] == 1 || hitMask_[idx + W] == 1) {
                            onOuterPerim = true;
                        }
                    }

                    if (onOuterPerim) {
                        const Block& b = blocks_[(py >> 2) * cw + (px >> 2)];
                        qParts |= b.interior ? ALL_PARTS : b.parts;
                        for (int k = 0; k < 4; ++k) {
                            qz0[qn * 4 + k] = aaNear_[idx];
                            qz1[qn * 4 + k] = b.interior ? aaFar_[idx] : std::max(aaFar_[idx], b.zEnd);
                            qx[qn * 4 + k] = ((px + 0.5f + OFF[k][0]) - centerX_) * invPxPerUnit_;
                            qy[qn * 4 + k] = (centerY_ - (py + 0.5f + OFF[k][1])) * invPxPerUnit_;
                        }
                        qi[qn] = idx;
                        if (++qn == 2) flushAA();
                        continue;
                    }

                    if (hm != 1) continue;

                    // Soft AA darkening ONLY on genuine overlapping depth jumps (e.g. horn/tail floating over body, NOT grazing curves!)
                    float z0 = depthBuf_[idx];
                    uint8_t m = matBuf_[idx];
                    float maxJump = 0.0f;
                    const int nbrs[4] = {idx - 1, idx + 1, idx - W, idx + W};
                    for (int k = 0; k < 4; ++k) {
                        int ni = nbrs[k];
                        if (hitMask_[ni] != 1) continue;
                        if (matBuf_[ni] != m) {
                            float dz = z0 - depthBuf_[ni]; // positive when current pixel is CLOSER than neighbor
                            if (dz > 0.14f) maxJump = std::max(maxJump, dz);
                        }
                    }
                    if (maxJump > 0.14f) {
                        float edgeW = smoothstep(0.14f, 0.34f, maxJump) * 0.42f;
                        colBuf_[idx] = lerpColor(colBuf_[idx], COL_OUTLINE, edgeW);
                    }

                    // ZERO-RAYMARCH 4x tangent-plane supersampling on face decals & 5-square flank checkerboard!
                    if (m == MAT_BODY) {
                        const Color3& c0 = colSnap_[idx];
                        const Color3& cL = colSnap_[idx - 1];
                        const Color3& cR = colSnap_[idx + 1];
                        const Color3& cU = colSnap_[idx - W];
                        const Color3& cD = colSnap_[idx + W];
                        float diff = std::fabs(c0.r - cL.r) + std::fabs(c0.g - cL.g) +
                                     std::fabs(c0.r - cR.r) + std::fabs(c0.g - cR.g) +
                                     std::fabs(c0.r - cU.r) + std::fabs(c0.g - cU.g) +
                                     std::fabs(c0.r - cD.r) + std::fabs(c0.g - cD.g);
                        if (diff > 0.08f) {
                            Vec3 p0 = posBuf_[idx];
                            Vec3 n0 = normBuf_[idx];
                            Vec3 camR = camToLocal_.c0;
                            Vec3 camU = camToLocal_.c1;
                            float ndr = dot(n0, rayDirLocal_);
                            float invNdr = (std::fabs(ndr) > 0.25f) ? (1.0f / ndr) : 0.0f;
                            Vec3 dpdx = (camR - rayDirLocal_ * (dot(n0, camR) * invNdr)) * invPxPerUnit_;
                            Vec3 dpdy = (camU - rayDirLocal_ * (dot(n0, camU) * invNdr)) * invPxPerUnit_;

                            Color3 acc{0, 0, 0};
                            RayHit fakeH;
                            fakeH.hit = true;
                            fakeH.mat = MAT_BODY;
                            fakeH.seamDist = 1.0f;
                            fakeH.normalLoc = n0;
                            fakeH.normalCam = normalize(localToCam_.mul(n0));
                            for (int s = 0; s < 4; ++s) {
                                fakeH.posLocal = p0 + dpdx * OFF[s][0] - dpdy * OFF[s][1];
                                acc = acc + shadeHit(fakeH, invPxPerUnit_ * 0.5f, false);
                            }
                            colBuf_[idx] = acc * 0.25f;
                        }
                    }
                }
            }
            flushAA();
        });

        } // !reuseBody

        // 4. Final Compositing (ONLY inside active character + shadow + FX dirty bbox!)
        const float masterA = clampf(opts.masterAlpha, 0.0f, 1.0f);
        const bool hasFgFx = opts.enableFx && (pose.fxZzz > 0.02f || pose.fxHearts > 0.02f || pose.fxShock > 0.02f || pose.fxSpark > 0.02f);
        const bool hasRainbow = opts.enableFx && (pose.fxRainbow > 0.02f);
        const float aaPx = 0.72f;
        // Zzz only covers two small letters beside the head (+ Ling's breathing sleep bubble in slot [2]!)
        const bool zzzOnly = hasFgFx && pose.fxHearts <= 0.02f && pose.fxShock <= 0.02f && pose.fxSpark <= 0.02f;
        Vec3 zzz[2]; // x, y = letter center, z = half extent including its outline
        for (int i = 0; i < 2; ++i) {
            float s;
            zzz[i] = zzzLetter(pose.fxPhase, i, s);
            zzz[i].z = s * 1.24f + 0.026f + invPxPerUnit_ * 1.5f;
        }
        const float sYaw = std::sin(pose.yaw);
        const float sleepPropFade = smoothstep(0.02f, 0.16f, std::fabs(sYaw));
        const bool hasSleepProp = (bean_ == BeanId::Nian || bean_ == BeanId::Dusk || bean_ == BeanId::Ling) && opts.enableFx
                                && (pose.fxZzz > 0.05f) && (sleepPropFade > 0.01f);
        const float propDir = (sYaw >= 0.0f) ? 1.0f : -1.0f;
        const float propCx = propDir * ((bean_ == BeanId::Dusk) ? (0.64f + 0.22f * std::fabs(sYaw))
                                      : ((bean_ == BeanId::Ling) ? (0.92f + 0.22f * std::fabs(sYaw))
                                                                 : (0.58f + 0.20f * std::fabs(sYaw))));
        const float propCy = (bean_ == BeanId::Dusk) ? 0.055f : ((bean_ == BeanId::Ling) ? 0.145f : 0.032f);
        const bool hasLingBubble = (bean_ == BeanId::Ling) && opts.enableFx
                                && (pose.fxZzz > 0.05f) && (lingBubbleVis_ > 0.02f);
        if (hasLingBubble) {
            // Update Ling's translucent teardrop breathing sleep bubble every frame even when body reuse is active!
            float bPhase = 0.5f + 0.5f * std::sin(pose.fxPhase * 1.18f - 0.6f);
            lingBubbleRad_ = lerpf(0.095f, 0.185f, bPhase) * clampf(pose.fxZzz, 0.0f, 1.0f);
            lingBubbleCenter_ = lingBubbleAnc_ + lingBubbleDir_ * (lingBubbleRad_ * 1.18f + 0.018f);
        } else {
            lingBubbleRad_ = 0.0f;
        }
        if ((bean_ == BeanId::Dusk || bean_ == BeanId::Ling) && opts.enableFx && pose.fxHearts > 0.05f) {
            // Update Dusk's 小自在 / Ling's 小青龙灵 floating spirit centers every frame even when body reuse is active!
            for (int i = 0; i < 2; ++i) {
                duskSpiritX_[i] = (i == 0 ? 0.68f : -0.64f) + 0.05f * std::cos(pose.fxPhase * 3.1f + i * 1.9f);
                duskSpiritY_[i] = (i == 0 ? 1.38f :  1.30f) + 0.09f * std::sin(pose.fxPhase * 4.4f + i * 2.4f);
                duskSpiritS_[i] = 0.128f + 0.010f * std::sin(pose.fxPhase * 5.0f + i * 2.0f);
            }
        }

        // Fast zero-CPU exit for unchanged Idle/Drowsy frames when caller owns a persistent DIB (surfaceGen != 0)!
        const uint8_t masterAByte = toByte(masterA);
        const bool staticOutput = (!hasFgFx && !hasRainbow && !hasSleepProp && !hasLingBubble && !opts.bgClearOpaque);
        if (reuseBody && staticOutput && opts.surfaceGen != 0 && compValid_ &&
            compSurfGen_ == opts.surfaceGen && compOutPtr_ == outPixels &&
            masterAByte == compAlphaByte_ &&
            std::fabs(pose.bounceY - compBounceY_) < 0.002f &&
            std::fabs(pose.longBean - compLongBean_) < 0.002f &&
            opts.groundShadow == compShadow_ && outRGBA == compRGBA_) {
            return false;
        }

        // Fast Sleep Zzz (+ Ling breathing bubble) dirty-rect path (premul-safe across all masterAlpha > 0)
        const bool canUseSleepBase = zzzOnly && !hasRainbow && !opts.bgClearOpaque && !outRGBA &&
                                     opts.surfaceGen != 0 && masterAByte > 0;
        struct PixRect { int x0, y0, x1, y1; bool valid; };
        auto computeZzzRects = [&](PixRect (&rects)[3]) {
            for (int i = 0; i < 2; ++i) {
                float pad = zzz[i].z;
                int rx0 = static_cast<int>(std::floor(centerX_ + (zzz[i].x - pad) * pxPerUnit_)) - 2;
                int rx1 = static_cast<int>(std::ceil (centerX_ + (zzz[i].x + pad) * pxPerUnit_)) + 2;
                int ry0 = static_cast<int>(std::floor(centerY_ - (zzz[i].y + pad) * pxPerUnit_)) - 2;
                int ry1 = static_cast<int>(std::ceil (centerY_ - (zzz[i].y - pad) * pxPerUnit_)) + 2;
                rx0 = std::clamp(rx0, 0, W - 1);
                rx1 = std::clamp(rx1, 0, W - 1);
                ry0 = std::clamp(ry0, 0, H - 1);
                ry1 = std::clamp(ry1, 0, H - 1);
                rects[i] = {rx0, ry0, rx1, ry1, rx0 <= rx1 && ry0 <= ry1};
            }
            if (hasLingBubble) {
                float pad = lingBubbleRad_ + 0.050f + invPxPerUnit_ * 2.0f;
                float ancPad = 0.045f + invPxPerUnit_ * 2.0f;
                float minX = std::min(lingBubbleAnc_.x - ancPad, lingBubbleCenter_.x - pad);
                float maxX = std::max(lingBubbleAnc_.x + ancPad, lingBubbleCenter_.x + pad);
                float minY = std::min(lingBubbleAnc_.y - ancPad, lingBubbleCenter_.y - pad);
                float maxY = std::max(lingBubbleAnc_.y + ancPad, lingBubbleCenter_.y + pad);
                int rx0 = static_cast<int>(std::floor(centerX_ + minX * pxPerUnit_)) - 2;
                int rx1 = static_cast<int>(std::ceil (centerX_ + maxX * pxPerUnit_)) + 2;
                int ry0 = static_cast<int>(std::floor(centerY_ - maxY * pxPerUnit_)) - 2;
                int ry1 = static_cast<int>(std::ceil (centerY_ - minY * pxPerUnit_)) + 2;
                rx0 = std::clamp(rx0, 0, W - 1);
                rx1 = std::clamp(rx1, 0, W - 1);
                ry0 = std::clamp(ry0, 0, H - 1);
                ry1 = std::clamp(ry1, 0, H - 1);
                rects[2] = {rx0, ry0, rx1, ry1, rx0 <= rx1 && ry0 <= ry1};
            } else {
                rects[2] = {0, 0, -1, -1, false};
            }
        };
        auto stampZzzRects = [&](const PixRect (&rects)[3]) {
            for (int i = 0; i < 3; ++i) {
                if (!rects[i].valid) continue;
                for (int py = rects[i].y0; py <= rects[i].y1; ++py) {
                    float cy = (centerY_ - (py + 0.5f)) * invPxPerUnit_;
                    for (int px = rects[i].x0; px <= rects[i].x1; ++px) {
                        bool covered = false;
                        for (int prev = 0; prev < i; ++prev) {
                            if (rects[prev].valid &&
                                px >= rects[prev].x0 && px <= rects[prev].x1 &&
                                py >= rects[prev].y0 && py <= rects[prev].y1) {
                                covered = true;
                                break;
                            }
                        }
                        if (covered) continue;
                        float cx = ((px + 0.5f) - centerX_) * invPxPerUnit_;
                        Color3 fxC;
                        float fxA = evalForegroundFx(cx, cy, pose, opts.stickerBorder, fxC);
                        if (fxA <= 0.002f) continue;
                        fxA = clampf(fxA, 0.0f, 1.0f);
                        const uint8_t* src = sleepBaseBuf_.data() + (py * W + px) * 4;
                        float inv255 = 1.0f / 255.0f;
                        float bB = src[0] * inv255, bG = src[1] * inv255, bR = src[2] * inv255, bA = src[3] * inv255;
                        float fxScaledA = fxA * masterA;
                        float oneMinus = 1.0f - fxA;
                        float oB = fxC.b * fxScaledA + bB * oneMinus;
                        float oG = fxC.g * fxScaledA + bG * oneMinus;
                        float oR = fxC.r * fxScaledA + bR * oneMinus;
                        float oA = fxScaledA + bA * oneMinus;
                        uint8_t* dst = outPixels + (py * W + px) * 4;
                        uint8_t aByte = toByte(oA);
                        dst[0] = std::min(aByte, toByte(oB));
                        dst[1] = std::min(aByte, toByte(oG));
                        dst[2] = std::min(aByte, toByte(oR));
                        dst[3] = aByte;
                    }
                }
            }
        };

        if (reuseBody && canUseSleepBase && sleepBaseValid_ &&
            sleepSurfGen_ == opts.surfaceGen && sleepOutPtr_ == outPixels &&
            static_cast<int>(sleepBaseBuf_.size()) == W * H * 4 &&
            masterAByte == sleepAlphaByte_ &&
            std::fabs(pose.bounceY - sleepBounceY_) < 0.002f &&
            std::fabs(pose.longBean - sleepLongBean_) < 0.002f &&
            opts.groundShadow == sleepShadow_ &&
            hasSleepProp == sleepHasProp_ &&
            hasLingBubble == sleepHasBubble_ &&
            (!(hasSleepProp || hasLingBubble) || (std::fabs(pose.fxZzz - sleepFxZzz_) < 0.002f &&
                                                  std::fabs(pose.yaw - sleepYaw_) < 0.002f))) {
            // Restore previous Zzz/bubble dirty rects from cached base, then stamp only the new rects!
            for (int i = 0; i < 3; ++i) {
                if (!prevZzzValid_[i]) continue;
                int rx0 = std::clamp(prevZzzRect_[i][0], 0, W - 1);
                int ry0 = std::clamp(prevZzzRect_[i][1], 0, H - 1);
                int rx1 = std::clamp(prevZzzRect_[i][2], 0, W - 1);
                int ry1 = std::clamp(prevZzzRect_[i][3], 0, H - 1);
                size_t rowBytes = static_cast<size_t>(rx1 - rx0 + 1) * 4;
                for (int py = ry0; py <= ry1; ++py) {
                    size_t off = static_cast<size_t>(py * W + rx0) * 4;
                    std::memcpy(outPixels + off, sleepBaseBuf_.data() + off, rowBytes);
                }
            }
            PixRect curRects[3];
            computeZzzRects(curRects);
            stampZzzRects(curRects);
            for (int i = 0; i < 3; ++i) {
                prevZzzRect_[i][0] = curRects[i].x0;
                prevZzzRect_[i][1] = curRects[i].y0;
                prevZzzRect_[i][2] = curRects[i].x1;
                prevZzzRect_[i][3] = curRects[i].y1;
                prevZzzValid_[i] = curRects[i].valid;
            }
            return true;
        }
        const bool buildSleepBase = canUseSleepBase;
        const bool deferZzzForBase = buildSleepBase;

        auto fxMayCover = [&](float cx, float cy) {
            if (deferZzzForBase) return false;
            if (!zzzOnly) return hasFgFx;
            for (const Vec3& z : zzz) {
                if (std::fabs(cx - z.x) < z.z && std::fabs(cy - z.y) < z.z) return true;
            }
            if (hasLingBubble) {
                float bPad = lingBubbleRad_ + 0.050f + invPxPerUnit_ * 2.0f;
                float ancPad = 0.045f + invPxPerUnit_ * 2.0f;
                float minX = std::min(lingBubbleAnc_.x - ancPad, lingBubbleCenter_.x - bPad);
                float maxX = std::max(lingBubbleAnc_.x + ancPad, lingBubbleCenter_.x + bPad);
                float minY = std::min(lingBubbleAnc_.y - ancPad, lingBubbleCenter_.y - bPad);
                float maxY = std::max(lingBubbleAnc_.y + ancPad, lingBubbleCenter_.y + bPad);
                if (cx >= minX && cx <= maxX && cy >= minY && cy <= maxY) return true;
            }
            return false;
        };
        auto propMayCover = [&](float cx, float cy) {
            return hasSleepProp && std::fabs(cx - propCx) < 0.58f && std::fabs(cy - propCy) < 0.48f;
        };

        if (!opts.bgClearOpaque) {
            std::memset(outPixels, 0, static_cast<size_t>(W) * H * 4);
        } else {
            uint8_t br = toByte(opts.bgColor.r), bg = toByte(opts.bgColor.g), bb = toByte(opts.bgColor.b);
            for (int i = 0; i < W * H; ++i) {
                uint8_t* p = outPixels + i * 4;
                if (outRGBA) { p[0] = br; p[1] = bg; p[2] = bb; p[3] = 255; }
                else         { p[0] = bb; p[1] = bg; p[2] = br; p[3] = 255; }
            }
        }

        float xMargin = hasSleepProp ? ((bean_ == BeanId::Ling) ? 1.60f : 1.42f) : ((hasFgFx && (bean_ == BeanId::Dusk || bean_ == BeanId::Ling)) ? 1.06f : 0.85f);
        int cxMin = hasRainbow ? 0 : std::max(0, std::min(x0, static_cast<int>(std::floor(centerX_ - xMargin * pxPerUnit_))));
        int cxMax = hasRainbow ? (W - 1) : std::min(W - 1, std::max(x1, static_cast<int>(std::ceil(centerX_ + xMargin * pxPerUnit_))));
        int cyMin = (hasFgFx || hasRainbow) ? 0 : std::max(0, y0);
        int cyMax = hasRainbow ? (H - 1) : std::min(H - 1, std::max(y1, static_cast<int>(std::ceil(centerY_ + 0.42f * pxPerUnit_))));

        pool_.parallelRows(cyMin, cyMax, 16, [&](int r0, int r1) {
            for (int py = r0; py <= r1; ++py) {
                float cy = (centerY_ - (py + 0.5f)) * invPxPerUnit_;
                for (int px = cxMin; px <= cxMax; ++px) {
                    int idx = py * W + px;
                    float dOut = minDistPx_[idx];
                    float bodyA = alphaBuf_[idx];
                    // Ultra-fast skip when strictly outside outline, shadow band, sleep pillow, and active FX!
                    float cx = ((px + 0.5f) - centerX_) * invPxPerUnit_;
                    const bool fxHere = hasFgFx && fxMayCover(cx, cy);
                    const bool propHere = propMayCover(cx, cy);
                    if (bodyA <= 0.002f && dOut >= inkPx + stickerPx + aaPx && !hasRainbow && cy > 0.25f && !fxHere && !propHere) {
                        continue;
                    }

                    // Composite all internal character layers at intrinsic opacity FIRST, then apply
                    // masterAlpha ONCE so translucent text-hover fade is exact (e.g. 40% stays 40%,
                    // never stacked to 78% with sticker/ink bleed-through!).
                    Color3 fgCol{0, 0, 0};
                    float  fgA = 0.0f;

                    auto blendOver = [&](const Color3& srcC, float srcA) {
                        srcA = clampf(srcA, 0.0f, 1.0f);
                        if (srcA <= 1e-4f) return;
                        float outA = srcA + fgA * (1.0f - srcA);
                        if (outA > 1e-5f) {
                            float invOut = 1.0f / outA;
                            float dstW = fgA * (1.0f - srcA);
                            fgCol.r = (srcC.r * srcA + fgCol.r * dstW) * invOut;
                            fgCol.g = (srcC.g * srcA + fgCol.g * dstW) * invOut;
                            fgCol.b = (srcC.b * srcA + fgCol.b * dstW) * invOut;
                        }
                        fgA = outA;
                    };

                    if (opts.groundShadow && cy < 0.28f && cy > -0.40f) {
                        float shA = evalGroundShadow(cx, cy, bodyPose_);
                        if (shA > 0.002f) blendOver(Color3{0.10f, 0.13f, 0.18f}, shA);
                    }

                    // Nian's chili pillow / Dusk's painting scroll / Ling's porcelain wine jar sits BEHIND cheek!
                    if (propHere) {
                        Color3 prCol;
                        float prA = ((bean_ == BeanId::Dusk)
                            ? evalDuskScrollBg(cx, cy, propCx, propCy, propDir, pose, opts.stickerBorder, prCol)
                            : ((bean_ == BeanId::Ling)
                                ? evalLingWineJarBg(cx, cy, propCx, propCy, propDir, pose, opts.stickerBorder, prCol)
                                : evalNianChiliBg(cx, cy, propCx, propCy, propDir, pose, prCol))) * sleepPropFade;
                        if (prA > 0.002f) blendOver(prCol, prA);
                    }

                    if (hasRainbow) {
                        Color3 rbCol;
                        float rbA = evalRainbowTrail(cx, cy, pose, opts.stickerBorder, rbCol);
                        if (rbA > 0.005f) blendOver(rbCol, rbA * pose.fxRainbow);
                    }

                    if (opts.stickerBorder && dOut < inkPx + stickerPx + aaPx) {
                        float stickA = 1.0f - smoothstep(inkPx + stickerPx - aaPx, inkPx + stickerPx + aaPx, dOut);
                        if (stickA > 0.002f) blendOver(COL_STICKER, stickA);
                    }
                    if (dOut < inkPx + aaPx) {
                        float outInkA = 1.0f - smoothstep(inkPx - aaPx, inkPx + aaPx, dOut);
                        if (outInkA > 0.002f) blendOver(COL_OUTLINE, outInkA);
                    }

                    if (bodyA > 0.002f) {
                        blendOver(colBuf_[idx], bodyA);
                    }

                    if (fxHere) {
                        Color3 fxC;
                        float fxA = evalForegroundFx(cx, cy, pose, opts.stickerBorder, fxC);
                        if (fxA > 0.002f) blendOver(fxC, fxA);
                    }

                    float dstA = fgA * masterA;
                    Color3 dstCol = fgCol;
                    if (opts.bgClearOpaque) {
                        dstCol = lerpColor(opts.bgColor, fgCol, dstA);
                        dstA = 1.0f;
                    } else if (dstA <= 1e-4f) {
                        continue;
                    }

                    uint8_t* p = outPixels + idx * 4;
                    if (outRGBA) {
                        p[0] = toByte(dstCol.r);
                        p[1] = toByte(dstCol.g);
                        p[2] = toByte(dstCol.b);
                        p[3] = toByte(dstA);
                    } else {
                        p[0] = toByte(dstCol.b * dstA);
                        p[1] = toByte(dstCol.g * dstA);
                        p[2] = toByte(dstCol.r * dstA);
                        p[3] = toByte(dstA);
                    }
                }
            }
        });

        if (buildSleepBase) {
            sleepBaseBuf_.resize(static_cast<size_t>(W) * H * 4);
            std::memcpy(sleepBaseBuf_.data(), outPixels, sleepBaseBuf_.size());
            PixRect curRects[3];
            computeZzzRects(curRects);
            stampZzzRects(curRects);
            for (int i = 0; i < 3; ++i) {
                prevZzzRect_[i][0] = curRects[i].x0;
                prevZzzRect_[i][1] = curRects[i].y0;
                prevZzzRect_[i][2] = curRects[i].x1;
                prevZzzRect_[i][3] = curRects[i].y1;
                prevZzzValid_[i] = curRects[i].valid;
            }
            sleepBaseValid_ = true;
            sleepSurfGen_   = opts.surfaceGen;
            sleepOutPtr_    = outPixels;
            sleepAlphaByte_ = masterAByte;
            sleepBounceY_   = pose.bounceY;
            sleepLongBean_  = pose.longBean;
            sleepShadow_    = opts.groundShadow;
            sleepHasProp_   = hasSleepProp;
            sleepHasBubble_ = hasLingBubble;
            sleepFxZzz_     = pose.fxZzz;
            sleepYaw_       = pose.yaw;
            compValid_      = false;
        } else if (staticOutput && opts.surfaceGen != 0) {
            compValid_      = true;
            compSurfGen_    = opts.surfaceGen;
            compOutPtr_     = outPixels;
            compAlphaByte_  = masterAByte;
            compBounceY_    = pose.bounceY;
            compLongBean_   = pose.longBean;
            compShadow_     = opts.groundShadow;
            compRGBA_       = outRGBA;
            sleepBaseValid_ = false;
        } else {
            compValid_      = false;
            sleepBaseValid_ = false;
        }
        return true;
    }

private:
    static constexpr int NUM_PARTS = 7;
    static constexpr uint32_t ALL_PARTS = (1u << NUM_PARTS) - 1u;

    // Conservative bounds shared by the 16 rays of a 4x4 pixel block (camera Z, higher = closer)
    struct Block {
        bool     active   = false;  // something (including its outline) may be visible here
        bool     hit      = false;  // center ray hits
        bool     interior = false;  // surrounded by hits at a similar depth: no outline in this block
        uint32_t parts    = 0;      // parts that can come close to any ray of the block
        float    hitZ     = 0.0f;
        float    zNear    = 0.0f;   // no ray touches the surface in front of this depth
        float    zStart   = 0.0f;   // rays only need marching between zStart and zEnd
        float    zEnd     = 0.0f;
    };

    struct RayHit {
        bool     hit       = false;
        float    zCam      = -1e6f; // Camera-space hit Z (higher = closer)
        float    minDist   = 1e6f;
        float    zNear     = 0.0f;  // the ray stays more than AA_WINDOW_PX away from any surface outside [zFar, zNear]
        float    zFar      = 0.0f;
        float    seamDist  = 1e6f;  // Exact continuous SDF distance to nearest OTHER material!
        float    otherDist = 1e6f;  // True SDF distance of otherMat at posLocal (baseline for seam normal)
        uint8_t  mat       = MAT_NONE;
        uint8_t  otherMat  = MAT_NONE;
        uint32_t mask      = 0;
        float    aux       = 0.0f;
        float    aoDist    = 1.0f;  // Scene distance slightly above the surface (only valid when seamDist < AO_RANGE)
        Vec3     posLocal  = {};
        Vec3     normalLoc = {};
        Vec3     normalCam = {};
    };

    struct PartEval {
        float   d        = 1e6f;
        float   d2       = 1e6f;   // Closest DIFFERENT material distance for analytic AA seam ink!
        uint8_t mat      = MAT_NONE;
        uint8_t mat2     = MAT_NONE;
        float   aux      = 0.0f;
    };

    MiniPool pool_{4};

    float pxPerUnit_ = 72.0f;
    float invPxPerUnit_ = 1.0f / 72.0f;
    float centerX_ = 100.0f;
    float centerY_ = 112.0f;

    Mat3 camToLocal_{};
    Mat3 localToCam_{};
    Vec3 rootOffsetCam_{};
    Vec3 rayDirLocal_{0, 0, -1};
    Vec3 lightDirLocal_{};

    ShuPose pose_{};
    BeanId bean_ = BeanId::Shu;
    float invSqY_ = 1.0f;
    float invStXZ_ = 1.0f;
    float scaleComp_ = 1.0f;
    float longAmt_ = 0.0f;
    float waistCos_ = 1.0f;
    float waistSin_ = 0.0f;
    float hornForkK_ = 0.068f;
    int   numSpikes_ = 3;

    Vec3 pHead_{}, pMid_{}, pRump_{}, pTailTip_{};
    Vec3 hornBaseL_{}, hornMidL_{}, hornTipL_{}, hornFwdL_{};
    Vec3 hornBaseR_{}, hornMidR_{}, hornTipR_{}, hornFwdR_{};

    Mat3 rightBeadBasis_{};
    Vec3 rightBeadCenter_{};
    Vec3 nianBeadCenter_{};

    Mat3 leftCordBasis_{};
    Vec3 leftCordCenter_{};
    Vec3 leftTagAnchor_{};
    Mat3 leftTagBasis_{};
    Vec3 lingGourdCenter_{};
    Mat3 lingGourdBasis_{};

    Vec3 footC_[4]{};
    Vec3 footR_[4]{};
    Vec3 tailAnchor_{};
    Mat3 tailBasis_{};
    Vec2  trailAnchor_{};
    Vec2  trailDir_{1.0f, 0.0f};
    Vec2  trailPerp_{0.0f, 1.0f};
    float trailLenScale_ = 1.0f;
    float trailVis_ = 1.0f;
    Vec2  lingBubbleAnc_{};
    Vec2  lingBubbleDir_{0.0f, -1.0f};
    float lingBubbleVis_ = 0.0f;
    Vec2  lingBubbleCenter_{};
    float lingBubbleRad_ = 0.0f;
    float duskSpiritX_[2]{};
    float duskSpiritY_[2]{};
    float duskSpiritS_[2]{0.128f, 0.128f};

    Vec3  allSphereCam_{};
    float allSphereRad_ = 1.5f;
    float charScreenCx_ = 100.0f, charScreenCy_ = 100.0f, charScreenRad_ = 90.0f;

    Vec3  partSphCam_[NUM_PARTS]{};
    float partSphRad_[NUM_PARTS]{};
    float partPadRad_[NUM_PARTS]{};
    float partPadRadSq_[NUM_PARTS]{};
    float zBackAll_ = 0.0f;                // camera depth behind every part

    // Per-frame constants of the 8-lane SDFs
    float   stepScale_ = 1.0f;   // ray length that is safe per unit of returned distance along the view direction
    Capsule8 bodyCap_[3]{};
    Capsule8 hornCap_[2][3]{};
    Capsule8 tailCap_[3]{};
    Capsule8 nianTailFlame_{};
    Capsule8 nianCordCap_{};
    Capsule8 lingStrapCap_[3]{};
    Capsule8 lingTasselCap_{};
    Dorsal8  spike_[4]{};

    int bufW_ = 0, bufH_ = 0;
    std::vector<Block>   blocks_;
    std::vector<uint8_t> hitMask_;
    std::vector<uint8_t> matBuf_;
    std::vector<float>   alphaBuf_;
    std::vector<float>   depthBuf_;
    std::vector<float>   aaNear_, aaFar_;  // depth window that sub-pixel rays of a silhouette pixel must search
    std::vector<Vec3>    posBuf_;
    std::vector<Vec3>    normBuf_;
    std::vector<Color3>  colBuf_;
    std::vector<Color3>  colSnap_;
    std::vector<float>   minDistPx_;

    ShuPose    bodyPose_{};          // pose / options the cached body buffers were raymarched with
    RenderOpts bodyOpts_{};
    bool       bodyValid_ = false;

    bool       compValid_    = false;
    uint64_t   compSurfGen_  = 0;
    uint8_t*   compOutPtr_   = nullptr;
    uint8_t    compAlphaByte_ = 0;
    float      compBounceY_  = 0.0f;
    float      compLongBean_ = 0.0f;
    bool       compShadow_   = false;
    bool       compRGBA_     = false;

    std::vector<uint8_t> sleepBaseBuf_;
    bool       sleepBaseValid_ = false;
    uint64_t   sleepSurfGen_   = 0;
    uint8_t*   sleepOutPtr_    = nullptr;
    uint8_t    sleepAlphaByte_ = 0;
    float      sleepBounceY_   = 0.0f;
    float      sleepLongBean_  = 0.0f;
    bool       sleepShadow_    = false;
    bool       sleepHasProp_   = false;
    bool       sleepHasBubble_ = false;
    float      sleepFxZzz_     = 0.0f;
    float      sleepYaw_       = 0.0f;
    int        prevZzzRect_[3][4]{};
    bool       prevZzzValid_[3]{};

    // True when the cached raymarch is still within bodyReuseTolPx of the requested pose.
    // Always compared against the last RENDERED pose, so the error cannot build up over time.
    bool canReuseBody(const ShuPose& p, const RenderOpts& o) const {
        if (!bodyValid_ || o.bodyReuseTolPx <= 0.0f) return false;
        const ShuPose& b = bodyPose_;
        const RenderOpts& c = bodyOpts_;
        if (o.bean != c.bean || o.width != c.width || o.height != c.height || o.scale != c.scale ||
            o.cameraElevDeg != c.cameraElevDeg || o.stickerBorder != c.stickerBorder) return false;
        if (std::fabs(o.subpixelX - c.subpixelX) > 0.02f || std::fabs(o.subpixelY - c.subpixelY) > 0.02f) return false;
        if (p.expr != b.expr || std::fabs(p.eyeOpen - b.eyeOpen) > 0.01f || std::fabs(p.lookX - b.lookX) > 0.01f ||
            std::fabs(p.lookY - b.lookY) > 0.01f || std::fabs(p.blush - b.blush) > 0.01f) return false;
        auto ad = [](float x, float y) { return std::fabs(x - y); };
        // Conservative visual-tolerance heuristic (character units) for surface displacement
        float mv = 1.2f * ad(p.squashY, b.squashY) + 0.9f * ad(p.stretchXZ, b.stretchXZ)
                 + 1.0f * std::fabs(wrapAngle(p.yaw - b.yaw)) + 1.2f * ad(p.pitch, b.pitch) + 1.2f * ad(p.roll, b.roll)
                 + ad(p.bounceY, b.bounceY) + 2.0f * ad(p.longBean, b.longBean)
                 + 0.65f * ad(p.tailWag, b.tailWag) + 0.60f * ad(p.tailLift, b.tailLift)
                 + 0.7f * ad(p.hornWiggle, b.hornWiggle) + 0.3f * ad(p.fxRainbow, b.fxRainbow);
        float ft = std::max({lengthSq(p.footFL - b.footFL), lengthSq(p.footFR - b.footFR),
                             lengthSq(p.footBL - b.footBL), lengthSq(p.footBR - b.footBR)});
        return (mv + std::sqrt(ft)) * pxPerUnit_ < o.bodyReuseTolPx;
    }

    static uint8_t toByte(float v) {
        int iv = static_cast<int>(std::lround(clampf(v, 0.0f, 1.0f) * 255.0f));
        return static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    }

    void ensureBuffers(int W, int H) {
        if (W == bufW_ && H == bufH_) return;
        size_t n = static_cast<size_t>(W) * H;
        size_t cn = static_cast<size_t>((W + 3) >> 2) * ((H + 3) >> 2);
        blocks_.resize(cn);
        hitMask_.resize(n);
        matBuf_.resize(n);
        alphaBuf_.resize(n);
        depthBuf_.resize(n);
        aaNear_.resize(n);
        aaFar_.resize(n);
        posBuf_.resize(n);
        normBuf_.resize(n);
        colBuf_.resize(n);
        colSnap_.resize(n);
        minDistPx_.resize(n);
        bufW_ = W;
        bufH_ = H;
    }

    void prepareFrame(const ShuPose& pose, const RenderOpts& opts) {
        pose_ = pose;
        bean_ = opts.bean;
        const bool isNian = (bean_ == BeanId::Nian);
        const bool isDusk = (bean_ == BeanId::Dusk);
        const bool isLing = (bean_ == BeanId::Ling);
        const bool isSuiTwin = (isNian || isDusk);
        longAmt_ = clampf(pose.longBean, 0.0f, 1.0f);

        // Reserve extra horizontal clearance for Nian/Dusk/Ling extended tails, hip gourd & sleep props across all yaw angles
        const float unitFactor = (isSuiTwin || isLing) ? 0.315f : 0.35f;
        float baseUnit = std::min(opts.width, opts.height) * unitFactor * opts.scale;
        if (longAmt_ > 0.01f) {
            baseUnit *= lerpf(1.0f, 0.75f, longAmt_);
        }
        pxPerUnit_ = std::max(16.0f, baseUnit);
        invPxPerUnit_ = 1.0f / pxPerUnit_;
        centerX_ = opts.width * 0.50f + opts.subpixelX;
        centerY_ = opts.height * lerpf(0.69f, 0.81f, longAmt_) + opts.subpixelY;

        float elev = opts.cameraElevDeg * DEG2RAD;
        Mat3 camRot = Mat3::rotX(elev);
        Mat3 charToWorld = Mat3::fromEulerYXZ(pose.yaw, -pose.pitch, pose.roll);
        localToCam_ = Mat3::mul(camRot, charToWorld);
        camToLocal_ = {
            {localToCam_.c0.x, localToCam_.c1.x, localToCam_.c2.x},
            {localToCam_.c0.y, localToCam_.c1.y, localToCam_.c2.y},
            {localToCam_.c0.z, localToCam_.c1.z, localToCam_.c2.z}
        };
        rootOffsetCam_ = camRot.mul({0.0f, pose.bounceY, 0.0f});
        rayDirLocal_ = normalize(camToLocal_.mul({0.0f, 0.0f, -1.0f}));

        Vec3 lightCam = normalize(Vec3{-0.40f, 0.72f, 0.57f});
        lightDirLocal_ = normalize(camToLocal_.mul(lightCam));

        float sqY = clampf(pose.squashY, 0.65f, 1.45f);
        float stXZ = clampf(pose.stretchXZ, 0.70f, 1.40f);
        invSqY_ = 1.0f / sqY;
        invStXZ_ = 1.0f / stXZ;
        scaleComp_ = std::min(sqY, stXZ);

        // ---- Spine ----
        float wag = pose.tailWag;
        float tLift = pose.tailLift;
        Vec3 p0Norm{0.0f, 0.47f,  0.26f};
        Vec3 p1Norm{0.0f, 0.45f, -0.05f};
        Vec3 p2Norm{wag * 0.14f, 0.41f + tLift * 0.08f, -0.45f};
        Vec3 p3Norm{wag * 0.34f, 0.49f + tLift * 0.22f, -0.82f};

        Vec3 p0Long{0.0f, 1.46f,  0.14f};
        Vec3 p1Long{0.0f, 0.92f,  0.10f};
        Vec3 p2Long{wag * 0.08f, 0.40f, -0.02f};
        Vec3 p3Long{wag * 0.26f, 0.27f + tLift * 0.12f, -0.64f};

        pHead_    = lerp3(p0Norm, p0Long, longAmt_);
        pMid_     = lerp3(p1Norm, p1Long, longAmt_);
        pRump_    = lerp3(p2Norm, p2Long, longAmt_);
        pTailTip_ = lerp3(p3Norm, p3Long, longAmt_);

        // Rigid 2D spine-frame rotation (0 deg at rest -> ~71 deg upright in Long Bean) so waist sash & flank markings follow the torso!
        if (longAmt_ > 1e-4f) {
            float spZ = lerpf(0.40f, 0.12f, longAmt_);
            float spY = lerpf(0.04f, 0.52f, longAmt_);
            float waistRot = std::atan2(spY, spZ) - std::atan2(0.04f, 0.40f);
            waistCos_ = std::cos(waistRot);
            waistSin_ = std::sin(waistRot);
        } else {
            waistCos_ = 1.0f;
            waistSin_ = 0.0f;
        }

        // Precompute body SDF capsules early so Ling's braided gourd strap can project flush onto the exact plush skin!
        float rMid  = lerpf(0.455f, 0.450f, longAmt_);
        float rRump = lerpf(0.285f, 0.395f, longAmt_);
        bodyCap_[0] = Capsule8(pHead_, pMid_, 0.460f, rMid);
        bodyCap_[1] = Capsule8(pMid_, pRump_, rMid, rRump);
        bodyCap_[2] = Capsule8(pRump_, pTailTip_, lerpf(0.285f, 0.300f, longAmt_), 0.110f);

        // ---- Horns ----
        float hw = pose.hornWiggle;
        Vec3 hOff = pHead_ - p0Norm;

        if (isLing) {
            // Ling Bean: plump bilobed heart-leaf cloud horns with clear top V-notch in Front 0° (zero horn ornaments! Ref 004505/004556)
            hornBaseL_ = hOff + Vec3{ 0.25f, 0.72f, 0.25f};
            hornMidL_  = hOff + Vec3{ 0.41f + hw * 0.14f, 0.89f, 0.18f};
            hornTipL_  = hOff + Vec3{ 0.53f + hw * 0.22f, 1.02f, 0.10f};
            hornFwdL_  = hOff + Vec3{ 0.28f + hw * 0.10f, 1.01f, 0.37f};

            hornBaseR_ = hOff + Vec3{-0.25f, 0.72f, 0.25f};
            hornMidR_  = hOff + Vec3{-0.41f + hw * 0.14f, 0.89f, 0.18f};
            hornTipR_  = hOff + Vec3{-0.53f + hw * 0.22f, 1.02f, 0.10f};
            hornFwdR_  = hOff + Vec3{-0.28f + hw * 0.10f, 1.01f, 0.37f};
        } else if (isSuiTwin) {
            // Nian & Dusk Bean: bold, proudly bifurcated V-crown 2-prong dragon horns!
            // Dusk splays her front prong slightly further outward/lower so the 2-prong V-notch reads cleanly dead-front!
            const float fwdX = isDusk ? 0.54f : 0.49f;
            const float fwdY = isDusk ? 0.99f : 1.03f;
            const float fwdZ = isDusk ? 0.48f : 0.47f;
            hornBaseL_ = hOff + Vec3{ 0.25f, 0.72f,  0.26f};
            hornMidL_  = hOff + Vec3{ 0.42f + hw * 0.14f, 0.93f,  0.16f};
            hornTipL_  = hOff + Vec3{ 0.54f + hw * 0.24f, 1.14f,  0.06f};
            hornFwdL_  = hOff + Vec3{ fwdX + hw * 0.12f, fwdY,  fwdZ};

            hornBaseR_ = hOff + Vec3{-0.25f, 0.72f,  0.26f};
            hornMidR_  = hOff + Vec3{-0.42f + hw * 0.14f, 0.93f,  0.16f};
            hornTipR_  = hOff + Vec3{-0.54f + hw * 0.24f, 1.14f,  0.06f};
            hornFwdR_  = hOff + Vec3{-fwdX + hw * 0.12f, fwdY,  fwdZ};
        } else {
            // Shu Bean: slender upward-sweeping horns with cute forward nub
            hornBaseL_ = hOff + Vec3{ 0.24f, 0.74f,  0.28f};
            hornMidL_  = hOff + Vec3{ 0.41f + hw * 0.15f, 0.94f,  0.24f};
            hornTipL_  = hOff + Vec3{ 0.54f + hw * 0.26f, 1.13f,  0.18f};
            hornFwdL_  = hOff + Vec3{ 0.38f + hw * 0.10f, 0.95f,  0.46f};

            hornBaseR_ = hOff + Vec3{-0.24f, 0.74f,  0.28f};
            hornMidR_  = hOff + Vec3{-0.41f + hw * 0.15f, 0.94f,  0.24f};
            hornTipR_  = hOff + Vec3{-0.54f + hw * 0.26f, 1.13f,  0.18f};
            hornFwdR_  = hOff + Vec3{-0.38f + hw * 0.10f, 0.95f,  0.46f};
        }

        Vec3 rHornDir = normalize(hornMidR_ - hornBaseR_);
        rightBeadBasis_ = Mat3::basisFromAxis(rHornDir, {0, 0, 1});
        rightBeadCenter_ = hornBaseR_ + rHornDir * 0.135f;

        Vec3 lHornDir = normalize(hornMidL_ - hornBaseL_);
        leftCordBasis_ = Mat3::basisFromAxis(lHornDir, {0, 0, 1});
        leftCordCenter_ = hornBaseL_ + lHornDir * 0.142f;

        float swayOut = isSuiTwin
            ? (lerpf(0.18f, 0.07f, longAmt_) + clampf(pose.bounceY * 0.45f + std::fabs(pose.hornWiggle) * 1.0f, 0.0f, 0.24f))
            : (0.42f + clampf(pose.bounceY * 0.55f + std::fabs(pose.hornWiggle) * 1.2f, 0.0f, 0.28f));
        float swayBack = isSuiTwin
            ? (0.07f + clampf(pose.fxRainbow * 0.45f + pose.bounceY * 0.35f, 0.0f, 0.40f))
            : (0.28f + clampf(pose.fxRainbow * 0.42f + pose.bounceY * 0.38f, 0.0f, 0.40f));
        Vec3 tagDown = normalize(Vec3{std::sin(swayOut), -std::cos(swayOut) * std::cos(swayBack), -std::sin(swayBack)});
        Vec3 tagWidthZ = normalize(cross(Vec3{1.0f, 0.0f, 0.0f}, tagDown));
        Vec3 tagNormal = normalize(cross(tagDown, tagWidthZ));
        Vec3 lingStrapP0{}, lingStrapP1{}, lingStrapP2{}, lingTasselBot{};
        if (isLing) {
            // Project 4 meridian points onto the EXACT evalBody8 == 0 plush skin via 1 fast 8-lane SIMD pass!
            // Rotates smoothly with waistCos_/waistSin_ from over-the-shoulder rest strap -> horizontal Long Bean waist wrap!
            Vec3 cSpine = lerp3(Vec3{0.0f, 0.43f, -0.33f}, Vec3{0.0f, 0.65f, 0.02f}, longAmt_);
            static constexpr float STRAP_ANG[4] = {0.26f, 0.80f, 1.32f, 1.66f};
            Vec3 sDir[4];
            float dxArr[8] = {}, dyArr[8] = {}, dzArr[8] = {};
            float rArr[8]  = {0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f, 0.65f};
            for (int i = 0; i < 4; ++i) {
                float dx  = std::sin(STRAP_ANG[i]);
                float dy0 = std::cos(STRAP_ANG[i]);
                sDir[i]   = normalize(Vec3{dx, dy0 * waistCos_, -dy0 * waistSin_});
                dxArr[i]  = sDir[i].x; dyArr[i] = sDir[i].y; dzArr[i] = sDir[i].z;
            }
            F8 r8 = F8::load(rArr), dx8 = F8::load(dxArr), dy8 = F8::load(dyArr), dz8 = F8::load(dzArr);
            for (int it = 0; it < 7; ++it) {
                V8 q8{F8(cSpine.x) + dx8 * r8, F8(cSpine.y) + dy8 * r8, F8(cSpine.z) + dz8 * r8};
                r8 = max8(F8(0.10f), r8 - evalBody8(q8) * F8(0.95f));
            }
            r8.store(rArr);
            Vec3 sPt[4];
            for (int i = 0; i < 4; ++i) sPt[i] = cSpine + sDir[i] * (rArr[i] + 0.004f);

            // Seat oblique amber wine gourd snugly against left-hip skin (zero Top-view air gap + bold Front 0° peek!)
            lingGourdCenter_ = sPt[3] + Vec3{lerpf(0.116f, 0.108f, longAmt_), -0.005f, 0.0f};
            float gSwayOut = lerpf(0.24f, 0.14f, longAmt_) + clampf(pose.bounceY * 0.30f + std::fabs(pose.tailWag) * 0.22f, 0.0f, 0.20f);
            Vec3 gUp = normalize(Vec3{-std::sin(gSwayOut) * 0.85f, 0.74f, lerpf(0.66f, 0.14f, longAmt_)});
            Vec3 gOut = normalize(cross(gUp, Vec3{0.0f, 0.0f, 1.0f}));
            Vec3 gTan = normalize(cross(gOut, gUp));
            lingGourdBasis_ = {gOut, gUp, gTan};

            // Slim flush braided bronze cord hugging exact plush body surface into the gourd waist knot!
            lingStrapP0 = sPt[0];
            lingStrapP1 = sPt[1];
            lingStrapP2 = sPt[2];
            lingStrapCap_[0] = Capsule8(lingStrapP0, lingStrapP1, 0.018f, 0.019f);
            lingStrapCap_[1] = Capsule8(lingStrapP1, lingStrapP2, 0.019f, 0.019f);
            lingStrapCap_[2] = Capsule8(lingStrapP2, lingGourdCenter_ - gOut * 0.032f + gUp * 0.010f, 0.019f, 0.017f);

            // Glossy blue round bead hanging cleanly at front-lower waist notch + slim golden silk tassel!
            nianBeadCenter_ = lingGourdCenter_ + gOut * 0.110f + Vec3{0.0f, -0.090f, 0.115f};
            nianCordCap_ = Capsule8(lingGourdCenter_ + gOut * 0.060f + Vec3{0.0f, -0.010f, 0.040f}, nianBeadCenter_, 0.015f, 0.014f);
            Vec3 tasselTop = nianBeadCenter_ + Vec3{0.0f, -0.038f, 0.0f};
            lingTasselBot  = nianBeadCenter_ + Vec3{0.030f * std::sin(gSwayOut) + 0.025f * pose.tailWag, -0.205f, -0.035f};
            lingTasselCap_ = Capsule8(tasselTop, lingTasselBot, 0.016f, 0.038f);
            leftTagBasis_  = lingGourdBasis_;
            leftTagAnchor_ = lingGourdCenter_;
        } else if (isSuiTwin) {
            // Yaw talisman face toward front (Nian ~16 deg; Dusk ~27 deg outward-forward so bold gold "Z" gleams non-mirrored in front & 3/4 views!)
            const float ct = isDusk ? 0.891f : 0.961f;
            const float st = isDusk ? 0.454f : 0.276f;
            Vec3 n2 = isDusk ? normalize(tagNormal * ct - tagWidthZ * st) : normalize(tagNormal * ct + tagWidthZ * st);
            Vec3 z2 = isDusk ? normalize(tagWidthZ * ct + tagNormal * st) : normalize(tagWidthZ * ct - tagNormal * st);
            leftTagBasis_ = {n2, -tagDown, z2};
            // Seat bead/knot cleanly on outer horn base with a crisp visible cord stem above tag!
            nianBeadCenter_ = hornBaseL_ + lHornDir * 0.14f + Vec3{isDusk ? 0.165f : 0.155f, -0.055f, isDusk ? 0.032f : 0.015f};
            leftTagAnchor_ = nianBeadCenter_ + tagDown * (isDusk ? 0.118f : 0.138f);
            nianCordCap_ = Capsule8(nianBeadCenter_, leftTagAnchor_ + tagDown * 0.025f, 0.016f, 0.014f);
        } else {
            leftTagBasis_ = {tagNormal, -tagDown, tagWidthZ};
            leftTagAnchor_ = leftCordCenter_ + Vec3{0.125f, -0.056f, -0.036f};
        }

        // ---- 4 Low Tucked Cushion Feet ----
        Vec3 flNorm = Vec3{ 0.29f, 0.066f,  0.23f} + pose.footFL;
        Vec3 frNorm = Vec3{-0.29f, 0.066f,  0.23f} + pose.footFR;
        Vec3 blNorm = Vec3{ 0.22f, 0.062f, -0.25f} + pose.footBL;
        Vec3 brNorm = Vec3{-0.22f, 0.062f, -0.25f} + pose.footBR;

        // Nian & Dusk LongStretch: widen & protrude front paws so they clearly read as stubby chest arms!
        Vec3 flLong = isDusk ? Vec3{ 0.32f, 1.00f, 0.47f} : (isNian ? Vec3{ 0.29f, 0.99f, 0.43f} : Vec3{ 0.22f, 1.09f, 0.46f});
        Vec3 frLong = isDusk ? Vec3{-0.32f, 1.00f, 0.47f} : (isNian ? Vec3{-0.29f, 0.99f, 0.43f} : Vec3{-0.22f, 1.09f, 0.46f});
        Vec3 blLong{ 0.25f, 0.066f, 0.12f};
        Vec3 brLong{-0.25f, 0.066f, 0.12f};

        footC_[0] = lerp3(flNorm, flLong, longAmt_);
        footC_[1] = lerp3(frNorm, frLong, longAmt_);
        footC_[2] = lerp3(blNorm, blLong, longAmt_);
        footC_[3] = lerp3(brNorm, brLong, longAmt_);

        const float duskArmPlump = isDusk ? lerpf(1.0f, 1.16f, longAmt_) : 1.0f;
        footR_[0] = {0.118f * duskArmPlump, 0.068f * duskArmPlump, 0.126f * duskArmPlump};
        footR_[1] = {0.118f * duskArmPlump, 0.068f * duskArmPlump, 0.126f * duskArmPlump};
        footR_[2] = {0.102f, 0.064f, 0.110f};
        footR_[3] = {0.102f, 0.064f, 0.110f};

        // ---- Tail Anchor ----
        tailAnchor_ = pTailTip_;
        Vec3 tailBackDir = normalize(pTailTip_ - pRump_);
        Vec3 tFwd = -tailBackDir;
        Vec3 tRight = normalize(cross(Vec3{0, 1, 0}, tFwd));
        Vec3 tUp = normalize(cross(tFwd, tRight));
        tailBasis_ = {tRight, tUp, tFwd};

        // ---- 8-lane SDF constants ----
        hornForkK_ = isSuiTwin ? 0.042f : (isLing ? 0.036f : 0.068f);
        auto setHorn = [isSuiTwin, isLing](Capsule8* c, const Vec3& base, const Vec3& mid, const Vec3& tip, const Vec3& fwd) {
            if (isLing) {
                c[0] = Capsule8(base, mid, 0.180f, 0.148f);
                c[1] = Capsule8(mid, tip, 0.148f, 0.084f);
                c[2] = Capsule8(lerp3(base, mid, 0.18f), fwd, 0.142f, 0.068f);
            } else if (isSuiTwin) {
                c[0] = Capsule8(base, mid, 0.172f, 0.112f);
                c[1] = Capsule8(mid, tip, 0.112f, 0.032f);
                c[2] = Capsule8(lerp3(base, mid, 0.16f), fwd, 0.132f, 0.030f);
            } else {
                c[0] = Capsule8(base, mid, 0.158f, 0.104f);
                c[1] = Capsule8(mid, tip, 0.104f, 0.028f);
                c[2] = Capsule8(lerp3(base, mid, 0.32f), fwd, 0.110f, 0.036f);
            }
        };
        setHorn(hornCap_[0], hornBaseL_, hornMidL_, hornTipL_, hornFwdL_);
        setHorn(hornCap_[1], hornBaseR_, hornMidR_, hornTipR_, hornFwdR_);
        if (isLing) {
            // Ling Bean: wide twin-lobe butterfly/swallowtail cloud fin with deep crisp V-cleft (Ref 004505/004511/004608)!
            tailCap_[0] = Capsule8({0.0f, 0.04f, -0.10f}, {0.0f, 0.16f, -0.25f}, 0.112f, 0.102f);
            tailCap_[1] = Capsule8({0.0f, 0.16f, -0.25f}, {0.0f, 0.37f, -0.37f}, 0.102f, 0.056f);
            tailCap_[2] = Capsule8({0.0f, 0.00f, -0.13f}, {0.0f, -0.09f, -0.38f}, 0.098f, 0.058f);
            nianTailFlame_ = Capsule8({0.0f, -0.08f, -0.33f}, {0.0f, -0.13f, -0.45f}, 0.058f, 0.036f);
        } else if (isNian) {
            // Twin up-back sweeping crimson flame peaks (no crab-claw inward hook!)
            tailCap_[0] = Capsule8({0.0f, 0.05f, -0.13f}, {0.0f, 0.16f, -0.30f}, 0.140f, 0.100f);
            tailCap_[1] = Capsule8({0.0f, 0.16f, -0.30f}, {0.0f, 0.34f, -0.40f}, 0.100f, 0.044f);
            tailCap_[2] = Capsule8({0.0f, 0.30f, -0.38f}, {0.0f, 0.43f, -0.44f}, 0.046f, 0.015f);
            nianTailFlame_ = Capsule8({0.0f, 0.11f, -0.16f}, {0.0f, 0.30f, -0.21f}, 0.084f, 0.019f);
        } else if (isDusk) {
            // Dusk Bean: curled jade-teal cloud-scroll tuft + pointed upper-back flame crest (Ref 212957 & 213026)!
            tailCap_[0] = Capsule8({0.0f, 0.05f, -0.14f}, {0.0f, 0.16f, -0.32f}, 0.138f, 0.098f);
            tailCap_[1] = Capsule8({0.0f, 0.16f, -0.32f}, {0.0f, 0.32f, -0.39f}, 0.098f, 0.046f);
            tailCap_[2] = Capsule8({0.0f, 0.30f, -0.38f}, {0.0f, 0.35f, -0.28f}, 0.046f, 0.020f);
            nianTailFlame_ = Capsule8({0.0f, 0.17f, -0.26f}, {0.0f, 0.39f, -0.44f}, 0.078f, 0.018f);
        } else {
            tailCap_[0] = Capsule8({0.0f, 0.05f, -0.14f}, {0.0f, 0.16f, -0.32f}, 0.135f, 0.095f);
            tailCap_[1] = Capsule8({0.0f, 0.16f, -0.32f}, {0.0f, 0.30f, -0.39f}, 0.095f, 0.048f);
            tailCap_[2] = Capsule8({0.0f, 0.30f, -0.39f}, {0.0f, 0.34f, -0.29f}, 0.048f, 0.022f);
        }
        Vec2 tri[4][3];
        spikeTriangles(tri);
        numSpikes_ = isSuiTwin ? 4 : 3;
        spike_[0] = Dorsal8(tri[0][0], tri[0][1], tri[0][2], isSuiTwin ? 0.062f : (isLing ? 0.104f : 0.074f), isLing ? 0.011f : 0.008f, isLing ? 0.025f : 0.020f);
        spike_[1] = Dorsal8(tri[1][0], tri[1][1], tri[1][2], isSuiTwin ? 0.066f : (isLing ? 0.088f : 0.078f), isLing ? 0.010f : 0.008f, isLing ? 0.024f : 0.020f);
        spike_[2] = Dorsal8(tri[2][0], tri[2][1], tri[2][2], isSuiTwin ? 0.058f : (isLing ? 0.080f : 0.070f), isLing ? 0.010f : 0.008f, isLing ? 0.022f : 0.019f);
        if (isSuiTwin) {
            spike_[3] = Dorsal8(tri[3][0], tri[3][1], tri[3][2], 0.046f, 0.007f, 0.016f);
        }
        // Distances are scaled by the smallest body scale, but along the view ray the squash is usually far milder
        stepScale_ = 1.0f / (scaleComp_ * length(Vec3{rayDirLocal_.x * invStXZ_, rayDirLocal_.y * invSqY_, rayDirLocal_.z * invStXZ_}));

        // ---- Camera-Space Bounding Spheres ----
        auto toCam = [&](const Vec3& pLoc) -> Vec3 {
            Vec3 q{pLoc.x * stXZ, pLoc.y * sqY, pLoc.z * stXZ};
            return localToCam_.mul(q) + rootOffsetCam_;
        };
        // Exact 3D-projected rump anchor & backward jet axis so Shu/Nian/Dusk/Ling trails
        // stay 100% attached to the bean's rump across full 360-degree turns (zero detachment or snapping!).
        Vec3 trailAncLoc = isLing
            ? (lerp3(pRump_, pTailTip_, 0.36f) + Vec3{0.0f, -0.02f, 0.0f})
            : (lerp3(pMid_, pRump_, 0.90f) + Vec3{0.0f, isDusk ? 0.02f : -0.04f, 0.0f});
        Vec3 trailAncCam = toCam(trailAncLoc);
        trailAnchor_ = {trailAncCam.x, trailAncCam.y};
        Vec3 backCam = localToCam_.mul(Vec3{0.0f, -0.04f, -1.0f});
        float backLen = std::hypot(backCam.x, backCam.y);
        if (backLen > 1e-4f) {
            trailDir_ = {backCam.x / backLen, backCam.y / backLen};
        } else {
            trailDir_ = {0.0f, -1.0f};
        }
        trailPerp_ = {-trailDir_.y, trailDir_.x};
        trailLenScale_ = lerpf(0.68f, 1.0f, clampf(backLen, 0.0f, 1.0f));
        // Tuck cleanly behind body when running dead-straight toward camera (prevents fire sliver peeking beside horn!)
        trailVis_ = smoothstep(-0.92f, -0.74f, backCam.z);
        if (isLing) {
            // 3D-projected nose/upper-lip anchor + steep camera-space UPWARD-FORWARD lift (clears open pink mouth & wine jar! Ref 004520)
            Vec3 mouthCam = toCam(pHead_ + Vec3{0.0f, -0.072f, 0.500f});
            lingBubbleAnc_ = {mouthCam.x, mouthCam.y};
            Vec3 fwdCam = localToCam_.mul(Vec3{0.0f, 0.24f, 1.0f});
            float upY = std::max(fwdCam.y + 0.68f, 0.58f);
            float dLen = std::hypot(fwdCam.x, upY);
            if (dLen > 1e-4f) {
                lingBubbleDir_ = {fwdCam.x / dLen, upY / dLen};
            } else {
                lingBubbleDir_ = {0.26f, 0.96f};
            }
            lingBubbleVis_ = smoothstep(-0.18f, 0.12f, fwdCam.z);
        } else {
            lingBubbleVis_ = 0.0f;
        }
        float maxScale = std::max(sqY, stXZ);

        partSphCam_[0] = toCam(lerp3(Vec3{0.0f, 0.46f, -0.06f}, Vec3{0.0f, 0.85f, -0.04f}, longAmt_));
        partSphRad_[0] = lerpf(0.98f, 1.34f, longAmt_) * maxScale;

        partSphCam_[1] = toCam(hOff + Vec3{0.0f, isLing ? 0.92f : 0.96f, isLing ? 0.26f : 0.30f});
        partSphRad_[1] = (isSuiTwin ? 0.84f : (isLing ? 0.82f : 0.72f)) * maxScale;

        if (isLing) {
            partSphCam_[2] = toCam(nianBeadCenter_);
            partSphRad_[2] = 0.14f * maxScale;
        } else if (isSuiTwin) {
            partSphCam_[2] = toCam(nianBeadCenter_);
            partSphRad_[2] = 0.18f * maxScale;
        } else {
            partSphCam_[2] = toCam(rightBeadCenter_);
            partSphRad_[2] = 0.28f * maxScale;
        }

        if (isSuiTwin) {
            partSphCam_[3] = toCam(lerp3(Vec3{0.0f, 0.82f, -0.18f}, Vec3{0.0f, 0.92f, -0.34f}, longAmt_));
            partSphRad_[3] = lerpf(0.78f, 0.96f, longAmt_) * maxScale;
        } else {
            partSphCam_[3] = toCam(lerp3(Vec3{0.0f, 0.88f, isLing ? -0.02f : -0.10f}, Vec3{0.0f, 0.95f, -0.34f}, longAmt_));
            partSphRad_[3] = lerpf(isLing ? 0.74f : 0.64f, 0.94f, longAmt_) * maxScale;
        }

        // Exact per-frame bounding sphere around all 4 feet (fixes Shock/SkidBrake splayed foot clipping!)
        Vec3 footCenter = (footC_[0] + footC_[1] + footC_[2] + footC_[3]) * 0.25f;
        float footMaxR = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float rEll = std::max({footR_[i].x, footR_[i].y, footR_[i].z});
            footMaxR = std::max(footMaxR, length(footC_[i] - footCenter) + rEll);
        }
        partSphCam_[4] = toCam(footCenter);
        partSphRad_[4] = (footMaxR + 0.04f) * maxScale;

        partSphCam_[5] = toCam(tailAnchor_ + tailBasis_.mul(isSuiTwin ? Vec3{0.0f, 0.18f, -0.24f} : (isLing ? Vec3{0.0f, 0.12f, -0.26f} : Vec3{0.0f, 0.14f, -0.22f})));
        partSphRad_[5] = (isSuiTwin ? 0.56f : (isLing ? 0.59f : 0.48f)) * maxScale;

        if (isLing) {
            // Enclose full exterior 3-segment strap, larger oblique wine gourd + T-cork, and swaying golden tassel!
            Vec3 gTop = lingGourdCenter_ + lingGourdBasis_.c1 * 0.24f;
            Vec3 gBot = lingGourdCenter_ - lingGourdBasis_.c1 * 0.25f;
            Vec3 c6   = (lingStrapP0 + lingTasselBot) * 0.5f;
            float r6  = std::max({
                length(lingStrapP0 - c6) + 0.05f,
                length(lingStrapP1 - c6) + 0.05f,
                length(lingStrapP2 - c6) + 0.05f,
                length(gTop - c6) + 0.08f,
                length(gBot - c6) + 0.16f,
                length(lingTasselBot - c6) + 0.07f
            }) + 0.05f;
            partSphCam_[6] = toCam(c6);
            partSphRad_[6] = r6 * maxScale;
        } else if (isDusk) {
            // Enclose BOTH the left-horn collar ring (r=0.168) AND the full hanging crimson talisman tag!
            Vec3 pTop = leftCordCenter_;
            Vec3 pBot = leftTagAnchor_ + tagDown * 0.395f;
            Vec3 c6   = (pTop + pBot) * 0.5f;
            float r6  = std::max(length(pTop - c6) + 0.175f, length(pBot - c6) + 0.085f) + 0.025f;
            partSphCam_[6] = toCam(c6);
            partSphRad_[6] = r6 * maxScale;
        } else {
            partSphCam_[6] = toCam(leftTagAnchor_ + tagDown * (isSuiTwin ? 0.18f : 0.20f));
            partSphRad_[6] = (isSuiTwin ? 0.46f : 0.42f) * maxScale;
        }

        allSphereCam_ = toCam(lerp3(Vec3{0.0f, 0.56f, -0.08f}, Vec3{0.0f, 0.90f, -0.04f}, longAmt_));
        allSphereRad_ = lerpf(1.48f, 1.74f, longAmt_) * maxScale;

        charScreenCx_ = centerX_ + allSphereCam_.x * pxPerUnit_;
        charScreenCy_ = centerY_ - allSphereCam_.y * pxPerUnit_;
        charScreenRad_ = allSphereRad_ * pxPerUnit_;
    }

    // Scalar aux helpers (evaluated once per hit on horn/tail/tag to compute surface color patterns)
    float evalHornsSDF(const Vec3& q, float& outGradT) const {
        const bool isSuiTwin = (bean_ == BeanId::Nian || bean_ == BeanId::Dusk);
        const bool isLing = (bean_ == BeanId::Ling);
        const float rB = isLing ? 0.180f : (isSuiTwin ? 0.172f : 0.158f);
        const float rM = isLing ? 0.148f : (isSuiTwin ? 0.112f : 0.104f);
        const float rT = isLing ? 0.084f : (isSuiTwin ? 0.032f : 0.028f);
        const float rF0 = isLing ? 0.142f : (isSuiTwin ? 0.132f : 0.110f);
        const float rF1 = isLing ? 0.068f : (isSuiTwin ? 0.030f : 0.036f);
        const float forkU = isLing ? 0.18f : (isSuiTwin ? 0.16f : 0.32f);

        float tL1 = 0.0f, tL2 = 0.0f, tLF = 0.0f;
        float dLMain1 = sdTaperedCapsule(q, hornBaseL_, hornMidL_, rB, rM, &tL1);
        float dLMain2 = sdTaperedCapsule(q, hornMidL_,  hornTipL_, rM, rT, &tL2);
        float dLMain  = smin(dLMain1, dLMain2, 0.042f);
        float tLMain  = (dLMain1 < dLMain2) ? (tL1 * 0.54f) : (0.54f + tL2 * 0.46f);

        Vec3 forkL = lerp3(hornBaseL_, hornMidL_, forkU);
        float dLFwd = sdTaperedCapsule(q, forkL, hornFwdL_, rF0, rF1, &tLF);
        float dL = smin(dLMain, dLFwd, hornForkK_);

        float tR1 = 0.0f, tR2 = 0.0f, tRF = 0.0f;
        float dRMain1 = sdTaperedCapsule(q, hornBaseR_, hornMidR_, rB, rM, &tR1);
        float dRMain2 = sdTaperedCapsule(q, hornMidR_,  hornTipR_, rM, rT, &tR2);
        float dRMain  = smin(dRMain1, dRMain2, 0.042f);
        float tRMain  = (dRMain1 < dRMain2) ? (tR1 * 0.54f) : (0.54f + tR2 * 0.46f);

        Vec3 forkR = lerp3(hornBaseR_, hornMidR_, forkU);
        float dRFwd = sdTaperedCapsule(q, forkR, hornFwdR_, rF0, rF1, &tRF);
        float dR = smin(dRMain, dRFwd, hornForkK_);

        if (dL <= dR) {
            outGradT = (dLFwd < dLMain - 0.015f) ? ((isSuiTwin || isLing) ? tLF : 0.0f) : tLMain;
            return dL;
        } else {
            outGradT = (dRFwd < dRMain - 0.015f) ? ((isSuiTwin || isLing) ? tRF : 0.0f) : tRMain;
            return dR;
        }
    }

    // Snug cord + flat rectangular talisman tag (or Ling's 3D wine gourd + cork + tassel!)
    void evalLeftTagSDF(const Vec3& q, float& outD, uint8_t& outMat, float& outEdge) const {
        if (bean_ == BeanId::Ling) {
            // 3D gourd assembly uses smooth 3D shading (no flat-fabric dark border rim!)
            outD = 0.0f;
            outMat = MAT_TAG;
            outEdge = 1.0f;
            return;
        }
        float dCord = 1e6f;
        if (bean_ == BeanId::Nian) {
            Vec3 pa = q - nianCordCap_.a;
            float h = clampf(dot(pa, nianCordCap_.ba) * nianCordCap_.inv, 0.0f, 1.0f);
            dCord = length(pa - nianCordCap_.ba * h) - (nianCordCap_.ra + nianCordCap_.dr * h);
        } else if (bean_ == BeanId::Dusk) {
            Vec3 pc = leftCordBasis_.mulT(q - leftCordCenter_);
            float dRing = sdTorusY(pc, 0.148f, 0.020f);
            Vec3 pa = q - nianCordCap_.a;
            float h = clampf(dot(pa, nianCordCap_.ba) * nianCordCap_.inv, 0.0f, 1.0f);
            float dStem = length(pa - nianCordCap_.ba * h) - (nianCordCap_.ra + nianCordCap_.dr * h);
            dCord = std::min(dRing, dStem);
        } else {
            Vec3 pc = leftCordBasis_.mulT(q - leftCordCenter_);
            dCord = sdTorusY(pc, 0.144f, 0.018f);
        }

        Vec3 pt = leftTagBasis_.mulT(q - leftTagAnchor_);
        const float halfY = (bean_ == BeanId::Nian) ? 0.188f : ((bean_ == BeanId::Dusk) ? 0.194f : 0.228f);
        const float halfZ = (bean_ == BeanId::Nian || bean_ == BeanId::Dusk) ? 0.066f : 0.070f;
        pt.y += (halfY + 0.004f);
        float dTag = sdRoundBox(pt, {0.010f, halfY, halfZ}, 0.005f);

        if (dCord < dTag) {
            outD = dCord;
            outMat = MAT_CORD;
            outEdge = 0.0f;
        } else {
            outD = dTag;
            outMat = MAT_TAG;
            // Distance inward from the 2D rectangular perimeter of the fabric strip -> crisp AA border!
            float edgeY = (halfY + 0.005f) - std::fabs(pt.y);
            float edgeZ = (halfZ + 0.005f) - std::fabs(pt.z);
            outEdge = std::min(edgeY, edgeZ);
        }
    }

    // Dorsal spike triangles {a, b, apex} as (z, y)
    void spikeTriangles(Vec2 (&t)[4][3]) const {
        const bool isSuiTwin = (bean_ == BeanId::Nian || bean_ == BeanId::Dusk);
        const bool isLing = (bean_ == BeanId::Ling);
        if (longAmt_ < 0.02f) {
            // Root Spike 1 base cleanly inside crown; Ling extends forehead diamond crest forward between horns (Ref 004556)!
            t[0][0] = {isLing ? 0.54f : 0.31f, isLing ? 0.76f : 0.68f}; t[0][1] = {isLing ? -0.06f : -0.07f, 0.70f}; t[0][2] = {isLing ? 0.22f : 0.09f, isLing ? 1.15f : 1.12f};
            t[1][0] = { 0.08f, 0.70f}; t[1][1] = {-0.35f, 0.64f}; t[1][2] = {-0.17f, isLing ? 1.16f : 1.15f};
            t[2][0] = {-0.21f, 0.64f}; t[2][1] = {-0.62f, 0.50f}; t[2][2] = {-0.46f, isLing ? 1.00f : 0.99f};
            if (isSuiTwin) {
                t[3][0] = {-0.50f, 0.52f}; t[3][1] = {-0.78f, 0.40f}; t[3][2] = {-0.68f, 0.76f};
            }
        } else {
            const float L = longAmt_;
            // Circular-arc outward bulge during mid-transition prevents chord-lerped spikes from sinking into the back!
            const float arc = std::sin(L * PI);
            const float dzArc = -0.17f * arc;
            const float dyArc =  0.17f * arc;
            t[0][0] = {lerpf(isLing ? 0.54f : 0.32f, -0.22f, L) + dzArc * 0.45f, lerpf(isLing ? 0.76f : 0.77f, 1.42f, L) + dyArc * 0.45f};
            t[0][1] = {lerpf(isLing ? -0.06f : -0.07f, -0.25f, L) + dzArc * 0.45f, lerpf(0.78f, 1.08f, L) + dyArc * 0.45f};
            t[0][2] = {lerpf(isLing ? 0.22f : 0.09f, -0.56f, L) + dzArc,         lerpf(isLing ? 1.15f : 1.12f, 1.24f, L) + dyArc};
            t[1][0] = {lerpf( 0.08f, -0.24f, L) + dzArc * 0.45f, lerpf(0.78f, 1.12f, L) + dyArc * 0.45f};
            t[1][1] = {lerpf(-0.35f, -0.28f, L) + dzArc * 0.45f, lerpf(0.68f, 0.74f, L) + dyArc * 0.45f};
            t[1][2] = {lerpf(-0.17f, -0.60f, L) + dzArc,         lerpf(isLing ? 1.16f : 1.15f, 0.92f, L) + dyArc};
            t[2][0] = {lerpf(-0.21f, -0.27f, L) + dzArc * 0.45f, lerpf(0.70f, 0.78f, L) + dyArc * 0.45f};
            t[2][1] = {lerpf(-0.62f, -0.32f, L) + dzArc * 0.45f, lerpf(0.54f, 0.42f, L) + dyArc * 0.45f};
            t[2][2] = {lerpf(-0.46f, -0.58f, L) + dzArc,         lerpf(isLing ? 1.00f : 0.99f, 0.58f, L) + dyArc};
            if (isSuiTwin) {
                t[3][0] = {lerpf(-0.50f, -0.28f, L) + dzArc * 0.40f, lerpf(0.52f, 0.50f, L) + dyArc * 0.40f};
                t[3][1] = {lerpf(-0.78f, -0.46f, L) + dzArc * 0.40f, lerpf(0.40f, 0.30f, L) + dyArc * 0.40f};
                t[3][2] = {lerpf(-0.68f, -0.64f, L) + dzArc * 0.85f, lerpf(0.76f, 0.46f, L) + dyArc * 0.85f};
            }
        }
    }

    // Analytic side-swirl / wing-fold pattern on the tail (all tail SDF geometry lives strictly in evalTail8!)
    float evalTailSwirl(const Vec3& q) const {
        Vec3 pt = tailBasis_.mulT(q - tailAnchor_);
        if (bean_ == BeanId::Ling) {
            // Butterfly swallowtail cloud-fin creases fanning cleanly from root into the V-cleft + upper/lower wing pleats!
            float sideVis = smoothstep(0.03f, 0.10f, std::fabs(pt.x));
            Vec2 uv{pt.z, pt.y};
            float dCleft = sdSeg2D(uv, {-0.10f, 0.03f}, {-0.30f, 0.055f});
            float dUpper = sdSeg2D(uv, {-0.13f, 0.09f}, {-0.31f, 0.25f});
            float dLower = sdSeg2D(uv, {-0.14f, -0.01f}, {-0.33f, -0.06f});
            float dMin   = std::min({dCleft, dUpper * 1.15f, dLower * 1.15f});
            return (1.0f - smoothstep(0.010f, 0.025f, dMin)) * sideVis * 0.88f;
        }
        Vec2 sc{pt.z - (-0.175f), pt.y - 0.075f};
        float sr = length(sc);
        float sa = std::atan2(sc.y, sc.x);
        float spiralR = 0.028f + 0.020f * (sa + PI);
        float dSp1 = std::fabs(sr - spiralR);
        float dSp2 = std::fabs(sr - (spiralR + 0.125f));
        float dSp = std::min(dSp1, dSp2);
        float sideVis = smoothstep(0.05f, 0.12f, std::fabs(pt.x));
        float swLo = (bean_ != BeanId::Shu) ? 0.013f : 0.009f;
        float swHi = (bean_ != BeanId::Shu) ? 0.028f : 0.023f;
        return (1.0f - smoothstep(swLo, swHi, dSp))
             * smoothstep(0.022f, 0.048f, sr)
             * (1.0f - smoothstep(0.125f, 0.155f, sr))
             * sideVis;
    }

    // 1-call SIMD 3-tap forward-difference normal evaluated ONLY on the requested part
    // (shares exact geometry single-source-of-truth with the 8-lane raymarcher!)
    Vec3 calcNormalFast(const Vec3& p, uint8_t mat, float d0) const {
        constexpr float e = 0.0035f;
        const float qx = p.x * invStXZ_;
        const float qy = p.y * invSqY_;
        const float qz = p.z * invStXZ_;
        const V8 q{
            _mm256_setr_ps(qx + e * invStXZ_, qx, qx, qx, qx, qx, qx, qx),
            _mm256_setr_ps(qy, qy + e * invSqY_, qy, qy, qy, qy, qy, qy),
            _mm256_setr_ps(qz, qz, qz + e * invStXZ_, qz, qz, qz, qz, qz),
        };
        float d[8];
        evalPart8(partOf(mat), q).store(d);
        return normalize({d[0] - d0, d[1] - d0, d[2] - d0});
    }

    // ---- 8-lane distance evaluation (mirrors the scalar part SDFs above, q = squash-normalized local space) ----
    static constexpr float AO_RANGE  = 0.22f;
    static constexpr float AO_HEIGHT = 0.065f;
    static constexpr float AA_WINDOW_PX = 1.0f;

    F8 evalBody8(const V8& q) const {
        F8 frontWeight = smoothstep8(-0.35f, 0.35f, q.z) * F8(1.0f - longAmt_);
        F8 cheekWide = F8(1.0f) + F8(0.070f) * smoothstep8(0.58f, 0.12f, q.y) * frontWeight;
        V8 qs{q.x / cheekWide, q.y, q.z};
        F8 d = smin8(sdEllipsoid8(qs - pHead_, {0.505f, 0.450f, 0.480f}), bodyCap_[0].dist(qs), 0.18f);
        d = smin8(d, bodyCap_[1].dist(qs), 0.18f);
        d = smin8(d, bodyCap_[2].dist(qs), 0.15f);
        if (longAmt_ < 0.95f) {
            d = lerp8(smax8(d, F8(0.052f) - q.y, 0.13f), d, F8(longAmt_));
        }
        return d * F8(0.94f);
    }

    F8 evalHorn8(const V8& q, const Capsule8* c) const {
        return smin8(smin8(c[0].dist(q), c[1].dist(q), 0.042f), c[2].dist(q), hornForkK_);
    }

    F8 evalFeet8(const V8& q) const {
        F8 d = sdEllipsoid8(q - footC_[0], footR_[0]);
        for (int i = 1; i < 4; ++i) d = min8(d, sdEllipsoid8(q - footC_[i], footR_[i]));
        return d;
    }

    F8 evalTail8(const V8& q) const {
        V8 pt = mulT8(tailBasis_, q - tailAnchor_);
        if (bean_ == BeanId::Ling) {
            // Wide twin-lobe butterfly/swallowtail blue cloud fin with deep crisp central V-cleft!
            F8 dUpper = smin8(tailCap_[0].dist(pt), tailCap_[1].dist(pt), 0.044f);
            F8 dLower = smin8(tailCap_[2].dist(pt), nianTailFlame_.dist(pt), 0.038f);
            F8 d = smin8(dUpper, dLower, 0.016f);
            d = smin8(d, sdEllipsoid8(pt - Vec3{0.0f, 0.03f, -0.10f}, {0.110f, 0.092f, 0.105f}), 0.042f);
            V8 sym{abs8(pt.x), pt.y, pt.z};
            d = smin8(d, sdEllipsoid8(sym - Vec3{0.115f, 0.21f, -0.29f}, {0.068f, 0.118f, 0.125f}), 0.044f);
            d = smin8(d, sdEllipsoid8(sym - Vec3{0.105f, -0.06f, -0.31f}, {0.064f, 0.088f, 0.115f}), 0.040f);
            return d;
        }
        F8 dSweep = smin8(smin8(tailCap_[0].dist(pt), tailCap_[1].dist(pt), 0.055f), tailCap_[2].dist(pt), 0.040f);
        F8 d = smin8(sdEllipsoid8(pt - Vec3{0.0f, 0.03f, -0.13f}, {0.175f, 0.145f, 0.165f}), dSweep, 0.065f);
        d = smin8(d, sdEllipsoid8(pt - Vec3{0.0f, -0.02f, -0.26f}, {0.135f, 0.095f, 0.110f}), 0.055f);
        V8 sym{abs8(pt.x), pt.y, pt.z};
        d = smin8(d, sdEllipsoid8(sym - Vec3{0.105f, 0.060f, -0.18f}, {0.095f, 0.105f, 0.125f}), 0.055f);
        if (bean_ == BeanId::Nian || bean_ == BeanId::Dusk) {
            // Secondary up-back flame/scroll crest for Nian & Dusk!
            d = smin8(d, nianTailFlame_.dist(pt), 0.050f);
        }
        return d;
    }

    F8 evalCord8(const V8& q) const {
        if (bean_ == BeanId::Ling) {
            F8 dStrap = smin8(smin8(lingStrapCap_[0].dist(q), lingStrapCap_[1].dist(q), 0.018f),
                              lingStrapCap_[2].dist(q), 0.018f);
            F8 dWaist = sdTorusY8(mulT8(lingGourdBasis_, q - lingGourdCenter_), 0.074f, 0.019f);
            return min8(min8(dStrap, dWaist), nianCordCap_.dist(q));
        }
        if (bean_ == BeanId::Nian) {
            return nianCordCap_.dist(q);
        }
        if (bean_ == BeanId::Dusk) {
            F8 dRing = sdTorusY8(mulT8(leftCordBasis_, q - leftCordCenter_), 0.148f, 0.020f);
            return min8(dRing, nianCordCap_.dist(q));
        }
        return sdTorusY8(mulT8(leftCordBasis_, q - leftCordCenter_), 0.144f, 0.018f);
    }

    F8 evalTag8(const V8& q) const {
        if (bean_ == BeanId::Ling) {
            // Larger oblique double-bulb amber wine gourd + bold dark wooden T-cork + slim golden tassel!
            V8 pg = mulT8(lingGourdBasis_, q - lingGourdCenter_);
            F8 dTopBulb = sdEllipsoid8(pg - Vec3{0.0f,  0.085f, 0.0f}, {0.102f, 0.092f, 0.102f});
            F8 dBotBulb = sdEllipsoid8(pg - Vec3{0.0f, -0.112f, 0.0f}, {0.140f, 0.132f, 0.140f});
            F8 dGourd   = smin8(dTopBulb, dBotBulb, 0.026f);
            F8 dCorkStem = sdEllipsoid8(pg - Vec3{0.0f, 0.180f, 0.0f}, {0.026f, 0.032f, 0.026f});
            F8 dCorkCap  = sdEllipsoid8(pg - Vec3{0.0f, 0.214f, 0.0f}, {0.052f, 0.022f, 0.038f});
            F8 dCork     = smin8(dCorkStem, dCorkCap, 0.008f);
            F8 dTassel   = lingTasselCap_.dist(q);
            return min8(min8(dGourd, dCork), dTassel);
        }
        V8 pt = mulT8(leftTagBasis_, q - leftTagAnchor_);
        if (bean_ == BeanId::Nian) {
            pt.y = pt.y + F8(0.192f);
            return sdRoundBox8(pt, {0.010f, 0.188f, 0.066f}, 0.005f);
        }
        if (bean_ == BeanId::Dusk) {
            pt.y = pt.y + F8(0.198f);
            return sdRoundBox8(pt, {0.010f, 0.194f, 0.066f}, 0.005f);
        }
        pt.y = pt.y + F8(0.232f);
        return sdRoundBox8(pt, {0.010f, 0.228f, 0.070f}, 0.005f);
    }

    F8 evalPart8(int part, const V8& q) const {
        F8 d;
        switch (part) {
            case 0:  d = evalBody8(q); break;
            case 1:  d = min8(evalHorn8(q, hornCap_[0]), evalHorn8(q, hornCap_[1])); break;
            case 2:
                if (bean_ == BeanId::Ling) {
                    d = sdEllipsoid8(q - nianBeadCenter_, {0.048f, 0.048f, 0.048f});
                } else if (bean_ == BeanId::Nian) {
                    d = sdEllipsoid8(q - nianBeadCenter_, {0.088f, 0.082f, 0.088f});
                } else if (bean_ == BeanId::Dusk) {
                    d = sdEllipsoid8(q - nianBeadCenter_, {0.072f, 0.068f, 0.072f});
                } else {
                    d = sdBeadRing13x8(mulT8(rightBeadBasis_, q - rightBeadCenter_), 0.170f, 0.048f);
                }
                break;
            case 3:
                d = min8(min8(spike_[0].dist(q), spike_[1].dist(q)), spike_[2].dist(q));
                if (numSpikes_ > 3) d = min8(d, spike_[3].dist(q));
                break;
            case 4:  d = evalFeet8(q); break;
            case 5:  d = evalTail8(q); break;
            default: d = min8(evalCord8(q), evalTag8(q)); break;
        }
        return d * F8(scaleComp_);
    }

    F8 evalDist8(uint32_t parts, const V8& q) const {
        F8 best(1e6f);
        for (int i = 0; i < NUM_PARTS; ++i) {
            if (parts & (1u << i)) best = min8(best, evalPart8(i, q));
        }
        return best;
    }

    // Same distance, but skips parts whose bounding sphere is already farther away than the best part so far
    F8 evalCulled8(uint32_t parts, const V8& q, F8 camX, F8 camY, F8 camZ, int live) const {
        F8 best(1e6f);
        for (int i = 0; i < NUM_PARTS; ++i) {
            if (!(parts & (1u << i))) continue;
            F8 dx = camX - F8(partSphCam_[i].x), dy = camY - F8(partSphCam_[i].y), dz = camZ - F8(partSphCam_[i].z);
            F8 reach = best + F8(partSphRad_[i] + 0.15f);   // margin: a few parts poke slightly out of their sphere
            if (!(bits8(lt8(dx * dx + dy * dy + dz * dz, reach * reach)) & live)) continue;
            best = min8(best, evalPart8(i, q));
        }
        return best;
    }

    static int partOf(uint8_t mat) {
        switch (mat) {
            case MAT_HORN:  return 1;
            case MAT_BEAD:  return 2;
            case MAT_SPIKE: return 3;
            case MAT_FOOT:  return 4;
            case MAT_TAIL:  return 5;
            case MAT_CORD:
            case MAT_TAG:   return 6;
            default:        return 0;
        }
    }

    V8 toNormalized(const V8& p) const { return {p.x * F8(invStXZ_), p.y * F8(invSqY_), p.z * F8(invStXZ_)}; }

    // Rays in squash-normalized local space; t runs away from the camera starting at camera depth zOrigin
    struct Rays8 {
        V8 o;
        Vec3 d;
        V8 at(F8 t) const { return {o.x + F8(d.x) * t, o.y + F8(d.y) * t, o.z + F8(d.z) * t}; }
    };

    V8 camToLocal8(F8 x, F8 y, F8 z) const {
        F8 lx = x - F8(rootOffsetCam_.x), ly = y - F8(rootOffsetCam_.y), lz = z - F8(rootOffsetCam_.z);
        const Mat3& m = camToLocal_;
        return {lx * F8(m.c0.x) + ly * F8(m.c1.x) + lz * F8(m.c2.x),
                lx * F8(m.c0.y) + ly * F8(m.c1.y) + lz * F8(m.c2.y),
                lx * F8(m.c0.z) + ly * F8(m.c1.z) + lz * F8(m.c2.z)};
    }

    Rays8 makeRays(F8 x, F8 y, F8 zOrigin) const {
        return {toNormalized(camToLocal8(x, y, zOrigin)),
                {rayDirLocal_.x * invStXZ_, rayDirLocal_.y * invSqY_, rayDirLocal_.z * invStXZ_}};
    }

    // Radius of the cone that contains every ray of a 4x4 block (pixel centers 2.12 px, sub-pixel samples 2.47 px)
    float blockRadius() const { return 2.50f * invPxPerUnit_; }

    // Marches 8 block cones front to back. The threshold drops in stages: (0) nothing incl. outline near any ray,
    // (1) no surface near any ray, (2) the plain center ray, which finds the block's hit depth.
    void coneMarch8(int n, const float* cx, const float* cy, float outlinePad, Block* const* out) const {
        float ax[8] = {}, ay[8] = {};
        std::copy(cx, cx + n, ax);
        std::copy(cy, cy + n, ay);
        F8 X = F8::load(ax), Y = F8::load(ay);
        const float rad = blockRadius();
        // 0.90f keeps cone steps strictly conservative even on the steepest tapered horn capsule (|grad| <= 1.05)
        const F8 safe(0.90f * stepScale_);

        F8 zf(-1e6f), zb(1e6f);
        uint32_t parts = 0;
        for (int i = 0; i < NUM_PARTS; ++i) {
            F8 dx = X - F8(partSphCam_[i].x), dy = Y - F8(partSphCam_[i].y);
            float pr = partPadRad_[i] + rad;
            F8 rem = F8(pr * pr) - (dx * dx + dy * dy);
            F8 in = gt8(rem, F8(0.0f));
            if (!(bits8(in) & ((1 << n) - 1))) continue;
            parts |= 1u << i;
            F8 hc = sqrt8(max8(rem, F8(0.0f)));
            zf = sel8(in, max8(zf, F8(partSphCam_[i].z) + hc), zf);
            zb = sel8(in, min8(zb, F8(partSphCam_[i].z) - hc), zb);
        }
        int live = bits8(gt8(zf, zb)) & ((1 << n) - 1);
        if (!live) return;

        const Rays8 rays = makeRays(X, Y, zf);
        const F8 tMax = zf - zb;
        F8 t(0.0f), tOuter(0.0f), tNear(0.0f), minD(1e6f);
        F8 limit(rad + outlinePad);
        int stage0 = live, stage1 = 0, hits = 0, seen = 0;
        for (int step = 0; step < 40 && live; ++step) {
            F8 d = evalCulled8(parts, rays.at(t), X, Y, zf - t, live);
            F8 lm = maskFromBits8(live);
            minD = sel8(lm, min8(minD, d), minD);
            F8 room = d - limit;
            int close = bits8(lt8(room, sel8(maskFromBits8(stage0 | stage1), F8(0.015f), F8(0.005f)))) & live;
            int done = close & ~(stage0 | stage1);      // stage 2: the center ray itself touches the surface
            hits |= done;
            int up0 = close & stage0, up1 = close & stage1;
            if (up0) { F8 m = maskFromBits8(up0); tOuter = sel8(m, t, tOuter); tNear = sel8(m, t, tNear); limit = sel8(m, F8(rad), limit); }
            if (up1) { F8 m = maskFromBits8(up1); tNear = sel8(m, t, tNear); limit = sel8(m, F8(0.0f), limit); }
            seen |= up0;
            stage0 &= ~up0;
            stage1 = (stage1 & ~up1) | up0;
            live &= ~done;
            t = sel8(maskFromBits8(live & ~close), t + room * safe, t);
            live &= ~bits8(gt8(t, tMax));
        }
        // Lanes that ran out of steps are still valid (every step was safe): keep them active from where they stopped
        F8 stuck = maskFromBits8(live & stage0);
        tOuter = sel8(stuck, t, tOuter);
        tNear = sel8(stuck, t, tNear);
        seen |= live & stage0;

        float z0[8], zn[8], zh[8], zb8[8];
        (zf - tOuter).store(z0); (zf - tNear).store(zn); (zf - t).store(zh); zb.store(zb8);
        for (int k = 0; k < n; ++k) {
            if (!(seen & (1 << k))) continue;
            Block& b = *out[k];
            b.active = true;
            b.hit = (hits >> k) & 1;
            b.hitZ = zh[k];
            b.zNear = zn[k];
            b.zStart = z0[k];
            b.zEnd = zb8[k];
            b.parts = parts;
        }
    }

    // Second look at active blocks: trims the empty space behind the character and drops parts no ray can reach.
    void boundBlocks8(int n, const float* cx, const float* cy, float outlinePad, Block* const* bl) const {
        float ax[8] = {}, ay[8] = {}, z0[8] = {}, z1[8] = {};
        int inner = 0;
        uint32_t parts = 0;
        for (int k = 0; k < n; ++k) {
            Block& b = *bl[k];
            if (b.interior) {
                inner |= 1 << k;
                b.zStart = b.zNear;
                b.zEnd = b.hitZ - 0.15f;
            }
            ax[k] = cx[k]; ay[k] = cy[k]; z0[k] = b.zStart; z1[k] = b.zEnd;
            parts |= b.parts;
        }
        const F8 zs = F8::load(z0);
        const F8 X = F8::load(ax), Y = F8::load(ay);
        const Rays8 rays = makeRays(X, Y, zs);
        const float keep = blockRadius() + outlinePad;
        F8 tEnd = zs - F8::load(z1);

        int live = ((1 << n) - 1) & ~inner;
        for (int step = 0; step < 16 && live; ++step) {
            F8 room = evalCulled8(parts, rays.at(tEnd), X, Y, zs - tEnd, live) - F8(keep);
            live &= bits8(gt8(room, F8(0.015f))) & bits8(gt8(tEnd, F8(0.0f)));
            tEnd = sel8(maskFromBits8(live), tEnd - room * F8(0.90f * stepScale_), tEnd);
        }
        tEnd = max8(tEnd, F8(0.0f));

        // A part whose distance at a segment midpoint exceeds the half length + cone radius + Lipschitz slack is out of reach
        constexpr int SEGS = 4;
        const F8 half = tEnd * F8(0.5f / SEGS);
        const F8 reach = half * F8(1.0f / (0.90f * stepScale_)) + F8(keep + 0.025f);
        int used[NUM_PARTS] = {};
        for (int s = 0; s < SEGS; ++s) {
            V8 q = rays.at(half * F8(2.0f * s + 1.0f));
            for (int i = 0; i < NUM_PARTS; ++i) {
                if (parts & (1u << i)) used[i] |= bits8(lt8(evalPart8(i, q), reach));
            }
        }
        float te[8];
        tEnd.store(te);
        for (int k = 0; k < n; ++k) {
            Block& b = *bl[k];
            b.zEnd = b.zStart - te[k];
            b.parts = 0;
            for (int i = 0; i < NUM_PARTS; ++i) b.parts |= ((used[i] >> k) & 1u) << i;
            if (!b.parts) b.active = false;
        }
    }

    // Raymarch the lanes in `lanes` between camera depths z0 and z1, considering only `parts`.
    // pad > 0 marks outline rays, whose closest approach (minDist) is refined for the smooth outline.
    int traceRays8(int lanes, F8 X, F8 Y, F8 z0, F8 z1, uint32_t parts, float pad, bool primary, RayHit* out) const {
        const Rays8 rays = makeRays(X, Y, z0);
        const F8 tMax = z0 - z1;
        const F8 stepK(0.94f * stepScale_);
        const F8 window(AA_WINDOW_PX * invPxPerUnit_);
        F8 t(0.0f), minD(1e6f), tMin(0.0f), tNear(0.0f), tFar = tMax;
        int live = lanes, hits = 0, inside = 0;
        for (int step = 0; step < 64 && live; ++step) {
            F8 d = evalDist8(parts, rays.at(t));
            F8 closer = and8(maskFromBits8(live), lt8(d, minD));
            minD = sel8(closer, d, minD);
            tMin = sel8(closer, t, tMin);
            // Remember the last sample before and the first sample after the ray comes close to a surface
            int nearNow = bits8(lt8(d, window)) & live;
            int away = live & ~nearNow;
            tNear = sel8(maskFromBits8(away & ~inside), t, tNear);
            tFar = sel8(maskFromBits8(nearNow), tMax, tFar);
            tFar = sel8(maskFromBits8(away & inside), min8(tFar, t), tFar);
            inside |= nearNow;
            int h = bits8(lt8(d, F8(0.0028f))) & live;
            hits |= h;
            live &= ~h;
            t = sel8(maskFromBits8(live), t + max8(d * stepK, F8(0.006f)), t);
            live &= ~bits8(gt8(t, tMax));
        }

        // Local minimum refinement around tMin -> mathematically smooth, zero-jaggy outer outline!
        if (pad > 0.0f) {
            int ref = bits8(lt8(minD, F8(pad * 1.15f))) & lanes & ~hits;
            if (ref) {
                F8 rm = maskFromBits8(ref);
                F8 stepR = max8(minD * F8(0.70f), F8(0.012f));
                for (int r = 0; r < 2; ++r) {
                    F8 tL = max8(tMin - stepR, F8(0.0f));
                    F8 tR = min8(tMin + stepR, tMax);
                    F8 dL = evalDist8(parts, rays.at(tL));
                    F8 dR = evalDist8(parts, rays.at(tR));
                    F8 c = and8(rm, lt8(dL, minD));
                    minD = sel8(c, dL, minD); tMin = sel8(c, tL, tMin);
                    c = and8(rm, lt8(dR, minD));
                    minD = sel8(c, dR, minD); tMin = sel8(c, tR, tMin);
                    stepR = stepR * F8(0.45f);
                }
                int h = bits8(lt8(minD, F8(0.0028f))) & ref;
                t = sel8(maskFromBits8(h), tMin, t);
                hits |= h;
            }
        }

        if (hits) resolveHits8(hits, X, Y, z0 - t, parts, pad, primary, out);
        if (primary) {
            float md[8], zn[8], zf[8];
            minD.store(md); (z0 - tNear).store(zn); (z0 - tFar).store(zf);
            for (int k = 0; k < 8; ++k) {
                if (!(lanes & (1 << k))) continue;
                if (!out[k].hit) out[k].minDist = md[k];
                out[k].zNear = zn[k];
                out[k].zFar = zf[k];
            }
        }
        return hits;
    }

    // Material, seam distance, normal and AO probe for all hit lanes at once
    void resolveHits8(int hits, F8 X, F8 Y, F8 Z, uint32_t parts, float pad, bool primary, RayHit* out) const {
        const V8 p = camToLocal8(X, Y, Z);
        const V8 q = toNormalized(p);

        // Part membership per lane via the bounding spheres (drives seams and AO)
        float dist[NUM_PARTS + 1][8];     // [6] = cord, [7] = tag
        int   member[NUM_PARTS];
        for (int i = 0; i < NUM_PARTS; ++i) {
            F8 dx = X - F8(partSphCam_[i].x), dy = Y - F8(partSphCam_[i].y);
            float r2 = pad > 0.0f ? partPadRadSq_[i] : partSphRad_[i] * partSphRad_[i];
            member[i] = bits8(lt8(dx * dx + dy * dy, F8(r2))) & hits;
            if (!member[i] && !(parts & (1u << i))) continue;
            F8 d;
            if (i < 6) {
                d = evalPart8(i, q);
                d.store(dist[i]);
            } else {
                F8 cord = evalCord8(q) * F8(scaleComp_), tag = evalTag8(q) * F8(scaleComp_);
                cord.store(dist[6]);
                tag.store(dist[7]);
                d = min8(cord, tag);
            }
            // Paws can poke out of their bounding sphere (Shock, SkidBrake): the part that was hit always counts
            member[i] |= bits8(lt8(d, F8(0.003f))) & hits;
        }

        static constexpr uint8_t PART_MAT[6] = {MAT_BODY, MAT_HORN, MAT_BEAD, MAT_SPIKE, MAT_FOOT, MAT_TAIL};
        float px[8], py[8], pz[8], zc[8], d0[8] = {};
        p.x.store(px); p.y.store(py); p.z.store(pz); Z.store(zc);
        int normalOf[NUM_PARTS] = {};     // lanes whose surface belongs to part i
        int aoLanes = 0;
        for (int k = 0; k < 8; ++k) {
            const int bit = 1 << k;
            if (!(hits & bit)) continue;
            RayHit& h = out[k];
            h = RayHit{};
            PartEval best;
            auto consider = [&](float d, uint8_t m) {
                if (d < best.d) {
                    if (best.mat != MAT_NONE && best.mat != m) { best.d2 = best.d; best.mat2 = best.mat; }
                    best.d = d;
                    best.mat = m;
                } else if (m != best.mat && d < best.d2) {
                    best.d2 = d;
                    best.mat2 = m;
                }
            };
            for (int i = 0; i < 6; ++i) {
                if (member[i] & bit) { h.mask |= 1u << i; consider(dist[i][k], PART_MAT[i]); }
            }
            if (member[6] & bit) {
                h.mask |= 1u << 6;
                bool cord = dist[6][k] < dist[7][k];
                consider(cord ? dist[6][k] : dist[7][k], cord ? MAT_CORD : MAT_TAG);
            }
            h.hit = true;
            h.minDist = 0.0f;
            h.zCam = zc[k];
            h.mat = best.mat;
            h.otherMat = best.mat2;
            h.seamDist = std::max(0.0f, best.d2 - best.d);
            h.otherDist = best.d2;
            h.posLocal = {px[k], py[k], pz[k]};
            d0[k] = best.d;
            normalOf[partOf(best.mat)] |= bit;

            const Vec3 ql{px[k] * invStXZ_, py[k] * invSqY_, pz[k] * invStXZ_};
            if (h.mat == MAT_HORN) {
                evalHornsSDF(ql, h.aux);
            } else if (h.mat == MAT_TAIL) {
                h.aux = evalTailSwirl(ql);
            } else if (h.mat == MAT_TAG) {
                float d; uint8_t m;
                evalLeftTagSDF(ql, d, m, h.aux);
            }
            if (primary && h.seamDist < AO_RANGE && (h.mask & (h.mask - 1u)) != 0u) aoLanes |= bit;
        }

        // Forward-difference normals, evaluated only on the part that was hit
        constexpr float e = 0.0035f;
        F8 nx(0.0f), ny(1.0f), nz(0.0f);
        const F8 base = F8::load(d0);
        for (int i = 0; i < NUM_PARTS; ++i) {
            if (!normalOf[i]) continue;
            F8 m = maskFromBits8(normalOf[i]);
            nx = sel8(m, evalPart8(i, {q.x + F8(e * invStXZ_), q.y, q.z}) - base, nx);
            ny = sel8(m, evalPart8(i, {q.x, q.y + F8(e * invSqY_), q.z}) - base, ny);
            nz = sel8(m, evalPart8(i, {q.x, q.y, q.z + F8(e * invStXZ_)}) - base, nz);
        }
        F8 len = len3(nx, ny, nz);
        F8 valid = gt8(len, F8(1e-6f));
        F8 inv = F8(1.0f) / max8(len, F8(1e-6f));
        nx = sel8(valid, nx * inv, F8(0.0f));
        ny = sel8(valid, ny * inv, F8(1.0f));
        nz = sel8(valid, nz * inv, F8(0.0f));

        float ao[8];
        if (aoLanes) {
            V8 qa = toNormalized({p.x + nx * F8(AO_HEIGHT), p.y + ny * F8(AO_HEIGHT), p.z + nz * F8(AO_HEIGHT)});
            F8 d(1e6f);
            for (int i = 0; i < NUM_PARTS; ++i) {
                if (member[i] & aoLanes) d = sel8(maskFromBits8(member[i]), min8(d, evalPart8(i, qa)), d);
            }
            d.store(ao);
        }
        nx.store(px); ny.store(py); nz.store(pz);
        for (int k = 0; k < 8; ++k) {
            if (!(hits & (1 << k))) continue;
            out[k].normalLoc = {px[k], py[k], pz[k]};
            out[k].normalCam = normalize(localToCam_.mul(out[k].normalLoc));
            if (aoLanes & (1 << k)) out[k].aoDist = ao[k];
        }
    }

    static float sdSeg2D(const Vec2& p, const Vec2& a, const Vec2& b) {
        Vec2 pa = p - a, ba = b - a;
        float h = clampf(dot(pa, ba) / std::max(dot(ba, ba), 1e-6f), 0.0f, 1.0f);
        return length(pa - ba * h);
    }

    static float sdArc2D(const Vec2& p, const Vec2& c, float r, float a0, float a1) {
        Vec2 q = p - c;
        float a = std::atan2(q.y, q.x);
        float ac = clampf(a, a0, a1);
        Vec2 closest{c.x + r * std::cos(ac), c.y + r * std::sin(ac)};
        return length(p - closest);
    }

    Color3 evalBodyAlbedo(const Vec3& pLocal, const Vec3& nLocal, float aaWorld) const {
        Vec3 q{pLocal.x * invStXZ_, pLocal.y * invSqY_, pLocal.z * invStXZ_};
        const bool isNian = (bean_ == BeanId::Nian);
        const bool isDusk = (bean_ == BeanId::Dusk);
        const bool isLing = (bean_ == BeanId::Ling);
        Color3 col = isDusk ? COL_DUSK_BODY_BASE : (isLing ? COL_LING_BODY_BASE : (isNian ? COL_NIAN_BODY_BASE : COL_BODY_BASE));

        // 1. FRONT FACE DECALS
        Vec3 qh = q - pHead_;
        if (qh.z > 0.14f && nLocal.z > 0.20f) {
            float fx = qh.x / 0.505f;
            float fy = qh.y / 0.450f;
            if (pose_.expr == FaceExpr::Shock) {
                fy *= isDusk
                    ? (lerpf(1.0f, 1.0f / std::max(invSqY_, 0.65f), 1.0f) * 0.80f)
                    : (lerpf(1.0f, 1.0f / std::max(invSqY_, 0.65f), 0.95f) * 0.90f);
            }
            // Smooth analytical AA width for razor-clean curves!
            float aa = std::max(0.016f, aaWorld * 2.15f);
            float faceFade = smoothstep(0.20f, 0.36f, nLocal.z);

            if (pose_.blush > 0.01f) {
                Vec2 bq{(std::fabs(fx) - 0.60f) / 0.17f, (fy - (-0.28f)) / 0.095f};
                float ba = (1.0f - smoothstep(0.42f, 1.05f, length(bq))) * pose_.blush * (isDusk ? 0.68f : (isLing ? 0.58f : 0.52f)) * faceFade;
                col = lerpColor(col, isDusk ? Color3::fromHex(0xE87A7C) : (isLing ? COL_LING_BLUSH : COL_BLUSH), ba);
            }

            // Ling Bean signature 3 crisp diagonal tipsy nose-bridge hatch marks (///, Ref 004502 / 004556)!
            if (isLing && pose_.expr != FaceExpr::Shock && pose_.expr != FaceExpr::Pounce) {
                float dMark = 1e5f;
                for (int m = -1; m <= 1; ++m) {
                    float mx = m * 0.096f;
                    float dm = sdSeg2D({fx, fy}, {mx - 0.030f, -0.190f}, {mx + 0.032f, -0.065f}) - 0.017f;
                    dMark = std::min(dMark, dm);
                }
                float mA = (1.0f - smoothstep(-aa, aa, dMark)) * faceFade * 0.88f;
                col = lerpColor(col, COL_LING_TIPSY_MARK, mA);
            }

            // 2 Oval Dot Eyebrows (Shu: silver-grey; Nian: cinnabar; Dusk: jade-teal; Ling: soft periwinkle-violet!)
            {
                float browY = isNian ? 0.43f : (isLing ? 0.38f : 0.39f);
                if (pose_.expr == FaceExpr::Happy)  browY = isNian ? 0.44f : (isLing ? 0.41f : 0.43f);
                if (pose_.expr == FaceExpr::Shock)  browY = isDusk ? 0.48f : (isNian ? 0.45f : 0.44f);
                if (pose_.expr == FaceExpr::Pounce) browY = isNian ? 0.35f : 0.34f;
                if (pose_.expr == FaceExpr::Sleep)  browY = 0.29f;
                else if (pose_.expr == FaceExpr::Default) browY = lerpf(0.29f, isNian ? 0.43f : (isLing ? 0.38f : 0.39f), pose_.eyeOpen);

                float bx = std::fabs(fx) - (isDusk ? 0.34f : 0.36f);
                float by = fy - browY;
                if (isNian && pose_.expr != FaceExpr::Sleep && pose_.expr != FaceExpr::Shock && pose_.expr != FaceExpr::Happy) {
                    // Tilt ~17 deg inward-downward (\ /) for Nian's signature smug brow!
                    constexpr float ct = 0.956f, st = 0.292f;
                    float rx = bx * ct + by * st;
                    float ry = -bx * st + by * ct;
                    bx = rx; by = ry;
                } else if ((isDusk || isLing) && pose_.expr == FaceExpr::Shock) {
                    // Worried outward-slanted (/ \) brows on startled Shock face
                    constexpr float ct = 0.970f, st = -0.242f;
                    float rx = bx * ct + by * st;
                    float ry = -bx * st + by * ct;
                    bx = rx; by = ry;
                }
                Vec2 bp{bx / (isDusk ? 0.115f : 0.122f), by / (isDusk ? 0.082f : 0.078f)};
                float dBrow = (length(bp) - 1.0f) * 0.092f;
                float fillA = (1.0f - smoothstep(-aa, aa, dBrow)) * faceFade;
                float rimA  = (1.0f - smoothstep(0.0f, aa + 0.015f, std::fabs(dBrow))) * faceFade;
                Color3 bFill = isDusk ? COL_DUSK_BROW_FILL : (isLing ? COL_LING_BROW_FILL : (isNian ? COL_NIAN_BROW_FILL : COL_BROW_FILL));
                Color3 bEdge = isDusk ? COL_DUSK_BROW_EDGE : (isLing ? COL_LING_BROW_EDGE : (isNian ? COL_NIAN_BROW_EDGE : COL_BROW_EDGE));
                col = lerpColor(col, bFill, fillA);
                col = lerpColor(col, bEdge, rimA * 0.88f);
            }

            float ax = std::fabs(fx);
            float ex = ax - 0.45f;
            float ey = fy;

            switch (pose_.expr) {
                case FaceExpr::Default: {
                    float open01 = clampf(pose_.eyeOpen, 0.0f, 1.0f);
                    const float halfW = isNian ? 0.186f : (isDusk ? 0.188f : (isLing ? 0.194f : 0.195f));
                    const float botCapCenterY = isNian ? -0.190f : (isDusk ? -0.200f : (isLing ? -0.186f : -0.172f));
                    const float topOpenY = isNian ? 0.182f : (isDusk ? 0.144f : (isLing ? 0.132f : 0.135f));
                    const float topClosedY = -0.235f;
                    float curTopY = lerpf(topClosedY, topOpenY, open01);
                    // Nian: sharp \ / smug; Dusk: deadpan flat; Ling: dreamy outward-drooping tipsy lid (-0.11); Shu: soft straight
                    const float lidSlope = isNian ? (0.37f * open01) : (isDusk ? (0.03f * open01) : (isLing ? (-0.11f * open01) : 0.0f));

                    if (open01 > 0.08f) {
                        float capTopPad = isNian ? 0.12f : 0.04f;
                        float dCap = sdSeg2D({ex, ey}, {0.0f, topOpenY + capTopPad}, {0.0f, botCapCenterY}) - halfW;
                        float dClip = (ey - (curTopY + lidSlope * ex)) / std::sqrt(1.0f + lidSlope * lidSlope);
                        float dEyeShape = std::max(dCap, dClip);

                        float eyeFillA = (1.0f - smoothstep(-aa, aa, dEyeShape)) * faceFade;
                        Color3 eyeCol = isDusk
                            ? lerpColor(COL_DUSK_EYE_BOT, COL_DUSK_EYE_TOP, smoothstep(-0.37f, 0.13f, ey))
                            : (isLing
                                ? lerpColor(COL_LING_EYE_BOT, COL_LING_EYE_TOP, smoothstep(-0.36f, 0.12f, ey))
                                : (isNian ? COL_NIAN_EYE_LILAC : COL_EYE_SAGE));
                        col = lerpColor(col, eyeCol, eyeFillA);

                        float dOutline = std::fabs(dEyeShape) - 0.019f;
                        float outA = (1.0f - smoothstep(-aa, aa, dOutline)) * faceFade;
                        col = lerpColor(col, COL_INK_DARK, outA);
                    }

                    // Bold overhanging upper eyelid bar
                    float archAmt = isNian ? lerpf(0.015f, -0.008f, open01)
                                           : (isDusk ? lerpf(0.020f, 0.0f, open01)
                                                     : (isLing ? lerpf(0.035f, -0.022f, open01) : lerpf(0.055f, -0.028f, open01)));
                    float arch = archAmt * (ex * ex) / (halfW * halfW);
                    float lidInW  = halfW + (isNian ? 0.030f : lerpf(0.030f, 0.055f, open01));
                    float lidOutW = halfW + (isNian ? lerpf(0.035f, 0.074f, open01) : lerpf(0.030f, isLing ? 0.058f : 0.055f, open01));
                    float lidThick = lerpf(0.032f, (isNian || isDusk || isLing) ? 0.043f : 0.042f, open01);
                    Vec2 lidA{-lidInW,  curTopY + 0.008f - lidSlope * lidInW};
                    Vec2 lidB{ lidOutW, curTopY + 0.008f + lidSlope * lidOutW};
                    float dLid = sdSeg2D({ex, ey - arch}, lidA, lidB) - lidThick;
                    float lidAlpha = (1.0f - smoothstep(-aa, aa, dLid)) * faceFade;
                    col = lerpColor(col, COL_INK_DARK, lidAlpha);
                    break;
                }
                case FaceExpr::Blink: {
                    float curve = 0.050f * (ex * ex) / (0.21f * 0.21f);
                    float dBar = sdSeg2D({ex, ey - curve}, {-0.23f, -0.22f}, {0.23f, -0.22f}) - 0.032f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dBar)) * faceFade);
                    break;
                }
                case FaceExpr::Happy: {
                    if (isLing) {
                        // Ling Bean iconic plush/sticker single-eye wink (Ref 004502 & 004505):
                        // Right eye (-X, screen-left) cheerfully closed wink bar; Left eye (+X, screen-right) open lavender eye!
                        if (fx < 0.0f) {
                            float curve = -0.048f * (ex * ex) / (0.21f * 0.21f);
                            float dWink = sdSeg2D({ex, ey - curve}, {-0.215f, -0.05f}, {0.215f, -0.05f}) - 0.042f;
                            col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dWink)) * faceFade);
                        } else {
                            const float halfW = 0.194f;
                            const float botCapCenterY = -0.186f;
                            const float curTopY = 0.118f;
                            const float lidSlope = -0.10f;
                            float dCap = sdSeg2D({ex, ey}, {0.0f, 0.17f}, {0.0f, botCapCenterY}) - halfW;
                            float dClip = (ey - (curTopY + lidSlope * ex)) / std::sqrt(1.0f + lidSlope * lidSlope);
                            float dEyeShape = std::max(dCap, dClip);
                            float eyeFillA = (1.0f - smoothstep(-aa, aa, dEyeShape)) * faceFade;
                            Color3 eyeCol = lerpColor(COL_LING_EYE_BOT, COL_LING_EYE_TOP, smoothstep(-0.36f, 0.11f, ey));
                            col = lerpColor(col, eyeCol, eyeFillA);
                            float dOutline = std::fabs(dEyeShape) - 0.019f;
                            col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dOutline)) * faceFade);
                            float dLid = sdSeg2D({ex, ey}, {-(halfW + 0.050f), curTopY + 0.010f - lidSlope * (halfW + 0.050f)},
                                                           { (halfW + 0.055f), curTopY + 0.010f + lidSlope * (halfW + 0.055f)}) - 0.043f;
                            col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dLid)) * faceFade);
                        }
                    } else {
                        float dArc = sdArc2D({ex, ey}, {0.0f, -0.27f}, 0.27f, 0.30f * PI, 0.70f * PI) - 0.036f;
                        col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dArc)) * faceFade);
                    }
                    break;
                }
                case FaceExpr::Pounce: {
                    // Raised slightly & tighter cute > < chevron eyes aligned cleanly with cheeks!
                    float dTop = sdSeg2D({ex, ey}, {-0.145f, -0.07f}, {0.145f,  0.08f}) - 0.030f;
                    float dBot = sdSeg2D({ex, ey}, {-0.145f, -0.07f}, {0.145f, -0.22f}) - 0.030f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::min(dTop, dBot))) * faceFade);
                    break;
                }
                case FaceExpr::Shock: {
                    if (isDusk) {
                        // Ref 213026 exact panic face: tall bold hexagonal/polygonal white eyes + large right-eye teardrop + 5 gloom lines!
                        constexpr float ca = 0.990f, sa = -0.140f; // subtle worried outward tilt
                        float sx = ex * ca - (ey - 0.01f) * sa;
                        float sy = ex * sa + (ey - 0.01f) * ca;
                        Vec2 sq{std::fabs(sx) - 0.138f, std::fabs(sy) - 0.192f};
                        float dBox = length(Vec2{std::max(sq.x, 0.0f), std::max(sq.y, 0.0f)})
                                   + std::min(std::max(sq.x, sq.y), 0.0f) - 0.036f;
                        float dHex = (std::fabs(sx) * 0.72f + std::fabs(sy) * 0.69f) - 0.210f;
                        float dEye = std::max(dBox, dHex);
                        float fillA = (1.0f - smoothstep(-aa, aa, dEye)) * faceFade;
                        float ringA = (1.0f - smoothstep(-aa, aa, std::fabs(dEye) - 0.028f)) * faceFade;
                        col = lerpColor(col, COL_BODY_LIT, fillA);
                        col = lerpColor(col, COL_INK_DARK, ringA);
                        // 2x larger crisp white teardrop hanging cleanly under right (-X) eye!
                        Vec2 td{fx - (-0.55f), fy - (-0.31f)};
                        float dBulb = (length(Vec2{td.x / 0.095f, (td.y + 0.015f) / 0.105f}) - 1.0f) * 0.095f;
                        float dTip  = sdTriangle2D(td, {-0.072f, 0.020f}, {0.072f, 0.020f}, {0.022f, 0.165f});
                        float dTear = smin(dBulb, dTip, 0.025f);
                        col = lerpColor(col, COL_BODY_LIT, (1.0f - smoothstep(-aa, aa, dTear)) * faceFade);
                        col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::fabs(dTear) - 0.022f)) * faceFade);
                        // 5 crisp vertical ink gloom lines between upper eyes
                        for (int g = -2; g <= 2; ++g) {
                            float gx = g * 0.054f;
                            float dG = sdSeg2D({fx, fy}, {gx, 0.22f}, {gx, -0.02f}) - 0.019f;
                            col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dG)) * faceFade * 0.96f);
                        }
                    } else {
                        float dCirc = length(Vec2{ex, ey - (-0.09f)}) - 0.210f;
                        float fillA = (1.0f - smoothstep(-aa, aa, dCirc)) * faceFade;
                        float ringA = (1.0f - smoothstep(-aa, aa, std::fabs(dCirc) - 0.028f)) * faceFade;
                        col = lerpColor(col, COL_BODY_LIT, fillA);
                        col = lerpColor(col, COL_INK_DARK, ringA);
                        for (int g = -1; g <= 1; ++g) {
                            float gx = g * 0.080f;
                            float dG = sdSeg2D({fx, fy}, {gx, 0.14f}, {gx, -0.07f}) - 0.017f;
                            col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dG)) * faceFade * 0.92f);
                        }
                    }
                    break;
                }
                case FaceExpr::Sleep: {
                    if (isLing) {
                        // Ling Bean peaceful flat straight closed eyes (— —, Ref 004520)!
                        float dFlat = sdSeg2D({ex, ey}, {-0.215f, -0.14f}, {0.215f, -0.14f}) - 0.034f;
                        col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dFlat)) * faceFade);
                    } else {
                        float dArc = isNian
                            ? (sdArc2D({ex, ey}, {0.0f, -0.04f}, 0.205f, -0.80f * PI, -0.20f * PI) - 0.034f)
                            : (sdArc2D({ex, ey}, {0.0f, -0.02f}, 0.24f,  -0.70f * PI, -0.30f * PI) - 0.032f);
                        col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dArc)) * faceFade);
                    }
                    break;
                }
            }

            // Mouth (aligned cleanly with eye bottom at fy ≈ -0.38!)
            if (pose_.expr == FaceExpr::Happy) {
                if (isLing) {
                    // Playful tipsy ω mouth with cute slightly off-center pink tongue peeking out (:p, Ref 004502)!
                    float dTongue = length(Vec2{(fx - 0.062f) / 0.105f, (fy - (-0.405f)) / 0.125f}) - 1.0f;
                    float belowLip = 1.0f - smoothstep(-0.33f - aa, -0.33f + aa, fy);
                    col = lerpColor(col, COL_LING_TONGUE, (1.0f - smoothstep(-aa, aa, dTongue * 0.11f)) * belowLip * faceFade);
                    float dMouthOut = std::fabs(dTongue * 0.11f) - 0.021f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dMouthOut)) * belowLip * faceFade);
                    float dW = sdArc2D({ax, fy}, {0.095f, -0.275f}, 0.095f, -0.92f * PI, -0.08f * PI) - 0.024f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dW)) * faceFade);
                } else {
                    float dTongue = length(Vec2{fx / 0.150f, (fy - (-0.39f)) / 0.165f}) - 1.0f;
                    float belowLip = 1.0f - smoothstep(-0.30f - aa, -0.30f + aa, fy);
                    col = lerpColor(col, isDusk ? COL_DUSK_SHOCK_MTH : COL_TONGUE,
                                    (1.0f - smoothstep(-aa, aa, dTongue * 0.14f)) * belowLip * faceFade);
                    float dMouthOut = std::fabs(dTongue * 0.14f) - 0.022f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dMouthOut)) * belowLip * faceFade);
                    float dW = sdArc2D({ax, fy}, {0.100f, -0.255f}, 0.100f, -0.92f * PI, -0.08f * PI) - 0.025f;
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dW)) * faceFade);
                    if (isNian) {
                        // Mischievous cute white cat fang drawn cleanly right below the upper ω lip!
                        float dFang = sdTriangle2D({fx, fy}, {0.052f, -0.338f}, {0.126f, -0.332f}, {0.090f, -0.440f});
                        col = lerpColor(col, COL_BODY_LIT, (1.0f - smoothstep(-aa, aa, dFang)) * faceFade);
                        col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::fabs(dFang) - 0.014f)) * faceFade * 0.90f);
                    }
                }
            } else if (pose_.expr == FaceExpr::Shock) {
                if (isDusk) {
                    // Ref 213026 tall, expressive wide jagged panicked mouth filled with dusty salmon!
                    float zig = 2.0f * std::fabs(std::fmod(fx * 9.0f + 10.0f, 1.0f) - 0.5f) - 0.5f;
                    float waveY = 0.026f * zig;
                    Vec2 mq{std::fabs(fx) - 0.175f, std::fabs(fy - (-0.345f + waveY)) - 0.105f};
                    float dM = length(Vec2{std::max(mq.x, 0.0f), std::max(mq.y, 0.0f)})
                             + std::min(std::max(mq.x, mq.y), 0.0f) - 0.036f;
                    col = lerpColor(col, COL_DUSK_SHOCK_MTH, (1.0f - smoothstep(-aa, aa, dM)) * faceFade);
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::fabs(dM) - 0.025f)) * faceFade);
                } else {
                    float dTri = sdTriangle2D({fx, fy}, {0.0f, -0.24f}, {-0.130f, -0.45f}, {0.130f, -0.45f});
                    col = lerpColor(col, isLing ? COL_LING_TONGUE : COL_TONGUE, (1.0f - smoothstep(-aa, aa, dTri)) * faceFade);
                    col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::fabs(dTri) - 0.020f)) * faceFade);
                }
            } else if (isDusk) {
                // Dusk Bean signature grumpy/aloof inverted-V frown mouth (∧, Ref 212957 / 221729 / 213001)!
                float dFrown = sdSeg2D({ax, fy}, {0.0f, -0.320f}, {0.106f, -0.414f}) - 0.030f;
                col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dFrown)) * faceFade);
            } else if (isLing && pose_.expr == FaceExpr::Sleep) {
                // Sleepy open little round pink mouth blowing Ling's translucent sleep bubble (Ref 004520)!
                float dOpen = length(Vec2{fx / 0.092f, (fy - (-0.378f)) / 0.098f}) - 1.0f;
                col = lerpColor(col, COL_LING_TONGUE, (1.0f - smoothstep(-aa, aa, dOpen * 0.095f)) * faceFade);
                col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, std::fabs(dOpen * 0.095f) - 0.020f)) * faceFade);
                float dW = sdArc2D({ax, fy}, {0.088f, -0.292f}, 0.088f, -0.92f * PI, -0.10f * PI) - 0.022f;
                col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dW)) * faceFade);
            } else {
                // Bottom of ω arc = -0.292 - 0.088 = -0.380 -> LEVEL WITH eye bottom (-0.372)!
                float dW = sdArc2D({ax, fy}, {0.088f, -0.292f}, 0.088f, -0.92f * PI, -0.10f * PI) - 0.022f;
                col = lerpColor(col, COL_INK_DARK, (1.0f - smoothstep(-aa, aa, dW)) * faceFade);
                if (isNian && pose_.expr == FaceExpr::Sleep) {
                    // Cute glossy cyan drool trickle & drop on Nian's sleeping face (Ref 171539)!
                    float dLine = sdSeg2D({fx, fy}, {0.125f, -0.355f}, {0.145f, -0.468f}) - 0.024f;
                    float dDrop = length(Vec2{(fx - 0.148f) / 0.056f, (fy - (-0.492f)) / 0.064f}) - 1.0f;
                    float dDrool = std::min(dLine, dDrop * 0.056f);
                    float dFill = (1.0f - smoothstep(-aa, aa, dDrool)) * faceFade;
                    float dRim  = (1.0f - smoothstep(-aa, aa, std::fabs(dDrool) - 0.018f)) * faceFade;
                    float dSpec = (1.0f - smoothstep(-aa, aa, length(Vec2{fx - 0.132f, fy - (-0.478f)}) - 0.018f)) * faceFade;
                    col = lerpColor(col, COL_NIAN_DROOL, dFill * 0.95f);
                    col = lerpColor(col, COL_BODY_LIT, dSpec * 0.78f);
                    col = lerpColor(col, COL_INK_DARK, dRim * 0.90f);
                }
            }
        }

        // 2. SYMMETRICAL FLANK MARKINGS (aligned with rotating 3D spine frame during Long Bean!)
        if (isLing) {
            // Ling Bean: bold pure snowy-white embroidered dragon cloud-fret on both flanks (Ref 004511 / 004520 / 004608)!
            if (std::fabs(nLocal.x) > 0.34f) {
                float centerZ = lerpf(-0.04f, 0.06f, longAmt_);
                float centerY = lerpf( 0.45f, 0.65f, longAmt_);
                float dz = q.z - centerZ;
                float dy = q.y - centerY;
                float u =  dz * waistCos_ + dy * waistSin_;
                float v = -dz * waistSin_ + dy * waistCos_;
                if (std::fabs(u) < 0.23f && std::fabs(v) < 0.25f) {
                    float sideFade = smoothstep(0.34f, 0.54f, std::fabs(nLocal.x));
                    float aa = std::max(0.008f, aaWorld * 1.35f);
                    Vec2 p{u * 0.82f, v * 0.82f};
                    // Upper right-angle ┏ hook -> central vertical stem -> lower curled 6/cloud-scroll loop + back curl!
                    float dTopH   = sdSeg2D(p, { 0.012f,  0.128f}, { 0.105f,  0.128f});
                    float dTopDrop= sdSeg2D(p, { 0.105f,  0.128f}, { 0.105f,  0.070f});
                    float dStem   = sdSeg2D(p, { 0.012f,  0.128f}, { 0.012f, -0.118f});
                    float dBackBar= sdSeg2D(p, { 0.012f,  0.048f}, {-0.088f,  0.048f});
                    float dBackUp = sdSeg2D(p, {-0.088f,  0.048f}, {-0.088f,  0.104f});
                    float dBotBar = sdSeg2D(p, { 0.012f, -0.118f}, {-0.095f, -0.118f});
                    float dBotUp  = sdSeg2D(p, {-0.095f, -0.118f}, {-0.095f, -0.022f});
                    float dBotIn  = sdSeg2D(p, {-0.095f, -0.022f}, {-0.036f, -0.022f});
                    float dBotDip = sdSeg2D(p, {-0.036f, -0.022f}, {-0.036f, -0.068f});
                    float dMotif  = (std::min({dTopH, dTopDrop, dStem, dBackBar, dBackUp, dBotBar, dBotUp, dBotIn, dBotDip}) - 0.026f) / 0.82f;
                    float fillA   = (1.0f - smoothstep(-aa, aa, dMotif)) * sideFade;
                    float edgeA   = (1.0f - smoothstep(-aa, aa, std::fabs(dMotif) - 0.008f)) * sideFade;
                    col = lerpColor(col, COL_LING_EMBLEM_WHT, fillA);
                    col = lerpColor(col, COL_LING_EMBLEM_EDGE, edgeA * 0.24f);
                }
            }
        } else if (isDusk) {
            // Dusk Bean: symmetrical 360-deg wrap-around warm parchment double-stacked 回纹 key-fret belt
            // aligned with the rotating 3D spine frame (waistCos_/waistSin_) so Long Bean wears a crisp horizontal sash!
            float centerZ = lerpf(-0.32f, 0.03f, longAmt_);
            float centerY = lerpf( 0.44f, 0.64f, longAmt_);
            float dz = q.z - centerZ;
            float dy = q.y - centerY;
            float uLocal =  dz * waistCos_ + dy * waistSin_;
            float vLocal = -dz * waistSin_ + dy * waistCos_;
            if (q.y > 0.07f && uLocal < 0.36f) {
                float u = uLocal - vLocal * lerpf(0.22f, 0.0f, longAmt_);
                float v = vLocal;
                const float bandHalfW = 0.138f;
                const float bandHalfH = 0.95f;
                if (std::fabs(u) < bandHalfW + 0.03f && std::fabs(v) < bandHalfH + 0.03f) {
                    float aa = std::max(0.008f, aaWorld * 1.40f);
                    float dBand = std::max(std::fabs(u) - bandHalfW, std::fabs(v) - bandHalfH);
                    float bandA = 1.0f - smoothstep(-aa, aa, dBand);
                    if (bandA > 0.005f) {
                        auto evalSpiral = [&](Vec2 p) -> float {
                            float d1 = sdSeg2D(p, {-0.094f, -0.094f}, {-0.094f,  0.094f});
                            float d2 = sdSeg2D(p, {-0.094f,  0.094f}, { 0.094f,  0.094f});
                            float d3 = sdSeg2D(p, { 0.094f,  0.094f}, { 0.094f, -0.094f});
                            float d4 = sdSeg2D(p, { 0.094f, -0.094f}, {-0.032f, -0.094f});
                            float d5 = sdSeg2D(p, {-0.032f, -0.094f}, {-0.032f,  0.036f});
                            float d6 = sdSeg2D(p, {-0.032f,  0.036f}, { 0.032f,  0.036f});
                            float d7 = sdSeg2D(p, { 0.032f,  0.036f}, { 0.032f, -0.030f});
                            return std::min({d1, d2, d3, d4, d5, d6, d7}) - 0.022f;
                        };
                        float dTop = evalSpiral({u, v - 0.122f});
                        float dBot = evalSpiral({-u, -(v + 0.122f)});
                        float dMotif = std::min(dTop, dBot);
                        // Seamless double-rail key-fret bridge across dorsal spine (v > 0.19) and front belly in Long Bean (v < -0.19)
                        float av = std::fabs(v);
                        if (av > 0.19f) {
                            float dRailL = sdSeg2D({u, av}, {-0.094f, 0.214f}, {-0.094f, 0.70f}) - 0.022f;
                            float dRailR = sdSeg2D({u, av}, { 0.094f, 0.214f}, { 0.094f, 0.70f}) - 0.022f;
                            float dRung1 = sdSeg2D({u, av}, {-0.094f, 0.340f}, { 0.094f, 0.340f}) - 0.020f;
                            float dBridge = std::min({dRailL, dRailR, dRung1});
                            dMotif = std::min(dMotif, dBridge);
                        }
                        float fretA = 1.0f - smoothstep(-aa, aa, dMotif);
                        col = lerpColor(col, COL_DUSK_FRET_BASE, bandA * fretA);
                    }
                }
            }
        } else if (isNian) {
            // Nian Bean: continuous 360-deg wrap-around cinnabar-red sash + crisp white 回纹 on flanks (Ref 171528/171550)!
            float centerZ = lerpf(-0.33f, 0.03f, longAmt_);
            float centerY = lerpf( 0.41f, 0.62f, longAmt_);
            float dz = q.z - centerZ;
            float dy = q.y - centerY;
            float uLocal =  dz * waistCos_ + dy * waistSin_;
            float vLocal = -dz * waistSin_ + dy * waistCos_;
            if (q.y > 0.07f && uLocal < 0.36f) {
                // MINUS sign tilts top forward toward mid-back in rest pose, seamlessly aligning upright in Long Bean!
                float u = uLocal - vLocal * lerpf(0.20f, 0.0f, longAmt_);
                float v = vLocal;
                const float sashHalfW = 0.145f;
                const float sashHalfH = 0.95f;
                if (std::fabs(u) < sashHalfW + 0.03f && std::fabs(v) < sashHalfH + 0.03f) {
                    float aa = std::max(0.008f, aaWorld * 1.40f);
                    float dSash = std::max(std::fabs(u) - sashHalfW, std::fabs(v) - sashHalfH);
                    float sashA = 1.0f - smoothstep(-aa, aa, dSash);
                    if (sashA > 0.005f) {
                        // Gate crisp bolder white 回纹 square-spiral cleanly to both flanks
                        float flankVis = smoothstep(0.28f, 0.48f, std::fabs(nLocal.x));
                        float whiteCutA = 0.0f;
                        if (flankVis > 0.005f && std::fabs(v) < 0.22f) {
                            Vec2 p{u, v};
                            float d1 = sdSeg2D(p, {-0.092f, -0.132f}, {-0.092f,  0.132f});
                            float d2 = sdSeg2D(p, {-0.092f,  0.132f}, { 0.092f,  0.132f});
                            float d3 = sdSeg2D(p, { 0.092f,  0.132f}, { 0.092f, -0.132f});
                            float d4 = sdSeg2D(p, { 0.092f, -0.132f}, {-0.030f, -0.132f});
                            float d5 = sdSeg2D(p, {-0.030f, -0.132f}, {-0.030f,  0.052f});
                            float d6 = sdSeg2D(p, {-0.030f,  0.052f}, { 0.036f,  0.052f});
                            float d7 = sdSeg2D(p, { 0.036f,  0.052f}, { 0.036f, -0.042f});
                            float dCut = std::min({d1, d2, d3, d4, d5, d6, d7}) - 0.022f;
                            whiteCutA = (1.0f - smoothstep(-aa, aa, dCut)) * flankVis;
                        }
                        Color3 sashCol = lerpColor(COL_NIAN_SASH_RED, COL_NIAN_BODY_BASE, whiteCutA);
                        col = lerpColor(col, sashCol, sashA);
                    }
                }
            }
        } else if (std::fabs(nLocal.x) > 0.34f) {
            // Shu Bean: symmetrical 5-square grey rice-paddy checkerboard "X" (rotates with upright Long Bean waist!)
            float centerZ = lerpf(-0.18f, 0.04f, longAmt_);
            float centerY = lerpf( 0.44f, 0.66f, longAmt_);
            float dz = q.z - centerZ;
            float dy = q.y - centerY;
            float u =  dz * waistCos_ + dy * waistSin_;
            float v = -dz * waistSin_ + dy * waistCos_;
            const float cell = 0.128f;
            const float halfGrid = cell * 1.5f;

            if (std::fabs(u) < halfGrid + 0.025f && std::fabs(v) < halfGrid + 0.025f) {
                float sideFade = smoothstep(0.34f, 0.54f, std::fabs(nLocal.x));
                float aa = std::max(0.008f, aaWorld * 1.35f);

                static constexpr int CELLS[5][2] = {{-1, -1}, {1, -1}, {0, 0}, {-1, 1}, {1, 1}};
                float minD = 1e6f;
                const float halfBox = cell * 0.485f;
                for (int i = 0; i < 5; ++i) {
                    float cu = u - CELLS[i][0] * cell;
                    float cv = v - CELLS[i][1] * cell;
                    float qx = std::fabs(cu) - (halfBox - 0.009f);
                    float qy = std::fabs(cv) - (halfBox - 0.009f);
                    float dBox = length(Vec2{std::max(qx, 0.0f), std::max(qy, 0.0f)}) + std::min(std::max(qx, qy), 0.0f) - 0.009f;
                    if (dBox < minD) minD = dBox;
                }
                float sqFill = (1.0f - smoothstep(-aa, aa, minD)) * sideFade;
                float sqEdge = (1.0f - smoothstep(-aa, aa, std::fabs(minD) - 0.009f)) * sideFade;
                col = lerpColor(col, COL_CHECK_FILL, sqFill);
                col = lerpColor(col, COL_CHECK_EDGE, sqEdge * 0.85f);
            }
        }

        return col;
    }

    Color3 shadeHit(const RayHit& h, float aaWorld, bool computeAO) const {
        Color3 base, lit, shad;
        bool isGlossyBead = false;
        const bool isNian = (bean_ == BeanId::Nian);
        const bool isDusk = (bean_ == BeanId::Dusk);
        const bool isLing = (bean_ == BeanId::Ling);

        switch (h.mat) {
            case MAT_BODY: {
                base = evalBodyAlbedo(h.posLocal, h.normalLoc, aaWorld);
                float lum = base.r * 0.3f + base.g * 0.59f + base.b * 0.11f;
                if (isDusk) {
                    // Only bypass cel-shading on true dark facial ink (#171B18, lum~0.10), NEVER on #52565B charcoal body!
                    if (lum < 0.145f) return base;
                    float warmC = clampf((base.r - base.b) * 5.0f, 0.0f, 1.0f);
                    float tealC = clampf((base.g - base.r) * 3.5f, 0.0f, 1.0f);
                    float whiteC = smoothstep(0.75f, 0.92f, lum);
                    // Scale charcoal lit/shad relative to base so facial ink AA pixels fall off smoothly without brightness stepping!
                    Color3 charLit  = base * Color3{1.317f, 1.314f, 1.319f};
                    Color3 charShad = base * Color3{0.683f, 0.686f, 0.703f};
                    Color3 warmLit  = lerpColor(base, Color3{1.0f, 0.94f, 0.84f}, 0.34f);
                    Color3 warmShad = base * Color3{0.76f, 0.72f, 0.68f};
                    lit  = lerpColor(charLit,  warmLit,  warmC);
                    shad = lerpColor(charShad, warmShad, warmC);
                    lit  = lerpColor(lit,  COL_DUSK_TEAL_LIT,  tealC);
                    shad = lerpColor(shad, COL_DUSK_TEAL_SHAD, tealC);
                    lit  = lerpColor(lit,  COL_BODY_LIT, whiteC);
                    shad = lerpColor(shad, Color3{0.84f, 0.86f, 0.88f}, whiteC);
                } else if (isLing) {
                    // Cool glacial mist-blue plush shading scaled relative to base, boosting pure-white flank emblem to crisp snow-white!
                    if (lum < 0.18f) return base;
                    float whiteC = smoothstep(0.88f, 0.96f, lum);
                    Color3 bodyLit = base * Color3{1.072f, 1.066f, 1.060f};
                    bodyLit.r = std::min(1.0f, bodyLit.r); bodyLit.g = std::min(1.0f, bodyLit.g); bodyLit.b = std::min(1.0f, bodyLit.b);
                    Color3 bodyShad = base * Color3{0.805f, 0.840f, 0.895f};
                    lit  = lerpColor(bodyLit,  COL_BODY_LIT, whiteC);
                    shad = lerpColor(bodyShad, Color3::fromHex(0xDDE8F2), whiteC);
                } else {
                    if (lum < 0.35f) return base;
                    if (isNian) {
                        // Keep crimson wrap-around sash & red brows rich cinnabar under sunlit highlights (no chalky salmon washout!)
                        float redC = clampf((base.r - base.b) * 2.2f, 0.0f, 1.0f);
                        lit  = lerpColor(lerpColor(base, COL_BODY_LIT, 0.35f), COL_NIAN_RED_LIT,  redC);
                        shad = lerpColor(base * Color3{0.895f, 0.870f, 0.850f}, COL_NIAN_RED_SHAD, redC * 0.80f);
                    } else {
                        lit  = lerpColor(base, COL_BODY_LIT, 0.35f);
                        shad = base * Color3{0.855f, 0.885f, 0.915f};
                    }
                }
                break;
            }
            case MAT_HORN: {
                if (isLing) {
                    // Soft ice-periwinkle root blending smoothly to richer cerulean-violet tips (Ref 004505/004556)
                    float gt = smoothstep(0.10f, 0.88f, clampf(h.aux, 0.0f, 1.0f));
                    base = lerpColor(COL_LING_HORN_ROOT, COL_LING_HORN_TIP, gt);
                    lit  = lerpColor(Color3::fromHex(0xAEC4FA), COL_LING_BLUE_LIT, gt);
                    shad = lerpColor(Color3::fromHex(0x637AD0), COL_LING_BLUE_SHAD, gt);
                } else if (isDusk) {
                    // Solid uniform jade-teal horns with subtle bright jade sheen toward tips (Ref 212957 / 221729)
                    float tipSheen = smoothstep(0.55f, 0.95f, clampf(h.aux, 0.0f, 1.0f)) * 0.14f;
                    base = lerpColor(COL_DUSK_TEAL_BASE, COL_DUSK_TEAL_LIT, tipSheen);
                    lit  = COL_DUSK_TEAL_LIT;
                    shad = COL_DUSK_TEAL_SHAD;
                } else if (isNian) {
                    // Canonical cinnabar-red horns with a subtle warm fiery highlight toward the tips
                    float tipGlow = smoothstep(0.55f, 0.95f, clampf(h.aux, 0.0f, 1.0f)) * 0.25f;
                    base = lerpColor(COL_NIAN_RED_BASE, Color3::fromHex(0xE85A34), tipGlow);
                    lit  = COL_NIAN_RED_LIT;
                    shad = COL_NIAN_RED_SHAD;
                } else {
                    float g = clampf(h.aux, 0.0f, 1.0f);
                    if (g < 0.54f) {
                        base = COL_YEL_BASE; lit = COL_YEL_LIT; shad = COL_YEL_SHAD;
                    } else if (g < 0.68f) {
                        float t = smoothstep(0.54f, 0.68f, g);
                        base = lerpColor(COL_YEL_BASE, COL_HORN_MID, t);
                        lit  = lerpColor(COL_YEL_LIT,  COL_HORN_BLIT, t * 0.7f);
                        shad = lerpColor(COL_YEL_SHAD, COL_HORN_BSHAD, t * 0.6f);
                    } else {
                        float t = smoothstep(0.68f, 0.82f, g);
                        base = lerpColor(COL_HORN_MID, COL_HORN_BLUE, t);
                        lit  = lerpColor(COL_HORN_MID, COL_HORN_BLIT, t);
                        shad = COL_HORN_BSHAD;
                    }
                }
                break;
            }
            case MAT_BEAD:
                if (isLing) {
                    base = COL_LING_BEAD_BASE; lit = COL_LING_BEAD_LIT; shad = COL_LING_BEAD_SHAD;
                } else if (isDusk) {
                    base = COL_DUSK_RED_BASE; lit = COL_DUSK_RED_LIT; shad = COL_DUSK_RED_SHAD;
                } else if (isNian) {
                    base = COL_NIAN_BEAD_BASE; lit = COL_NIAN_BEAD_LIT; shad = COL_NIAN_BEAD_SHAD;
                } else {
                    base = COL_BEAD_BASE; lit = COL_BEAD_LIT; shad = COL_BEAD_SHAD;
                }
                isGlossyBead = true;
                break;
            case MAT_CORD:
                if (isLing) {
                    base = COL_LING_CORD_BASE; lit = COL_LING_CORD_LIT; shad = COL_LING_CORD_SHAD;
                } else if (isDusk) {
                    base = COL_DUSK_RED_BASE; lit = COL_DUSK_RED_LIT; shad = COL_DUSK_RED_SHAD;
                } else if (isNian) {
                    base = COL_NIAN_CORD_BASE; lit = COL_NIAN_CORD_LIT; shad = COL_OUTLINE;
                } else {
                    base = COL_CORD_BASE; lit = COL_CORD_LIT; shad = COL_CORD_SHAD;
                }
                break;
            case MAT_TAG:
                if (isLing) {
                    // Distinguish golden silk tassel vs dark wooden T-cork vs glossy amber-honey wine gourd (exact evalTag8 parity!)
                    Vec3 q{h.posLocal.x * invStXZ_, h.posLocal.y * invSqY_, h.posLocal.z * invStXZ_};
                    Vec3 pa = q - lingTasselCap_.a;
                    float th = clampf(dot(pa, lingTasselCap_.ba) * lingTasselCap_.inv, 0.0f, 1.0f);
                    float dTassel = length(pa - lingTasselCap_.ba * th) - (lingTasselCap_.ra + lingTasselCap_.dr * th);
                    Vec3 pg = lingGourdBasis_.mulT(q - lingGourdCenter_);
                    float dGourd = smin(
                        sdEllipsoid(pg - Vec3{0.0f,  0.085f, 0.0f}, {0.102f, 0.092f, 0.102f}),
                        sdEllipsoid(pg - Vec3{0.0f, -0.112f, 0.0f}, {0.140f, 0.132f, 0.140f}), 0.026f);
                    if (dTassel < dGourd) {
                        // Swaying golden silk tassel with delicate silky thread ridges
                        float rib = 0.5f + 0.5f * std::sin(std::atan2(pa.z, pa.x) * 8.0f);
                        base = lerpColor(COL_LING_TASSEL_BASE, COL_LING_TASSEL_LIT, rib * 0.28f);
                        lit  = COL_LING_TASSEL_LIT;
                        shad = COL_LING_TASSEL_SHAD;
                    } else if (pg.y > 0.158f) {
                        // Dark wooden T-stopper cork atop the gourd mouth
                        base = COL_LING_CORK_BASE; lit = COL_LING_CORK_LIT; shad = COL_LING_CORK_SHAD;
                    } else {
                        // Warm lacquered amber-orange double-bulb wine gourd
                        float neckSeam = 1.0f - smoothstep(0.0f, 0.012f, std::fabs(pg.y - 0.158f));
                        base = lerpColor(COL_LING_GOURD_BASE, COL_OUTLINE, neckSeam * 0.55f);
                        lit  = COL_LING_GOURD_LIT;
                        shad = COL_LING_GOURD_SHAD;
                    }
                } else if (isDusk) {
                    // Crimson vertical talisman tag bearing a bold stylized golden "Z" seal in the top ~40% (Ref 212957 & 221729)!
                    Vec3 q{h.posLocal.x * invStXZ_, h.posLocal.y * invSqY_, h.posLocal.z * invStXZ_};
                    Vec3 pt = leftTagBasis_.mulT(q - leftTagAnchor_);
                    pt.y += 0.198f;
                    float w = std::max(0.008f, aaWorld * 1.25f);
                    Vec2 uv{pt.z, pt.y};
                    float dZTop = sdSeg2D(uv, {-0.064f, 0.172f}, { 0.064f, 0.172f}) - 0.025f;
                    float dZMid = sdSeg2D(uv, { 0.052f, 0.166f}, {-0.052f, 0.062f}) - 0.026f;
                    float dZBot = sdSeg2D(uv, {-0.064f, 0.056f}, { 0.064f, 0.056f}) - 0.025f;
                    float dZ    = std::min({dZTop, dZMid, dZBot});
                    float goldFrac = 1.0f - smoothstep(-w, w, dZ);
                    base = lerpColor(COL_DUSK_RED_BASE, COL_DUSK_GOLD_BASE, goldFrac);
                    lit  = lerpColor(COL_DUSK_RED_LIT,  COL_DUSK_GOLD_LIT,  goldFrac);
                    shad = lerpColor(COL_DUSK_RED_SHAD, COL_DUSK_GOLD_SHAD, goldFrac);
                } else if (isNian) {
                    // Two-tone talisman tag: warm gold top ~36% + cinnabar red bottom ~64%!
                    Vec3 q{h.posLocal.x * invStXZ_, h.posLocal.y * invSqY_, h.posLocal.z * invStXZ_};
                    Vec3 pt = leftTagBasis_.mulT(q - leftTagAnchor_);
                    pt.y += 0.192f;
                    float splitW = std::max(0.010f, aaWorld * 1.4f);
                    float goldFrac = smoothstep(0.052f - splitW, 0.052f + splitW, pt.y);
                    base = lerpColor(COL_NIAN_RED_BASE, COL_NIAN_GOLD_BASE, goldFrac);
                    lit  = lerpColor(COL_NIAN_RED_LIT,  COL_NIAN_GOLD_LIT,  goldFrac);
                    shad = lerpColor(COL_NIAN_RED_SHAD, COL_NIAN_GOLD_SHAD, goldFrac);
                    // Crisp dark dividing line between gold top and red bottom
                    float divLine = 1.0f - smoothstep(0.0f, splitW * 1.15f, std::fabs(pt.y - 0.052f));
                    base = lerpColor(base, COL_OUTLINE, divLine * 0.55f);
                } else {
                    base = COL_TAG_BASE; lit = COL_TAG_LIT; shad = COL_TAG_SHAD;
                }
                break;
            case MAT_SPIKE:
                if (isLing) {
                    // Ling's 3 dorsal spikes are distinctly deeper royal indigo (#4652B8) than her periwinkle feet/horns!
                    base = COL_LING_SPIKE_BASE; lit = COL_LING_SPIKE_LIT; shad = COL_LING_SPIKE_SHAD;
                } else if (isDusk) {
                    base = COL_DUSK_TEAL_BASE; lit = COL_DUSK_TEAL_LIT; shad = COL_DUSK_TEAL_SHAD;
                } else if (isNian) {
                    base = COL_NIAN_RED_BASE; lit = COL_NIAN_RED_LIT; shad = COL_NIAN_RED_SHAD;
                } else {
                    base = COL_YEL_BASE; lit = COL_YEL_LIT; shad = COL_YEL_SHAD;
                }
                break;
            case MAT_FOOT:
                if (isLing) {
                    base = COL_LING_BLUE_BASE; lit = COL_LING_BLUE_LIT; shad = COL_LING_BLUE_SHAD;
                } else if (isDusk) {
                    base = COL_DUSK_TEAL_BASE; lit = COL_DUSK_TEAL_LIT; shad = COL_DUSK_TEAL_SHAD;
                } else if (isNian) {
                    base = COL_NIAN_RED_BASE; lit = COL_NIAN_RED_LIT; shad = COL_NIAN_RED_SHAD;
                } else {
                    base = COL_YEL_BASE; lit = COL_YEL_LIT; shad = COL_YEL_SHAD;
                }
                break;
            case MAT_TAIL:
                if (isLing) {
                    base = COL_LING_TAIL_BASE; lit = COL_LING_TAIL_LIT; shad = COL_LING_TAIL_SHAD;
                    if (h.aux > 0.02f) {
                        base = lerpColor(base, COL_LING_TAIL_FOLD, h.aux * 0.85f);
                        lit  = lerpColor(lit,  COL_LING_TAIL_SHAD, h.aux * 0.72f);
                    }
                } else if (isDusk) {
                    base = COL_DUSK_TEAL_BASE; lit = COL_DUSK_TEAL_LIT; shad = COL_DUSK_TEAL_SHAD;
                    if (h.aux > 0.02f) {
                        base = lerpColor(base, COL_DUSK_TAIL_SWRL, h.aux * 0.92f);
                        lit  = lerpColor(lit,  COL_DUSK_TEAL_SHAD, h.aux * 0.80f);
                    }
                } else if (isNian) {
                    base = COL_NIAN_TAIL_BASE; lit = COL_NIAN_TAIL_LIT; shad = COL_NIAN_TAIL_SHAD;
                    if (h.aux > 0.02f) {
                        base = lerpColor(base, COL_NIAN_TAIL_SWRL, h.aux * 0.90f);
                        lit  = lerpColor(lit,  COL_NIAN_TAIL_SHAD, h.aux * 0.80f);
                    }
                } else {
                    base = COL_TAIL_BASE; lit = COL_TAIL_LIT; shad = COL_TAIL_SHAD;
                    if (h.aux > 0.02f) {
                        base = lerpColor(base, COL_TAIL_SWIRL, h.aux * 0.90f);
                        lit  = lerpColor(lit,  COL_TAIL_SHAD,  h.aux * 0.80f);
                    }
                }
                break;
            default:
                return isDusk ? COL_DUSK_BODY_BASE : (isLing ? COL_LING_BODY_BASE : (isNian ? COL_NIAN_BODY_BASE : COL_BODY_BASE));
        }

        float ndl = dot(h.normalLoc, lightDirLocal_);
        float wrap = clampf(ndl * 0.55f + 0.55f, 0.0f, 1.0f);
        float shadeBand = lerpf(wrap, smoothstep(0.18f, 0.78f, wrap), 0.45f);

        float ao = 1.0f;
        // Skip redundant AO eval when far from any other part (major speedup on smooth white body!)
        if (computeAO && h.seamDist < AO_RANGE && (h.mask & (h.mask - 1u)) != 0u) {
            ao = clampf(0.50f + 0.50f * clampf(h.aoDist / AO_HEIGHT, 0.0f, 1.0f), 0.54f, 1.0f);
        }

        float bellyAO = smoothstep(-0.85f, 0.25f, h.normalLoc.y);
        float totalLit = clampf(shadeBand * ao * lerpf(0.75f, 1.0f, bellyAO), 0.0f, 1.0f);

        Color3 c = (totalLit < 0.68f)
            ? lerpColor(shad, base, totalLit / 0.68f)
            : lerpColor(base, lit,  (totalLit - 0.68f) / 0.32f);

        float ndv = clampf(h.normalCam.z, 0.0f, 1.0f);
        float rim = std::pow(1.0f - ndv, 2.8f) * smoothstep(-0.2f, 0.7f, h.normalCam.y);
        c = lerpColor(c, lit, rim * (isGlossyBead ? 0.50f : 0.22f));

        if (isGlossyBead) {
            Vec3 halfV = normalize(lightDirLocal_ - rayDirLocal_);
            float spec = std::pow(clampf(dot(h.normalLoc, halfV), 0.0f, 1.0f), 32.0f);
            c = lerpColor(c, Color3{1.0f, 1.0f, 1.0f}, spec * 0.95f);
            // Smooth analytical crease between adjacent spherical beads (using grazing ndv on tiny sphere!)
            float beadEdge = smoothstep(0.42f, 0.12f, ndv) * 0.38f;
            c = lerpColor(c, COL_OUTLINE, beadEdge);
        }

        // Crisp analytic AA dark rim around the flat vermilion-red tag so it pops cleanly over the white flank!
        if (h.mat == MAT_TAG) {
            float borderW = std::max(0.010f, aaWorld * 1.15f);
            float tagRim = 1.0f - smoothstep(0.0f, borderW, h.aux);
            c = lerpColor(c, COL_OUTLINE, tagRim * 0.62f);
        }

        // Exact continuous SDF material-seam anti-aliased cel ink line (gated to true intersections only!)
        float seamWidth = std::max(0.011f, aaWorld * 1.25f);
        if (h.seamDist < seamWidth && h.otherMat != MAT_NONE) {
            // Compute normal of the second material using its TRUE baseline distance at posLocal!
            Vec3 n2 = calcNormalFast(h.posLocal, h.otherMat, h.otherDist);
            float ndot = dot(h.normalLoc, n2);
            if (ndot < 0.65f) {
                float normSep = std::max(length(h.normalLoc - n2), 0.35f);
                float trueSeam = h.seamDist / normSep;
                if (trueSeam < seamWidth) {
                    float seamA = (1.0f - smoothstep(0.0f, seamWidth, trueSeam)) * smoothstep(0.65f, 0.25f, ndot);
                    float strength = (h.mat == MAT_CORD || h.otherMat == MAT_CORD) ? 0.42f : 0.46f;
                    c = lerpColor(c, COL_OUTLINE, seamA * strength);
                }
            }
        }

        return c;
    }

    float evalGroundShadow(float cx, float cy, const ShuPose& pose) const {
        float hLift = clampf(pose.bounceY, 0.0f, 0.6f);
        float shrink = 1.0f - hLift * 0.42f;
        float sy = cy - (-0.05f);
        float rx = 0.70f * shrink * lerpf(1.0f, 0.72f, longAmt_);
        float ry = 0.26f * shrink;
        float r = std::hypot(cx / std::max(rx, 0.1f), sy / std::max(ry, 0.08f));
        float a = (1.0f - smoothstep(0.35f, 1.05f, r)) * (0.24f - hLift * 0.14f);
        return clampf(a, 0.0f, 0.28f);
    }

    float evalRainbowTrail(float cx, float cy, const ShuPose& pose, bool stickerBorder, Color3& outCol) const {
        if (trailVis_ <= 0.01f) return 0.0f;
        // Evaluate in exact 3D-projected rump frame (isotropic camera units, foreshortened smoothly along trailDir_)
        Vec2 d{cx - trailAnchor_.x, cy - trailAnchor_.y};
        float lx = dot(d, trailDir_);
        float ly = dot(d, trailPerp_);
        const float L = trailLenScale_;

        if (bean_ == BeanId::Nian) {
            // Cel-shaded cartoon dragon fire-jet (喷火推进) anchored inside Nian's 3D rump!
            if (lx < -0.14f || lx > 1.04f * L + 0.08f || std::fabs(ly) > 0.52f) return 0.0f;

            float aa = invPxPerUnit_ * 1.4f;
            float ph = pose.fxPhase * 19.0f;
            float s1 = std::sin(ph), c1 = std::cos(ph * 0.85f);
            float s2 = std::sin(ph * 1.35f + 1.1f), c2 = std::cos(ph * 1.20f + 0.6f);
            float s3 = std::sin(ph * 1.55f + 2.4f);

            // Outer billowing fire-blast silhouette starting inside rump (lx=0) so zero gap can ever appear!
            Vec2 lp{lx, ly};
            float dBelly = sdTaperedSeg2D(lp, {0.00f, 0.00f}, {0.46f * L, 0.01f + 0.025f * s1}, 0.175f, 0.242f);
            float dLance = sdTaperedSeg2D(lp, {0.38f * L, 0.01f + 0.02f * s1},
                                          {(0.88f + 0.06f * s2) * L, 0.04f + 0.055f * c1}, 0.210f, 0.016f);
            float dJet   = smin(dBelly, dLance, 0.072f);

            float dUp1   = sdTaperedSeg2D(lp, {0.26f * L,  0.10f}, {(0.65f + 0.06f * c2) * L,  0.31f + 0.045f * s2}, 0.114f, 0.014f);
            float dLow1  = sdTaperedSeg2D(lp, {0.28f * L, -0.09f}, {(0.68f + 0.05f * s1) * L, -0.25f + 0.040f * c2}, 0.104f, 0.014f);
            float dUp2   = sdTaperedSeg2D(lp, {0.52f * L,  0.07f}, {(0.90f + 0.06f * s3) * L,  0.22f + 0.045f * c1}, 0.078f, 0.012f);
            float dLicks = std::min({dUp1, dLow1, dUp2});
            float dFlame = smin(dJet, dLicks, 0.046f);
            float ripple = 0.015f * std::sin(lx * 14.0f - ph * 1.4f)
                         * smoothstep(0.16f * L, 0.38f * L, lx) * (1.0f - smoothstep(0.78f * L, 0.96f * L, lx));
            dFlame -= ripple;

            // Mid molten-orange nested flame layer
            float dMidMain = sdTaperedSeg2D(lp, {0.02f, 0.00f}, {(0.76f + 0.05f * s2) * L, 0.025f + 0.035f * c1}, 0.145f, 0.018f);
            float dMidUp   = sdTaperedSeg2D(lp, {0.24f * L,  0.06f}, {(0.52f + 0.04f * c2) * L,  0.20f + 0.030f * s2}, 0.076f, 0.012f);
            float dMidLow  = sdTaperedSeg2D(lp, {0.26f * L, -0.05f}, {(0.55f + 0.04f * s1) * L, -0.16f + 0.025f * c2}, 0.070f, 0.012f);
            float dMid     = smin(dMidMain, std::min(dMidUp, dMidLow), 0.038f);

            // Superheated golden & white-hot thruster core
            float dGold = sdTaperedSeg2D(lp, {0.04f, 0.00f}, {(0.63f + 0.04f * s1) * L, 0.01f + 0.02f * c1}, 0.118f, 0.016f);
            float dHot  = sdTaperedSeg2D(lp, {0.06f, 0.00f}, {(0.45f + 0.025f * s2) * L, 0.00f}, 0.084f, 0.014f);

            // 4 detached flying cartoon fire-sparks streaming backward along trailDir_!
            float dSparks = 1e5f;
            float dSparkCore = 1e5f;
            for (int i = 0; i < 4; ++i) {
                float u = std::fmod(pose.fxPhase * 2.4f + i * 0.25f, 1.0f);
                float sx = lerpf(0.54f, 0.93f, u) * L;
                float sy = ((i & 1) ? 0.23f : -0.19f) + ((i < 2) ? 0.09f : -0.04f) * u
                         + 0.045f * std::sin(u * TAU + i * 1.7f);
                float sr = lerpf(0.050f, 0.015f, u);
                float ds = sdTaperedSeg2D(lp, {sx - sr * 0.85f, sy}, {sx + sr * 0.85f, sy + sr * 0.25f}, sr, sr * 0.55f);
                dSparks = std::min(dSparks, ds);
                dSparkCore = std::min(dSparkCore, ds + sr * 0.42f);
            }

            float dAll = std::min(dFlame, dSparks);
            const float stickPad = stickerBorder ? 0.034f : 0.015f;
            float outA = 1.0f - smoothstep(-aa, aa, dAll - stickPad);
            if (outA <= 0.01f) return 0.0f;

            float inkA   = 1.0f - smoothstep(-aa, aa, dAll - 0.015f);
            float redA   = 1.0f - smoothstep(-aa, aa, dFlame);
            float orgA   = 1.0f - smoothstep(-aa, aa, dMid);
            float goldA  = 1.0f - smoothstep(-aa, aa, dGold);
            float hotA   = 1.0f - smoothstep(-aa, aa, dHot);
            float spkA   = 1.0f - smoothstep(-aa, aa, dSparks);
            float spkInA = 1.0f - smoothstep(-aa, aa, dSparkCore);

            float invO = 1.0f / std::max(outA, 1e-4f);
            Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, inkA * invO) : COL_OUTLINE;
            c = lerpColor(c, Color3::fromHex(0xE63222), redA * invO);   // cinnabar crimson outer flame
            c = lerpColor(c, Color3::fromHex(0xF25022), spkA * invO);   // flying embers
            c = lerpColor(c, Color3::fromHex(0xFF831F), orgA * invO);   // blazing molten orange
            c = lerpColor(c, Color3::fromHex(0xFFE664), spkInA * invO); // glowing ember center
            c = lerpColor(c, Color3::fromHex(0xFFE656), goldA * invO);  // bright lemon-gold core
            c = lerpColor(c, Color3::fromHex(0xFFF9C8), hotA * invO);   // white-hot throat
            outCol = c;
            return outA * trailVis_;
        }

        if (bean_ == BeanId::Dusk) {
            // Dusk Bean: lush 3D-attached Chinese Shuimo Calligraphy & Jade-Teal Brushstroke Ribbon (泼墨冲刺) + flying droplets!
            if (lx < -0.14f || lx > 1.12f * L + 0.08f || std::fabs(ly) > 0.56f) return 0.0f;
            float aa = invPxPerUnit_ * 1.4f;
            float ph = pose.fxPhase * 15.0f;
            float s1 = std::sin(ph), c1 = std::cos(ph * 0.85f);
            float s2 = std::sin(ph * 1.35f + 1.1f), c2 = std::cos(ph * 1.20f + 0.7f);
            float wave = 0.055f * std::sin(lx * 7.5f - ph) * smoothstep(0.10f * L, 0.42f * L, lx);
            Vec2 lp{lx, ly - wave};

            // Layer 1: Bold billowing sumi-ink brushstroke belly sweeping into flicked calligraphy "飞白" tips!
            float dBelly = sdTaperedSeg2D(lp, {0.00f, 0.00f}, {0.48f * L, 0.01f + 0.025f * s1}, 0.185f, 0.240f);
            float dLance = sdTaperedSeg2D(lp, {0.40f * L, 0.01f + 0.02f * s1},
                                          {(0.98f + 0.05f * s2) * L, 0.03f + 0.045f * c1}, 0.218f, 0.018f);
            float dStroke = smin(dBelly, dLance, 0.068f);

            float dUp1  = sdTaperedSeg2D(lp, {0.26f * L,  0.10f}, {(0.76f + 0.05f * c2) * L,  0.34f + 0.040f * s2}, 0.122f, 0.015f);
            float dLow1 = sdTaperedSeg2D(lp, {0.28f * L, -0.09f}, {(0.78f + 0.05f * s1) * L, -0.28f + 0.036f * c2}, 0.112f, 0.015f);
            float dUp2  = sdTaperedSeg2D(lp, {0.54f * L,  0.07f}, {(0.96f + 0.05f * s1) * L,  0.22f + 0.040f * c1}, 0.082f, 0.013f);
            float dInk  = smin(dStroke, std::min({dUp1, dLow1, dUp2}), 0.048f);

            // Layer 2: Generous vibrant jade-teal mineral pigment ribbon + bright celadon calligraphy highlight!
            float dJadeMain = sdTaperedSeg2D(lp, {0.02f, 0.01f}, {(0.86f + 0.04f * s2) * L, 0.025f + 0.035f * c1}, 0.158f, 0.022f);
            float dJadeUp   = sdTaperedSeg2D(lp, {0.24f * L,  0.07f}, {(0.64f + 0.04f * c2) * L,  0.24f + 0.030f * s2}, 0.084f, 0.014f);
            float dJadeLow  = sdTaperedSeg2D(lp, {0.26f * L, -0.06f}, {(0.64f + 0.04f * s1) * L, -0.19f + 0.025f * c2}, 0.074f, 0.014f);
            float dJade     = smin(dJadeMain, std::min(dJadeUp, dJadeLow), 0.040f);
            float dCeladon  = sdTaperedSeg2D(lp, {0.06f, 0.035f}, {(0.68f + 0.03f * s1) * L, 0.05f + 0.025f * c1}, 0.098f, 0.016f);
            float dMintCore = sdTaperedSeg2D(lp, {0.08f, 0.045f}, {(0.46f + 0.02f * s2) * L, 0.04f}, 0.054f, 0.012f);

            // Layer 3: 6 varied-size detached flying ink & jade-pigment splatter droplets!
            float dDrops = 1e5f;
            float dDropJade = 1e5f;
            Vec2 rawLp{lx, ly};
            for (int i = 0; i < 6; ++i) {
                float u = std::fmod(pose.fxPhase * 2.1f + i * 0.1667f, 1.0f);
                float sx = lerpf(0.54f, 1.02f, u) * L;
                float sy = ((i & 1) ? 0.25f : -0.22f) + ((i % 3 == 0) ? 0.11f : ((i % 3 == 1) ? -0.04f : 0.03f)) * u
                         + 0.042f * std::sin(u * TAU + i * 1.4f);
                float sr = lerpf((i % 2 == 0) ? 0.054f : 0.044f, 0.016f, u);
                float dd = sdTaperedSeg2D(rawLp, {sx - sr * 0.75f, sy}, {sx + sr * 0.75f, sy + sr * 0.22f}, sr, sr * 0.58f);
                dDrops = std::min(dDrops, dd);
                if (i == 1 || i == 4) dDropJade = std::min(dDropJade, dd + sr * 0.22f);
            }

            float dAll = std::min(dInk, dDrops);
            const float stickPad = stickerBorder ? 0.034f : 0.015f;
            float outA = 1.0f - smoothstep(-aa, aa, dAll - stickPad);
            if (outA <= 0.01f) return 0.0f;

            float rimA  = 1.0f - smoothstep(-aa, aa, dAll - 0.014f);
            float inkA  = 1.0f - smoothstep(-aa, aa, dAll);
            float jadeA = 1.0f - smoothstep(-aa, aa, dJade);
            float celA  = 1.0f - smoothstep(-aa, aa, dCeladon);
            float mintA = 1.0f - smoothstep(-aa, aa, dMintCore);
            float djA   = 1.0f - smoothstep(-aa, aa, dDropJade);

            float invO = 1.0f / std::max(outA, 1e-4f);
            Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, rimA * invO) : COL_OUTLINE;
            c = lerpColor(c, Color3::fromHex(0x1C2227), inkA * invO);        // lush deep sumi-ink edge
            c = lerpColor(c, Color3::fromHex(0x289B8E), jadeA * invO);       // vibrant jade-teal mineral wash
            c = lerpColor(c, Color3::fromHex(0x5AD0BE), celA * invO);        // bright celadon brushstroke crest
            c = lerpColor(c, Color3::fromHex(0xA6F2E2), mintA * invO);       // luminous water-ink highlight
            c = lerpColor(c, Color3::fromHex(0x52C9B7), djA * invO);         // bright jade pigment droplets
            outCol = c;
            return outA * trailVis_;
        }

        if (bean_ == BeanId::Ling) {
            // Ling Bean: lush 3D-attached Azure & Mist-White Auspicious Cloud-Scroll + Poetic Starlight Ribbon (踏云冲刺)!
            if (lx < -0.14f || lx > 1.02f * L + 0.08f || std::fabs(ly) > 0.62f) return 0.0f;
            float aa = invPxPerUnit_ * 1.4f;
            float ph = pose.fxPhase * 13.5f;
            float wave = 0.056f * std::sin(lx * 7.0f - ph) * smoothstep(0.08f * L, 0.36f * L, lx);
            Vec2 lp{lx, ly - wave};

            // Layer 1: Bold billowing auspicious cloud-scroll ribbon flaring ABOVE, BELOW, and PAST Ling's butterfly tail!
            float dStream = sdTaperedSeg2D(lp, {0.00f, 0.00f}, {0.92f * L, 0.02f}, 0.195f, 0.046f);
            float dPuff1  = length(lp - Vec2{0.26f * L,  0.22f + 0.02f * std::sin(ph)}) - 0.175f;
            float dPuff2  = length(lp - Vec2{0.40f * L, -0.20f + 0.02f * std::cos(ph)}) - 0.168f;
            float dPuff3  = length(lp - Vec2{0.58f * L,  0.22f - 0.02f * std::sin(ph * 1.2f)}) - 0.155f;
            float dPuff4  = length(lp - Vec2{0.74f * L, -0.15f + 0.02f * std::cos(ph * 1.1f)}) - 0.132f;
            float dCurlU  = sdTaperedSeg2D(lp, {0.34f * L,  0.16f}, {0.88f * L,  0.35f + 0.03f * std::sin(ph)}, 0.115f, 0.026f);
            float dCurlL  = sdTaperedSeg2D(lp, {0.36f * L, -0.14f}, {0.90f * L, -0.30f + 0.03f * std::cos(ph)}, 0.105f, 0.024f);
            float dCloud  = smin(smin(dStream, std::min({dPuff1, dPuff2, dPuff3, dPuff4}), 0.058f),
                                 std::min(dCurlU, dCurlL), 0.050f);

            // Luminous sky-azure cloud body + generous snowy mist-white billowing core across BOTH stream and puffs!
            float dMid  = dCloud + 0.022f;
            float dCore = std::min(dCloud + 0.068f,
                                   sdTaperedSeg2D(lp, {0.06f, 0.02f}, {0.84f * L, 0.02f}, 0.145f, 0.042f));

            // Layer 2: 4 trailing fluffy mini cloud puffs & 4 bold poetic pale-gold 4-point starlights!
            float dMiniClouds = 1e5f;
            float dStars = 1e5f;
            Vec2 rawLp{lx, ly};
            for (int i = 0; i < 4; ++i) {
                float u = std::fmod(pose.fxPhase * 1.85f + i * 0.25f, 1.0f);
                float sx = lerpf(0.56f, 0.91f, u) * L;
                float sy = ((i & 1) ? 0.27f : -0.24f) + ((i < 2) ? 0.09f : -0.05f) * u
                         + 0.038f * std::sin(u * TAU + i * 1.6f);
                float cr = lerpf(0.064f, 0.026f, u);
                float dc = smin(length(rawLp - Vec2{sx, sy}) - cr,
                                length(rawLp - Vec2{sx - cr * 0.65f, sy - cr * 0.18f}) - cr * 0.72f, 0.016f);
                dMiniClouds = std::min(dMiniClouds, dc);

                float su = std::fmod(pose.fxPhase * 2.1f + i * 0.25f + 0.10f, 1.0f);
                float stx = lerpf(0.48f, 0.90f, su) * L;
                float sty = ((i & 1) ? -0.25f : 0.28f) + ((i < 2) ? 0.06f : -0.05f) * su
                          + 0.042f * std::cos(su * TAU + i * 2.1f);
                float sz = lerpf(0.084f, 0.044f, su) * (0.80f + 0.20f * std::sin(pose.fxPhase * 11.0f + i * 1.8f));
                Vec2 sp{std::fabs(rawLp.x - stx), std::fabs(rawLp.y - sty)};
                float ds = std::min((sp.x + sp.y - sz) * 0.707f,
                                    std::min(std::max(sp.x - sz * 0.26f, sp.y - sz),
                                             std::max(sp.y - sz * 0.26f, sp.x - sz)));
                dStars = std::min(dStars, ds);
            }

            float dAll = std::min({dCloud, dMiniClouds, dStars});
            const float stickPad = stickerBorder ? 0.034f : 0.015f;
            float outA = 1.0f - smoothstep(-aa, aa, dAll - stickPad);
            if (outA <= 0.01f) return 0.0f;

            float rimA  = 1.0f - smoothstep(-aa, aa, dAll - 0.014f);
            float cldA  = 1.0f - smoothstep(-aa, aa, std::min(dCloud, dMiniClouds));
            float midA  = 1.0f - smoothstep(-aa, aa, std::min(dMid, dMiniClouds + 0.012f));
            float coreA = 1.0f - smoothstep(-aa, aa, std::min(dCore, dMiniClouds + 0.026f));
            float strA  = 1.0f - smoothstep(-aa, aa, dStars);

            float invO = 1.0f / std::max(outA, 1e-4f);
            Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, rimA * invO) : COL_OUTLINE;
            c = lerpColor(c, Color3::fromHex(0x4156B4), cldA * invO);   // crisp indigo auspicious cloud rim
            c = lerpColor(c, Color3::fromHex(0x78A4F5), midA * invO);   // luminous sky-azure billowing cloud body
            c = lerpColor(c, Color3::fromHex(0xECF6FF), coreA * invO);  // bright snowy mist-white cloud crest!
            c = lerpColor(c, Color3::fromHex(0xFCE27E), strA * invO);   // bright poetic pale-gold 4-point starlights!
            outCol = c;
            return outA * trailVis_;
        }

        // Shu Bean: 3D-attached pastel rainbow ribbon streaming cleanly out behind her rump across all 360° turns!
        if (lx < 0.0f || lx > 0.98f * L || std::fabs(ly) > 0.34f) return 0.0f;

        float wave = 0.055f * std::sin(lx * 7.5f - pose.fxPhase * 14.0f);
        float ty = ly - wave;
        float halfBand = 0.23f;
        if (std::fabs(ty) > halfBand) return 0.0f;

        float u = (ty + halfBand) / (2.0f * halfBand);
        static constexpr Color3 PASTEL[4] = {
            Color3::fromHex(0x98D8F5),
            Color3::fromHex(0xB8E6B0),
            Color3::fromHex(0xFBE482),
            Color3::fromHex(0xF8A8B8),
        };
        int band = std::clamp(static_cast<int>(u * 4.0f), 0, 3);
        outCol = PASTEL[band];

        float fadeX = smoothstep(0.04f, 0.20f * L, lx) * (1.0f - smoothstep(0.66f * L, 0.96f * L, lx));
        float fadeY = 1.0f - smoothstep(halfBand - 0.04f, halfBand, std::fabs(ty));
        return fadeX * fadeY * 0.85f * trailVis_;
    }

    // Center (x, y) and life phase (z) of floating letter i; outS = its half size
    static Vec3 zzzLetter(float fxPhase, int i, float& outS) {
        float ph = std::fmod(fxPhase * 0.42f + i * 0.5f, 1.0f);
        outS = lerpf(0.060f, 0.115f, ph);
        return {-0.34f - ph * 0.30f + 0.05f * std::sin(ph * TAU), 1.12f + ph * 0.46f, ph};
    }

    static float sdTaperedSeg2D(const Vec2& p, const Vec2& a, const Vec2& b, float ra, float rb) {
        Vec2 pa = p - a, ba = b - a;
        float h = clampf(dot(pa, ba) / std::max(dot(ba, ba), 1e-6f), 0.0f, 1.0f);
        return length(pa - ba * h) - lerpf(ra, rb, h);
    }

    // Plump red chili pepper pillow composited BEHIND Nian's sleeping cheek (Ref 171539)!
    float evalNianChiliBg(float cx, float cy, float chiliCx, float chiliCy, float chiliDir,
                          const ShuPose& pose, Color3& outCol) const {
        float aa = invPxPerUnit_ * 1.4f;
        Vec2 cp{(cx - chiliCx) * chiliDir, cy - chiliCy};
        if (std::fabs(cp.x) >= 0.46f || std::fabs(cp.y) >= 0.34f) return 0.0f;

        float dTip  = sdTaperedSeg2D(cp, {-0.25f, -0.05f}, {-0.01f, -0.06f}, 0.054f, 0.138f);
        float dBody = sdTaperedSeg2D(cp, {-0.01f, -0.06f}, { 0.16f,  0.01f}, 0.138f, 0.148f);
        float dPod  = smin(dTip, dBody, 0.058f);

        // Crisp 3-prong green leaf calyx + curved stem pointing outward
        float dC1   = sdTaperedSeg2D(cp, {0.14f,  0.03f}, {0.20f,  0.10f}, 0.044f, 0.015f);
        float dC2   = sdTaperedSeg2D(cp, {0.16f,  0.00f}, {0.24f,  0.02f}, 0.050f, 0.018f);
        float dC3   = sdTaperedSeg2D(cp, {0.15f, -0.03f}, {0.21f, -0.08f}, 0.040f, 0.015f);
        float dStem = sdTaperedSeg2D(cp, {0.21f,  0.03f}, {0.33f,  0.13f}, 0.025f, 0.016f);
        float dGreen = std::min({dC1, dC2, dC3, dStem});
        float dAll   = std::min(dPod, dGreen);

        float env    = clampf(pose.fxZzz, 0.0f, 1.0f);
        float stickA = (1.0f - smoothstep(-aa, aa, dAll - 0.038f)) * env;
        float inkA   = (1.0f - smoothstep(-aa, aa, dAll - 0.017f)) * env;
        float podA   = (1.0f - smoothstep(-aa, aa, dPod)) * env;
        float grnA   = (1.0f - smoothstep(-aa, aa, dGreen)) * env;
        if (stickA <= 0.01f) return 0.0f;

        float invS = 1.0f / std::max(stickA, 1e-4f);
        Color3 c = lerpColor(COL_STICKER, COL_OUTLINE, inkA * invS);
        float hi = 1.0f - smoothstep(0.0f, 0.050f, sdSeg2D(cp, {-0.08f, -0.01f}, {0.08f, 0.05f}));
        float shade = smoothstep(-0.14f, 0.08f, cp.y);
        Color3 redBase = lerpColor(Color3::fromHex(0xB81E1A), Color3::fromHex(0xE02F24), shade);
        Color3 redCol  = lerpColor(redBase, Color3::fromHex(0xFA7E68), hi * 0.55f);
        c = lerpColor(c, redCol, podA * invS);
        // Dark crisp inner seam between green calyx and red chili pod
        float grnInk = (1.0f - smoothstep(-aa, aa, dGreen - 0.014f)) * env;
        c = lerpColor(c, COL_OUTLINE, grnInk * invS * 0.85f);
        c = lerpColor(c, Color3::fromHex(0x3B9E47), grnA * invS);
        outCol = c;
        return stickA;
    }

    // Rolled traditional Chinese painting scroll bolster pillow composited BEHIND Dusk's sleeping cheek!
    float evalDuskScrollBg(float cx, float cy, float propCx, float propCy, float propDir,
                           const ShuPose& pose, bool stickerBorder, Color3& outCol) const {
        float aa = invPxPerUnit_ * 1.4f;
        Vec2 cp{(cx - propCx) * propDir, cy - propCy};
        if (std::fabs(cp.x) >= 0.50f || std::fabs(cp.y) >= 0.36f) return 0.0f;

        // Nearly horizontal (~7 deg) cozy bolster scroll with symmetrical jade/gold end rollers + crimson silk center tie!
        constexpr float ca = 0.992f, sa = 0.122f;
        Vec2 rp{cp.x * ca + cp.y * sa, -cp.x * sa + cp.y * ca};

        // Parchment scroll cylinder (clean rounded rectangle cylinder silhouette!)
        Vec2 rq{std::fabs(rp.x) - 0.185f, std::fabs(rp.y) - 0.088f};
        float dRoll = length(Vec2{std::max(rq.x, 0.0f), std::max(rq.y, 0.0f)})
                    + std::min(std::max(rq.x, rq.y), 0.0f) - 0.022f;
        // Symmetrical jade-teal roller spindles (轴头) protruding cleanly from BOTH left & right ends!
        float dKnobL = sdTaperedSeg2D(rp, {-0.305f, 0.0f}, {-0.205f, 0.0f}, 0.056f, 0.062f);
        float dKnobR = sdTaperedSeg2D(rp, { 0.205f, 0.0f}, { 0.305f, 0.0f}, 0.062f, 0.056f);
        float dKnobs = std::min(dKnobL, dKnobR);
        // Crimson silk tie ribbon wrapped around the middle + twin fluttering ribbon tails!
        float dRibbon = sdTaperedSeg2D(rp, {0.00f, -0.106f}, {0.00f, 0.106f}, 0.036f, 0.036f);
        float dTail1  = sdTaperedSeg2D(rp, {0.00f, -0.092f}, {0.085f, -0.185f}, 0.022f, 0.012f);
        float dTail2  = sdTaperedSeg2D(rp, {-0.01f, -0.092f}, {-0.065f, -0.175f}, 0.018f, 0.011f);
        float dTails  = std::min(dTail1, dTail2);
        float dAll    = std::min({dRoll, dKnobs, dTails});

        float env    = clampf(pose.fxZzz, 0.0f, 1.0f);
        const float outerPad = stickerBorder ? 0.038f : 0.017f;
        float stickA = (1.0f - smoothstep(-aa, aa, dAll - outerPad)) * env;
        float inkA   = (1.0f - smoothstep(-aa, aa, dAll - 0.017f)) * env;
        float rollA  = (1.0f - smoothstep(-aa, aa, dRoll)) * env;
        float knobA  = (1.0f - smoothstep(-aa, aa, dKnobs)) * env;
        float ribMask = std::min(std::max(dRibbon, dRoll - 0.008f), dTails);
        float ribA   = (1.0f - smoothstep(-aa, aa, ribMask)) * env;
        if (stickA <= 0.01f) return 0.0f;

        float invS = 1.0f / std::max(stickA, 1e-4f);
        Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, inkA * invS) : COL_OUTLINE;

        // Symmetrical jade-teal roller spindles with bright antique gold collar rings!
        float shade = smoothstep(-0.10f, 0.09f, rp.y);
        Color3 jadeKnob = lerpColor(COL_DUSK_TEAL_SHAD, COL_DUSK_TEAL_LIT, shade * 0.90f);
        float collarMask = 1.0f - smoothstep(0.0f, 0.018f, std::fabs(std::fabs(rp.x) - 0.222f));
        Color3 knobCol = lerpColor(jadeKnob, lerpColor(COL_DUSK_GOLD_SHAD, COL_DUSK_GOLD_LIT, shade), collarMask);
        c = lerpColor(c, knobCol, knobA * invS);

        // Shaded antique parchment cylinder + subtle rolled-paper edge rings + delicate mountain-ink stroke
        Color3 papCol = lerpColor(Color3::fromHex(0xC6AE86), Color3::fromHex(0xEFE1C3), shade);
        float dEdgeCurl = std::min(std::fabs(rp.x - 0.165f), std::fabs(rp.x + 0.165f)) - 0.008f;
        papCol = lerpColor(papCol, Color3::fromHex(0x9E8460), (1.0f - smoothstep(-aa, aa, dEdgeCurl)) * 0.72f);
        float dInkBrush = sdSeg2D(rp, {-0.13f, 0.025f}, {-0.055f, -0.025f}) - 0.014f;
        papCol = lerpColor(papCol, Color3::fromHex(0x364046), (1.0f - smoothstep(-aa, aa, dInkBrush)) * 0.48f);
        // Dark seam separating parchment body from outer rollers
        float rollInk = (1.0f - smoothstep(-aa, aa, dRoll - 0.014f)) * env;
        c = lerpColor(c, COL_OUTLINE, rollInk * invS * 0.85f);
        c = lerpColor(c, papCol, rollA * invS);

        // Crimson-red silk tie ribbon + crisp dark seam!
        float ribInk = (1.0f - smoothstep(-aa, aa, ribMask - 0.012f)) * env;
        c = lerpColor(c, COL_OUTLINE, ribInk * invS * 0.88f);
        Color3 ribCol = lerpColor(COL_DUSK_RED_SHAD, COL_DUSK_RED_LIT, shade * 0.90f);
        c = lerpColor(c, ribCol, ribA * invS);
        outCol = c;
        return stickA;
    }

    // Tilted Qinghua blue-and-white porcelain wine jar ("青花酒坛") composited BEHIND Ling's sleeping cheek!
    float evalLingWineJarBg(float cx, float cy, float propCx, float propCy, float propDir,
                            const ShuPose& pose, bool stickerBorder, Color3& outCol) const {
        float aa = invPxPerUnit_ * 1.4f;
        Vec2 cp{(cx - propCx) * propDir, cy - propCy};
        if (std::fabs(cp.x) >= 0.56f || std::fabs(cp.y) >= 0.46f) return 0.0f;

        // Tilt OUTWARD (~20 deg away from Ling's cheek!) so neck, ochre cloth cap & crimson ribbon shine unobstructed!
        constexpr float ca = 0.940f, sa = 0.342f;
        Vec2 jp{(cp.x * ca - cp.y * sa) / 1.08f, (cp.x * sa + cp.y * ca) / 1.08f};

        // Plump porcelain jar belly + short neck + flared lip + cloth/wood stopper cap with red seal ribbon!
        float dBelly = (length(Vec2{jp.x / 0.195f, (jp.y + 0.020f) / 0.180f}) - 1.0f) * 0.185f;
        float dNeck  = sdTaperedSeg2D(jp, {0.0f, 0.125f}, {0.0f, 0.215f}, 0.088f, 0.100f);
        float dJar   = smin(dBelly, dNeck, 0.024f);
        float dCap   = (length(Vec2{jp.x / 0.108f, (jp.y - 0.232f) / 0.060f}) - 1.0f) * 0.074f;
        float dTie   = sdTaperedSeg2D(jp, {-0.088f, 0.172f}, {0.088f, 0.172f}, 0.024f, 0.024f);
        float dTail  = sdTaperedSeg2D(jp, {0.070f, 0.164f}, {0.155f, 0.088f}, 0.020f, 0.011f);
        float dAll   = std::min({dJar, dCap, dTie, dTail}) * 1.08f;
        dJar *= 1.08f; dCap *= 1.08f; dTie *= 1.08f; dTail *= 1.08f;

        float env    = clampf(pose.fxZzz, 0.0f, 1.0f);
        const float outerPad = stickerBorder ? 0.036f : 0.016f;
        float stickA = (1.0f - smoothstep(-aa, aa, dAll - outerPad)) * env;
        float inkA   = (1.0f - smoothstep(-aa, aa, dAll - 0.016f)) * env;
        float jarA   = (1.0f - smoothstep(-aa, aa, dJar)) * env;
        float capA   = (1.0f - smoothstep(-aa, aa, dCap)) * env;
        float tieA   = (1.0f - smoothstep(-aa, aa, std::min(dTie, dTail))) * env;
        if (stickA <= 0.01f) return 0.0f;

        float invS = 1.0f / std::max(stickA, 1e-4f);
        Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, inkA * invS) : COL_OUTLINE;

        // Glossy white-mist porcelain body with cobalt-blue Qinghua cloud-wave waist band!
        float shade = smoothstep(-0.18f, 0.14f, jp.y - jp.x * 0.35f);
        Color3 porcCol = lerpColor(Color3::fromHex(0xB8CBE0), Color3::fromHex(0xF4F8FD), shade);
        float waveBand = std::fabs(jp.y + 0.015f - 0.020f * std::sin(jp.x * 26.0f)) - 0.036f;
        float bandTrim = std::min(std::fabs(jp.y - 0.048f), std::fabs(jp.y + 0.078f)) - 0.008f;
        float qinghuaA = 1.0f - smoothstep(-aa, aa, std::min(waveBand, bandTrim));
        porcCol = lerpColor(porcCol, Color3::fromHex(0x3D58B8), qinghuaA * 0.85f);
        float hi = 1.0f - smoothstep(0.0f, 0.055f, length(jp - Vec2{-0.075f, 0.055f}));
        porcCol = lerpColor(porcCol, Color3{1.0f, 1.0f, 1.0f}, hi * 0.65f);
        c = lerpColor(c, porcCol, jarA * invS);

        // Warm ochre cloth/cork stopper cap + crimson seal cord!
        float capInk = (1.0f - smoothstep(-aa, aa, dCap - 0.013f)) * env;
        c = lerpColor(c, COL_OUTLINE, capInk * invS * 0.85f);
        Color3 capCol = lerpColor(Color3::fromHex(0x8E563B), Color3::fromHex(0xC2865E), shade);
        c = lerpColor(c, capCol, capA * invS);
        float tieInk = (1.0f - smoothstep(-aa, aa, std::min(dTie, dTail) - 0.011f)) * env;
        c = lerpColor(c, COL_OUTLINE, tieInk * invS * 0.85f);
        c = lerpColor(c, Color3::fromHex(0xD43F35), tieA * invS);
        outCol = c;
        return stickA;
    }

    float evalForegroundFx(float cx, float cy, const ShuPose& pose, bool stickerBorder, Color3& outCol) const {
        float aa = invPxPerUnit_ * 1.4f;
        const bool isNian = (bean_ == BeanId::Nian);
        const bool isDusk = (bean_ == BeanId::Dusk);
        const bool isLing = (bean_ == BeanId::Ling);

        if (pose.fxShock > 0.05f) {
            Vec2 p{cx - 0.04f, cy - (1.16f + pose.bounceY)};
            const float shockPad = 0.044f + aa;
            if (std::fabs(p.x) < 0.43f + shockPad && p.y > -0.05f - shockPad && p.y < 0.44f + shockPad) {
                if (isLing) {
                    // 3 curved azure-cyan cloud-splash plumes + 3 bright pale-gold startled drops!
                    float dP1 = sdTaperedSeg2D({p.x + 0.022f * p.y * p.y, p.y}, {-0.17f, 0.02f}, {-0.32f, 0.28f}, 0.016f, 0.044f);
                    float dP2 = sdTaperedSeg2D({p.x - 0.024f * p.y * p.y, p.y}, { 0.00f, 0.04f}, { 0.01f, 0.35f}, 0.018f, 0.050f);
                    float dP3 = sdTaperedSeg2D({p.x - 0.022f * p.y * p.y, p.y}, { 0.17f, 0.02f}, { 0.32f, 0.27f}, 0.016f, 0.042f);
                    float dPlumes = std::min({dP1, dP2, dP3});
                    float dG1 = length(p - Vec2{-0.38f, 0.34f}) - 0.032f;
                    float dG2 = length(p - Vec2{ 0.13f, 0.40f}) - 0.026f;
                    float dG3 = length(p - Vec2{ 0.38f, 0.32f}) - 0.030f;
                    float dDrops = std::min({dG1, dG2, dG3});
                    float dBurst = std::min(dPlumes, dDrops);
                    const float outerPad = stickerBorder ? 0.034f : 0.014f;
                    float outerA = (1.0f - smoothstep(-aa, aa, dBurst - outerPad)) * pose.fxShock;
                    float inkA   = (1.0f - smoothstep(-aa, aa, dBurst - 0.014f)) * pose.fxShock;
                    float plmA   = (1.0f - smoothstep(-aa, aa, dPlumes)) * pose.fxShock;
                    float drpA   = (1.0f - smoothstep(-aa, aa, dDrops)) * pose.fxShock;
                    if (outerA > 0.01f) {
                        float invO = 1.0f / std::max(outerA, 1e-4f);
                        Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, inkA * invO) : COL_OUTLINE;
                        Color3 plmCol = lerpColor(Color3::fromHex(0x527CE4), Color3::fromHex(0xBFE4FF), smoothstep(0.06f, 0.34f, p.y));
                        c = lerpColor(c, plmCol, plmA * invO);
                        c = lerpColor(c, Color3::fromHex(0xFCE07E), drpA * invO);
                        outCol = c;
                        return outerA;
                    }
                } else if (isDusk) {
                    // 3 organic calligraphic ink-brush exclamation slashes + 3 asymmetric flying ink splatter droplets!
                    float dS1 = sdTaperedSeg2D({p.x + 0.025f * p.y * p.y, p.y}, {-0.18f, 0.02f}, {-0.34f, 0.28f}, 0.016f, 0.046f);
                    float dS2 = sdTaperedSeg2D({p.x - 0.030f * p.y * p.y, p.y}, { 0.00f, 0.04f}, { 0.02f, 0.36f}, 0.018f, 0.052f);
                    float dS3 = sdTaperedSeg2D({p.x - 0.025f * p.y * p.y, p.y}, { 0.18f, 0.02f}, { 0.34f, 0.26f}, 0.016f, 0.044f);
                    float dSlashes = std::min({dS1, dS2, dS3});
                    float dDr1 = length(p - Vec2{-0.39f, 0.35f}) - 0.034f;
                    float dDr2 = length(p - Vec2{ 0.14f, 0.40f}) - 0.026f;
                    float dDr3 = length(p - Vec2{ 0.39f, 0.33f}) - 0.032f;
                    float dBurst = std::min({dSlashes, dDr1, dDr2, dDr3});
                    const float outerPad = stickerBorder ? 0.034f : 0.014f;
                    float outerA = (1.0f - smoothstep(-aa, aa, dBurst - outerPad)) * pose.fxShock;
                    float inkA   = (1.0f - smoothstep(-aa, aa, dBurst - 0.014f)) * pose.fxShock;
                    float fillA  = (1.0f - smoothstep(-aa, aa, dBurst)) * pose.fxShock;
                    if (outerA > 0.01f) {
                        float invO = 1.0f / std::max(outerA, 1e-4f);
                        Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, inkA * invO) : COL_OUTLINE;
                        // Rich sumi ink core with vibrant jade-teal brush edge accent!
                        float jadeEdge = smoothstep(0.08f, 0.34f, p.y) * smoothstep(-0.02f, 0.025f, p.x * (p.x >= 0.0f ? 1.0f : -1.0f) - 0.005f);
                        Color3 fillCol = lerpColor(Color3::fromHex(0x1B2126), COL_DUSK_TEAL_LIT, jadeEdge * 0.85f);
                        outCol = lerpColor(c, fillCol, fillA * invO);
                        return outerA;
                    }
                } else {
                    float d1 = sdTriangle2D(p, {-0.26f, 0.04f}, {-0.13f, 0.02f}, {-0.30f, 0.28f});
                    float d2 = sdTriangle2D(p, {-0.08f, 0.04f}, { 0.08f, 0.04f}, { 0.00f, 0.36f});
                    float d3 = sdTriangle2D(p, { 0.13f, 0.02f}, { 0.26f, 0.04f}, { 0.30f, 0.28f});
                    float dBurst = std::min({d1, d2, d3});
                    float outerA = (1.0f - smoothstep(-aa, aa, dBurst - 0.036f)) * pose.fxShock;
                    float inkA   = (1.0f - smoothstep(-aa, aa, dBurst - 0.016f)) * pose.fxShock;
                    float fillA  = (1.0f - smoothstep(-aa, aa, dBurst)) * pose.fxShock;
                    if (outerA > 0.01f) {
                        float invO = 1.0f / std::max(outerA, 1e-4f);
                        Color3 c = lerpColor(COL_STICKER, COL_OUTLINE, inkA * invO);
                        Color3 fillCol = isNian ? Color3::fromHex(0xE83B28) : Color3::fromHex(0xF68C2E);
                        outCol = lerpColor(c, fillCol, fillA * invO);
                        return outerA;
                    }
                }
            }
        }

        if (pose.fxHearts > 0.05f) {
            for (int i = 0; i < 2; ++i) {
                if (isLing) {
                    // 2 floating Q-chibi Azure Dragon Spirits ("小青龙灵 / 小弦惊") with precomputed centers & fast AABB reject!
                    const float hx = duskSpiritX_[i];
                    const float hy = duskSpiritY_[i];
                    const float hs = duskSpiritS_[i];
                    const float outerPad = stickerBorder ? 0.032f : 0.015f;
                    if (std::fabs(cx - hx) > hs * 1.32f + outerPad + aa ||
                        std::fabs(cy - hy) > hs * 1.58f + outerPad + aa) {
                        continue;
                    }
                    float env = pose.fxHearts * 0.96f;
                    Vec2 p{(cx - hx) / hs, (cy - hy) / hs};
                    // Plump misty-azure cloud-dragon head + twin crisp cerulean horns + long S-curved dragon cloud tail!
                    float dHead  = (length(Vec2{p.x / 0.88f, (p.y - 0.02f) / 0.72f}) - 1.0f) * 0.72f;
                    float dHornL = sdTaperedSeg2D(p, {-0.44f, 0.34f}, {-0.80f, 1.04f}, 0.23f, 0.05f);
                    float dHornR = sdTaperedSeg2D(p, { 0.44f, 0.34f}, { 0.80f, 1.04f}, 0.23f, 0.05f);
                    float dTailW = sdTaperedSeg2D({p.x - 0.26f * std::sin((p.y + 0.85f) * 3.1f), p.y},
                                                  {0.06f, -0.54f}, {0.58f, -1.32f}, 0.25f, 0.045f);
                    float dHorns = std::min(dHornL, dHornR);
                    float dAll   = smin(smin(dHead, dHorns, 0.14f), dTailW, 0.16f) * hs;
                    float dEyes  = (length(Vec2{std::fabs(p.x) - 0.29f, p.y - 0.04f}) - 0.165f) * hs;
                    float outA   = (1.0f - smoothstep(-aa, aa, dAll - outerPad)) * env;
                    float rimA   = (1.0f - smoothstep(-aa, aa, dAll - 0.015f)) * env;
                    float bodyA  = (1.0f - smoothstep(-aa, aa, dAll)) * env;
                    float hrnA   = (1.0f - smoothstep(-aa, aa, dHorns * hs)) * env * smoothstep(0.38f, 0.86f, p.y);
                    float eyeA   = (1.0f - smoothstep(-aa, aa, dEyes)) * env;
                    if (outA > 0.01f) {
                        float invO = 1.0f / std::max(outA, 1e-4f);
                        Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, rimA * invO) : COL_OUTLINE;
                        Color3 spiritCol = lerpColor(Color3::fromHex(0x6D94EC), Color3::fromHex(0xD8ECFD), smoothstep(-0.65f, 0.55f, p.y));
                        c = lerpColor(c, spiritCol, bodyA * invO);                 // soft azure-mist spirit gradient
                        c = lerpColor(c, Color3::fromHex(0x4658C0), hrnA * invO);  // royal-indigo cloud horns
                        c = lerpColor(c, Color3::fromHex(0xFCE286), eyeA * invO);  // bright pale-gold poetic eyes!
                        outCol = c;
                        return outA;
                    }
                    continue;
                }
                if (isDusk) {
                    // 2 unobstructed adorable floating "小自在" (Freeling ink spirits) with precomputed centers & fast AABB reject!
                    const float hx = duskSpiritX_[i];
                    const float hy = duskSpiritY_[i];
                    const float hs = duskSpiritS_[i];
                    const float outerPad = stickerBorder ? 0.032f : 0.015f;
                    if (std::fabs(cx - hx) > hs * 1.15f + outerPad + aa ||
                        std::fabs(cy - hy) > hs * 1.38f + outerPad + aa) {
                        continue;
                    }
                    float env = pose.fxHearts * 0.96f;
                    Vec2 p{(cx - hx) / hs, (cy - hy) / hs};
                    // Plump ink-drop body + 2 curved ear/horn wisps + trailing curved ink-wisp tail at bottom!
                    float dHead  = (length(Vec2{p.x / 0.86f, (p.y - 0.02f) / 0.72f}) - 1.0f) * 0.72f;
                    float dHornL = sdTaperedSeg2D(p, {-0.46f, 0.36f}, {-0.76f, 0.98f}, 0.24f, 0.05f);
                    float dHornR = sdTaperedSeg2D(p, { 0.46f, 0.36f}, { 0.76f, 0.98f}, 0.24f, 0.05f);
                    float dTailW = sdTaperedSeg2D({p.x - 0.18f * std::sin((p.y + 0.8f) * 2.4f), p.y},
                                                  {0.08f, -0.58f}, {0.42f, -1.16f}, 0.24f, 0.04f);
                    float dHorns = std::min(dHornL, dHornR);
                    float dAll   = smin(smin(dHead, dHorns, 0.14f), dTailW, 0.16f) * hs;
                    float dEyes  = (length(Vec2{std::fabs(p.x) - 0.30f, p.y - 0.04f}) - 0.175f) * hs;
                    float outA  = (1.0f - smoothstep(-aa, aa, dAll - outerPad)) * env;
                    float rimA  = (1.0f - smoothstep(-aa, aa, dAll - 0.015f)) * env;
                    float jadeRim = (1.0f - smoothstep(-aa, aa, dAll + 0.004f)) * env;
                    float bodyA = (1.0f - smoothstep(-aa, aa, dAll + 0.020f)) * env;
                    float hrnA  = (1.0f - smoothstep(-aa, aa, dHorns * hs)) * env * smoothstep(0.45f, 0.88f, p.y);
                    float eyeA  = (1.0f - smoothstep(-aa, aa, dEyes)) * env;
                    if (outA > 0.01f) {
                        float invO = 1.0f / std::max(outA, 1e-4f);
                        Color3 c = stickerBorder ? lerpColor(COL_STICKER, COL_OUTLINE, rimA * invO) : COL_OUTLINE;
                        c = lerpColor(c, Color3::fromHex(0x45BDAE), jadeRim * invO); // subtle jade-teal ink halo rim!
                        c = lerpColor(c, Color3::fromHex(0x1B1F23), bodyA * invO);   // deep ink-drop body
                        c = lerpColor(c, COL_DUSK_TEAL_LIT, hrnA * invO);            // jade ear/horn tip glow
                        c = lerpColor(c, Color3::fromHex(0xF5A838), eyeA * invO);    // bright glowing amber-gold eyes!
                        outCol = c;
                        return outA;
                    }
                    continue;
                }
                float ph = std::fmod(pose.fxPhase * 0.75f + i * 0.5f, 1.0f);
                float hx = (i == 0 ? 0.62f : -0.58f) + 0.08f * std::sin(ph * TAU);
                float hy = 1.02f + ph * 0.52f;
                float env = std::sin(ph * PI) * pose.fxHearts;
                if (isNian) {
                    // Floating inked golden-crimson cute cartoon flame droplets!
                    float hs = lerpf(0.078f, 0.132f, std::sin(ph * PI));
                    Vec2 p{(cx - hx) / std::max(hs, 0.01f), (cy - hy) / std::max(hs, 0.01f)};
                    float dBulb = length(Vec2{p.x, p.y + 0.15f}) - 0.72f;
                    float dTip  = sdTriangle2D(p, {-0.62f, 0.05f}, {0.62f, 0.05f}, {0.06f, 1.18f});
                    float dFlame = smin(dBulb, dTip, 0.25f) * hs;
                    float dCore = (length(Vec2{p.x / 0.42f, (p.y + 0.22f) / 0.55f}) - 1.0f) * hs * 0.45f;
                    float outA  = (1.0f - smoothstep(-aa, aa, dFlame - 0.028f)) * env;
                    float inkA  = (1.0f - smoothstep(-aa, aa, dFlame - 0.013f)) * env;
                    float inA   = (1.0f - smoothstep(-aa, aa, dFlame)) * env;
                    float coreA = (1.0f - smoothstep(-aa, aa, dCore)) * env;
                    if (outA > 0.01f) {
                        float invO = 1.0f / std::max(outA, 1e-4f);
                        Color3 c = lerpColor(COL_STICKER, COL_OUTLINE, inkA * invO);
                        c = lerpColor(c, Color3::fromHex(0xE03A26), inA * invO);
                        outCol = lerpColor(c, Color3::fromHex(0xFDE068), coreA * invO);
                        return outA;
                    }
                } else {
                    float hs = lerpf(0.06f, 0.11f, std::sin(ph * PI));
                    Vec2 p{(cx - hx) / std::max(hs, 0.01f), (cy - hy) / std::max(hs, 0.01f)};
                    p.x = std::fabs(p.x);
                    float dHeart = (p.y + p.x > 1.0f)
                        ? (length(p - Vec2{0.25f, 0.75f}) - 0.353f)
                        : std::min(length(p - Vec2{0.0f, 1.0f}), length(p - Vec2{0.5f * std::max(p.x + p.y, 0.0f), 0.5f * std::max(p.x + p.y, 0.0f)})) * (p.x - p.y > 0.0f ? 1.0f : -1.0f);
                    dHeart *= hs;
                    float outA = (1.0f - smoothstep(-aa, aa, dHeart - 0.025f)) * env;
                    float inA  = (1.0f - smoothstep(-aa, aa, dHeart)) * env;
                    if (outA > 0.01f) {
                        outCol = lerpColor(COL_STICKER, Color3::fromHex(0xF07B8C), inA / std::max(outA, 1e-4f));
                        return outA;
                    }
                }
            }
        }

        if (pose.fxZzz > 0.05f) {
            for (int i = 0; i < 2; ++i) {
                float s;
                Vec3 z = zzzLetter(pose.fxPhase, i, s);
                float ph = z.z;
                Vec2 zp{cx - z.x, cy - z.y};
                float d1 = sdSeg2D(zp, {-s,  s}, { s,  s});
                float d2 = sdSeg2D(zp, { s,  s}, {-s, -s});
                float d3 = sdSeg2D(zp, {-s, -s}, { s, -s});
                float dz = std::min({d1, d2, d3}) - s * 0.24f;
                float env = std::sin(ph * PI) * pose.fxZzz;
                float outA = (1.0f - smoothstep(-aa, aa, dz - 0.026f)) * env;
                float inA  = (1.0f - smoothstep(-aa, aa, dz)) * env;
                if (outA > 0.01f) {
                    Color3 zCol = isDusk ? COL_DUSK_TEAL_BASE
                                : (isLing ? Color3::fromHex(0x6E78DC)
                                : (isNian ? Color3::fromHex(0xC83A2E) : Color3::fromHex(0x3B53B8)));
                    outCol = lerpColor(COL_STICKER, zCol, inA / std::max(outA, 1e-4f));
                    return outA;
                }
            }
            if (isLing && lingBubbleVis_ > 0.02f && lingBubbleRad_ > 0.01f) {
                // Translucent pale-ice-blue teardrop breathing sleep bubble floating upward-forward (Ref 004520)!
                Vec2 bp{cx - lingBubbleCenter_.x, cy - lingBubbleCenter_.y};
                float r = lingBubbleRad_;
                float dCirc = length(bp) - r;
                float dStem = sdTaperedSeg2D({cx, cy}, lingBubbleAnc_, lingBubbleCenter_, 0.008f, r * 0.42f);
                float dBub  = smin(dCirc, dStem, 0.042f);
                if (dBub < 0.038f + aa) {
                    float vis = lingBubbleVis_ * clampf(pose.fxZzz, 0.0f, 1.0f);
                    float rimOuter = (1.0f - smoothstep(-aa, aa, dBub - 0.016f)) * vis;
                    float fillMask = (1.0f - smoothstep(-aa, aa, dBub + 0.008f)) * vis;
                    float rimBand  = clampf(rimOuter - fillMask, 0.0f, 1.0f);
                    // Glossy curved specular highlight on upper-left of bubble
                    float dHi1 = length(bp - Vec2{-r * 0.36f, r * 0.34f}) - r * 0.22f;
                    float dHi2 = length(bp - Vec2{-r * 0.52f, r * 0.08f}) - r * 0.09f;
                    float hiA  = (1.0f - smoothstep(-aa, aa, std::min(dHi1, dHi2))) * fillMask;
                    float totA = clampf(fillMask * 0.56f + rimBand * 0.94f + hiA * 0.40f, 0.0f, 0.96f);
                    if (totA > 0.008f) {
                        Color3 fillCol = lerpColor(Color3::fromHex(0xE2F1FA), Color3::fromHex(0xB4DDF4),
                                                   smoothstep(-r * 0.6f, r * 0.9f, -bp.y));
                        Color3 rimCol  = Color3::fromHex(0x5AAEE0);
                        Color3 c = lerpColor(fillCol, rimCol, clampf(rimBand / std::max(totA, 1e-4f), 0.0f, 1.0f));
                        c = lerpColor(c, Color3{1.0f, 1.0f, 1.0f}, clampf(hiA * 0.92f, 0.0f, 1.0f));
                        outCol = c;
                        return totA;
                    }
                }
            }
        }

        if (pose.fxSpark > 0.05f) {
            Vec2 sp{std::fabs(cx - 0.50f), std::fabs(cy - (1.04f + pose.bounceY))};
            float sz = 0.14f * pose.fxSpark;
            float dStar = (sp.x + sp.y - sz) * 0.707f;
            float dCross = std::min(std::max(sp.x - sz * 0.28f, sp.y - sz), std::max(sp.y - sz * 0.28f, sp.x - sz));
            float d = std::min(dStar, dCross);
            float outA = (1.0f - smoothstep(-aa, aa, d - 0.025f)) * pose.fxSpark;
            float inA  = (1.0f - smoothstep(-aa, aa, d)) * pose.fxSpark;
            if (outA > 0.01f) {
                if (isLing) {
                    float inkA = (1.0f - smoothstep(-aa, aa, d - 0.012f)) * pose.fxSpark;
                    float invO = 1.0f / std::max(outA, 1e-4f);
                    Color3 c = lerpColor(COL_STICKER, COL_LING_BLUE_SHAD, inkA * invO);
                    outCol = lerpColor(c, Color3::fromHex(0xFAE084), inA * invO);
                } else if (isDusk) {
                    float inkA = (1.0f - smoothstep(-aa, aa, d - 0.012f)) * pose.fxSpark;
                    float invO = 1.0f / std::max(outA, 1e-4f);
                    Color3 c = lerpColor(COL_STICKER, COL_OUTLINE, inkA * invO);
                    outCol = lerpColor(c, COL_DUSK_TEAL_LIT, inA * invO);
                } else if (isNian) {
                    float inkA = (1.0f - smoothstep(-aa, aa, d - 0.012f)) * pose.fxSpark;
                    float invO = 1.0f / std::max(outA, 1e-4f);
                    Color3 c = lerpColor(COL_STICKER, COL_NIAN_RED_BASE, inkA * invO);
                    outCol = lerpColor(c, Color3::fromHex(0xFDE068), inA * invO);
                } else {
                    outCol = lerpColor(COL_STICKER, COL_YEL_LIT, inA / std::max(outA, 1e-4f));
                }
                return outA;
            }
        }

        return 0.0f;
    }
};
#if defined(_MSC_VER) && !defined(__clang__) && !defined(_DEBUG)
#pragma optimize("", on)
#endif

} // namespace shu
