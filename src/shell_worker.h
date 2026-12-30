#pragma once

#include "game_guard.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <thread>

namespace shu {

// Serializes ALL potentially blocking Explorer RPCs (SHQueryUserNotificationState and
// Shell_NotifyIconW NIM_ADD / NIM_MODIFY / NIM_DELETE) onto a single dedicated worker thread
// so the GUI/render loop never stalls on taskbar animations, Explorer restarts, or shell hiccups.
// Features:
//   - RAII-owned cloned HICON (CopyIcon) inside shared_ptr<State> (no borrowed icon race on detach)
//   - Generation-tagged tray ops (no TaskbarCreated race) + ghost-icon cleanup on in-flight NIM_ADD
//   - Timestamped silence expiration (3 s TTL) so a slow shell RPC cannot hide the pet indefinitely
class ShellWorker {
public:
    ShellWorker(HWND overlayHwnd, bool gameSilence)
        : state_(std::make_shared<State>(overlayHwnd, gameSilence)) {
        auto st = state_;
        thread_ = std::thread([st]() { loop(st); });
    }

    ~ShellWorker() {
        shutdown(800);
    }

    ShellWorker(const ShellWorker&) = delete;
    ShellWorker& operator=(const ShellWorker&) = delete;

    void setGameSilence(bool on) {
        {
            std::lock_guard<std::mutex> lk(state_->mtx);
            ++state_->silenceGen;
            state_->gameSilence.store(on, std::memory_order_release);
            if (!on) {
                state_->shouldSilence.store(false, std::memory_order_release);
            }
        }
        state_->cv.notify_all();
    }

    bool shouldSilence() const {
        if (!state_->gameSilence.load(std::memory_order_acquire)) return false;
        if (!state_->shouldSilence.load(std::memory_order_acquire)) return false;
        // Expire stale silence state after 3 s if a shell RPC is blocked so the pet never stays stuck hidden
        int64_t lastMs = state_->lastProbeMs.load(std::memory_order_acquire);
        if (lastMs <= 0) return false;
        int64_t nowMs = steadyNowMs();
        return (nowMs - lastMs) <= 3000;
    }

    // Registers (or re-registers after TaskbarCreated) the tray icon exclusively on this worker.
    void registerTray(const NOTIFYICONDATAW& nid) {
        HICON cloned = nid.hIcon ? CopyIcon(nid.hIcon) : nullptr;
        {
            std::lock_guard<std::mutex> lk(state_->mtx);
            state_->replaceOwnedIconLocked(cloned);
            state_->nid = nid;
            if (state_->ownedIcon) {
                state_->nid.hIcon = state_->ownedIcon;
            }
            ++state_->trayGen;
            state_->trayRegistered = false;
            state_->trayRetryStep = 0;
            state_->nextTrayRetry = std::chrono::steady_clock::now();
            state_->trayAddPending = true;
            state_->trayModifyPending = false;
        }
        state_->cv.notify_all();
    }

    // Queues a tooltip update; coalesces to the latest text and catches up after in-flight NIM_ADD.
    void updateTrayTip(const wchar_t* tip) {
        if (!tip) return;
        {
            std::lock_guard<std::mutex> lk(state_->mtx);
            const size_t cap = std::size(state_->nid.szTip);
            size_t i = 0;
            while (i + 1 < cap && tip[i] != L'\0') {
                state_->nid.szTip[i] = tip[i];
                ++i;
            }
            state_->nid.szTip[i] = L'\0';
            ++state_->tipSeq;
            if (state_->trayRegistered) {
                state_->trayModifyPending = true;
            }
        }
        state_->cv.notify_all();
    }

    // Gracefully stops worker and removes tray icon within maxWaitMs; never deadlocks shutdown.
    void shutdown(int maxWaitMs = 800) {
        if (!thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(state_->mtx);
            state_->stop = true;
        }
        state_->cv.notify_all();

        bool finished = false;
        {
            std::unique_lock<std::mutex> lk(state_->mtx);
            finished = state_->cvDone.wait_for(
                lk, std::chrono::milliseconds(maxWaitMs),
                [&]() { return state_->exited; });
        }
        if (finished) {
            thread_.join();
        } else {
            // Explorer is wedged during exit: detach safely (worker owns shared_ptr<State> + cloned HICON)
            thread_.detach();
        }
    }

private:
    static int64_t steadyNowMs() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    struct State {
        HWND overlayHwnd = nullptr;
        std::atomic<bool> gameSilence{true};
        std::atomic<bool> shouldSilence{false};
        std::atomic<int64_t> lastProbeMs{0};

        std::mutex mtx;
        std::condition_variable cv;
        std::condition_variable cvDone;

        NOTIFYICONDATAW nid{};
        HICON ownedIcon = nullptr;
        uint64_t trayGen = 0;
        uint64_t tipSeq = 0;
        uint64_t silenceGen = 0;
        bool trayRegistered = false;
        bool trayAddPending = false;
        bool trayModifyPending = false;
        int  trayRetryStep = 0;
        std::chrono::steady_clock::time_point nextTrayRetry{};

        bool stop = false;
        bool exited = false;

        State(HWND hwnd, bool gs) : overlayHwnd(hwnd), gameSilence(gs) {}

        ~State() {
            if (ownedIcon) {
                DestroyIcon(ownedIcon);
                ownedIcon = nullptr;
            }
        }

        void replaceOwnedIconLocked(HICON newIcon) {
            if (ownedIcon) DestroyIcon(ownedIcon);
            ownedIcon = newIcon;
        }
    };

    std::shared_ptr<State> state_;
    std::thread thread_;

    static void loop(const std::shared_ptr<State>& st) {
        using Clock = std::chrono::steady_clock;
        GameGuard guard;
        auto nextProbe = Clock::now();

        for (;;) {
            NOTIFYICONDATAW nidCopy{};
            uint64_t opGen = 0;
            uint64_t opTipSeq = 0;
            uint64_t opSilenceGen = 0;
            bool doAdd = false;
            bool doModify = false;
            bool doProbe = false;
            bool doStop = false;
            bool needDeleteOnStop = false;

            {
                std::unique_lock<std::mutex> lk(st->mtx);
                for (;;) {
                    auto now = Clock::now();
                    if (st->stop) {
                        doStop = true;
                        needDeleteOnStop = st->trayRegistered;
                        nidCopy = st->nid;
                        st->trayRegistered = false;
                        break;
                    }
                    bool wantAdd = st->trayAddPending && now >= st->nextTrayRetry;
                    bool wantMod = st->trayModifyPending && st->trayRegistered;
                    bool wantProbe = st->gameSilence.load(std::memory_order_acquire) && now >= nextProbe;
                    if (wantAdd || wantMod || wantProbe) {
                        doAdd = wantAdd;
                        doModify = !wantAdd && wantMod;
                        doProbe = wantProbe;
                        opGen = st->trayGen;
                        opTipSeq = st->tipSeq;
                        opSilenceGen = st->silenceGen;
                        nidCopy = st->nid;
                        if (doModify) st->trayModifyPending = false;
                        break;
                    }

                    auto wakeAt = now + std::chrono::milliseconds(250);
                    if (st->gameSilence.load(std::memory_order_acquire) && nextProbe < wakeAt) {
                        wakeAt = nextProbe;
                    }
                    if (st->trayAddPending && st->nextTrayRetry < wakeAt) {
                        wakeAt = st->nextTrayRetry;
                    }
                    st->cv.wait_until(lk, wakeAt);
                }
            }

            if (doStop) {
                if (needDeleteOnStop) {
                    Shell_NotifyIconW(NIM_DELETE, &nidCopy);
                }
                {
                    std::lock_guard<std::mutex> lk(st->mtx);
                    st->exited = true;
                }
                st->cvDone.notify_all();
                return;
            }

            if (doAdd) {
                BOOL ok = Shell_NotifyIconW(NIM_ADD, &nidCopy);
                bool deleteNow = false;
                {
                    std::lock_guard<std::mutex> lk(st->mtx);
                    if (st->stop) {
                        // Clean up immediately if NIM_ADD succeeded while shutdown was requested (prevents ghost icon!)
                        deleteNow = (ok != FALSE);
                    } else if (st->trayGen == opGen) {
                        if (ok) {
                            st->trayRegistered = true;
                            st->trayAddPending = false;
                            st->trayRetryStep = 0;
                            // Catch up if tooltip changed while NIM_ADD was in flight
                            if (st->tipSeq != opTipSeq) {
                                st->trayModifyPending = true;
                            }
                        } else {
                            static constexpr int kBackoffSec[] = {1, 2, 4, 8, 15};
                            int sec = kBackoffSec[std::min(st->trayRetryStep, 4)];
                            if (st->trayRetryStep < 4) ++st->trayRetryStep;
                            st->nextTrayRetry = Clock::now() + std::chrono::seconds(sec);
                        }
                    }
                }
                if (deleteNow) {
                    Shell_NotifyIconW(NIM_DELETE, &nidCopy);
                }
            } else if (doModify) {
                BOOL ok = Shell_NotifyIconW(NIM_MODIFY, &nidCopy);
                if (!ok) {
                    std::lock_guard<std::mutex> lk(st->mtx);
                    // Ignore stale failures from before a TaskbarCreated generation bump!
                    if (st->trayGen == opGen && !st->stop) {
                        st->trayRegistered = false;
                        st->trayAddPending = true;
                        st->trayRetryStep = 0;
                        st->nextTrayRetry = Clock::now() + std::chrono::milliseconds(500);
                    }
                }
            }

            if (doProbe) {
                // Skip starting another shell RPC if shutdown was requested during tray op
                {
                    std::lock_guard<std::mutex> lk(st->mtx);
                    if (st->stop) continue;
                }
                if (st->gameSilence.load(std::memory_order_acquire)) {
                    SceneState s = guard.probe(st->overlayHwnd, true);
                    std::lock_guard<std::mutex> lk(st->mtx);
                    // Discard result if gameSilence was toggled while this probe was in flight
                    if (!st->stop && st->silenceGen == opSilenceGen &&
                        st->gameSilence.load(std::memory_order_acquire)) {
                        st->shouldSilence.store(s.shouldSilence, std::memory_order_release);
                        st->lastProbeMs.store(steadyNowMs(), std::memory_order_release);
                    }
                } else {
                    st->shouldSilence.store(false, std::memory_order_release);
                }
                nextProbe = Clock::now() + std::chrono::milliseconds(100);
            }
        }
    }
};

} // namespace shu
