// CHAT_WN_LIFECYCLE_TRACE: observation-only lifecycle event ring plus a
// destroyed-table sentinel for the concurrent-writers-liveness hunt.
// Compiled out unless -DCHAT_WN_LIFECYCLE_TRACE is on the command line.
#pragma once

#if defined(CHAT_WN_LIFECYCLE_TRACE)
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace chat_trace {

enum Ev : std::uint64_t {
    PIN_OK = 1, PIN_FAIL, CLOSED_RETRY, OOS_RETRY,
    CLOSE, QUIESCED, FROZEN, UNPUBLISH, DESTROY,
    INSERT_ENTER, INSERT_DESCEND, SENTINEL_HIT
};

struct Slot {
    std::atomic<std::uint64_t> seq{0};
    std::atomic<std::uint64_t> packed{0};
    std::atomic<const void*> ptr64{nullptr};
};

constexpr std::size_t kLogSize = 1u << 16;
inline Slot g_log[kLogSize];
inline std::atomic<std::uint64_t> g_seq{0};

inline void log(std::uint64_t ev, std::uint64_t gen, const void* ptr) {
    const std::uint64_t s = g_seq.fetch_add(1, std::memory_order_relaxed);
    Slot& slot = g_log[s & (kLogSize - 1)];
    const std::uint64_t packed =
        ((ev & 0xFF) << 56) | ((gen & 0xFFFFFF) << 32) |
        (static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr)) & 0xFFFFFFFFu);
    slot.ptr64.store(ptr, std::memory_order_relaxed);
    slot.packed.store(packed, std::memory_order_relaxed);
    slot.seq.store(s, std::memory_order_release);
}

struct PutCtx {
    const void* candidate = nullptr;
    const void* active = nullptr;
    const void* frozen = nullptr;
    const void* slots[8] = {};
    std::uint64_t candGen = 0;
    std::uint64_t candState = 0;
};
inline PutCtx g_putctx[8];
inline void recordPutCtx(std::uint32_t worker, const void* candidate,
                         const void* active, const void* frozen,
                         const void* const* slots, std::uint32_t slotCount,
                         std::uint64_t candGen, std::uint64_t candState) {
    if (worker >= 8) return;
    PutCtx& c = g_putctx[worker];
    c.candidate = candidate;
    c.active = active;
    c.frozen = frozen;
    const std::uint32_t n = slotCount < 8 ? slotCount : 8;
    for (std::uint32_t i = 0; i < n; ++i) c.slots[i] = slots[i];
    c.candGen = candGen;
    c.candState = candState;
}

struct DestroyedEntry {
    std::atomic<const void*> ptr{nullptr};
    std::atomic<std::uint64_t> gen{0};
};
constexpr std::uint64_t kDestroyedSlots = 1024;
inline DestroyedEntry g_destroyed[kDestroyedSlots];
inline std::atomic<std::uint64_t> g_destroyedSeq{0};

inline void markDestroyed(std::uint64_t gen, const void* ptr) {
    const std::uint64_t s = g_destroyedSeq.fetch_add(1, std::memory_order_relaxed);
    DestroyedEntry& e = g_destroyed[s & (kDestroyedSlots - 1)];
    e.gen.store(gen, std::memory_order_relaxed);
    e.ptr.store(ptr, std::memory_order_release);
    log(DESTROY, gen, ptr);
}

// Returns the registered generation when ptr was destroyed, else ~0.
inline std::uint64_t destroyedGen(const void* ptr) {
    for (auto& e : g_destroyed) {
        if (e.ptr.load(std::memory_order_acquire) == ptr) {
            return e.gen.load(std::memory_order_acquire);
        }
    }
    return ~0ull;
}

// True violation requires ptr AND generation to match the registry: an
// address recycled by a newer table reads back a different generation.
inline bool isTrueViolation(const void* ptr, std::uint64_t observedGen) {
    const std::uint64_t reg = destroyedGen(ptr);
    if (reg == ~0ull) return false;
    if (reg != observedGen) {
        log(SENTINEL_HIT, observedGen, ptr);  // address recycled, benign
        return false;
    }
    return true;
}

[[noreturn]] inline void dumpAndAbort(const void* badPtr, std::uint64_t gen,
                                      std::uint32_t worker = 9) {
    std::fprintf(stderr,
        "LIFECYCLE-VIOLATION: writer touches destroyed table %p gen %llu worker %u\n",
        badPtr, (unsigned long long)gen, worker);
    if (worker < 8) {
        const PutCtx& c = g_putctx[worker];
        std::fprintf(stderr,
            "  PUTCTX candidate=%p active=%p frozen=%p candGen=%llu candState=%llu slots=[%p %p %p %p]\n",
            c.candidate, c.active, c.frozen,
            (unsigned long long)c.candGen, (unsigned long long)c.candState,
            c.slots[0], c.slots[1], c.slots[2], c.slots[3]);
    }
    for (auto& e : g_destroyed) {
        const void* p = e.ptr.load(std::memory_order_acquire);
        if (p != nullptr && p == badPtr) {
            std::fprintf(stderr, "  DESTROYED-REG gen=%llu ptr=%p\n",
                (unsigned long long)e.gen.load(std::memory_order_acquire), p);
        }
    }
    const std::uint64_t hi = g_seq.load(std::memory_order_acquire);
    const std::uint64_t lo = hi > kLogSize ? hi - kLogSize : 0;
    for (std::uint64_t s = lo; s < hi; ++s) {
        Slot& slot = g_log[s & (kLogSize - 1)];
        if (slot.seq.load(std::memory_order_acquire) != s) continue;
        const std::uint64_t p = slot.packed.load(std::memory_order_relaxed);
        const std::uint64_t ev = p >> 56;
        if (ev == INSERT_ENTER || ev == INSERT_DESCEND) continue;
        std::fprintf(stderr, "  seq=%llu ev=%llu gen=%llu ptr=%p\n",
            (unsigned long long)s,
            (unsigned long long)ev,
            (unsigned long long)((p >> 32) & 0xFFFFFFu),
            slot.ptr64.load(std::memory_order_relaxed));
    }
    std::abort();
}

}  // namespace chat_trace
#endif  // CHAT_WN_LIFECYCLE_TRACE
