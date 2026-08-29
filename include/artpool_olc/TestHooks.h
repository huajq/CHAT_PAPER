// Deterministic interleaving injection points for the active mutation
// protocol (CSP-L validation). Compiled to no-ops unless
// CHAT_ARTPOOL_TESTING is defined. A hook point, when armed by a test,
// flips `entered` and then spin-waits until the test sets `release`;
// the test orchestrates cross-thread orderings (e.g. claim held while a
// grow copies and publishes) that probability almost never produces.
#pragma once

#ifdef CHAT_ARTPOOL_TESTING
#include <atomic>
#include <immintrin.h>

namespace ARTPOOL_OLC::testing {

enum class HookPoint : int {
    kAppendBeforeClaim = 0,  // N4/N16 append: version read, before claim CAS
    kAppendAfterClaim,       // N4/N16 append: claim done, before any store
    kUpsertBeforeCas,        // N4/N16 upsert: registered, before the slot CAS
    kGrowAfterCopy,          // grow: copy done, before parent-slot publish
    kGrowAfterLock,          // grow: node lock held, before freeze+drain
    kLeafSplitAfterLock,     // leaf-collision split: node lock held, before wrapper build
    kPrefixSplitAfterLock,   // prefix split: node+parent locks held, before wrapper build
    kLookupTierSlotRead,     // lookupValue: lock-free N256 tier slot snapshot taken
    kN48AfterVersionRead,    // insertActiveN48: version read, before edge guard
    kCount
};

struct HookGate {
    std::atomic<bool> armed{false};
    std::atomic<bool> entered{false};
    std::atomic<bool> release{false};
};

extern HookGate hookGates[static_cast<int>(HookPoint::kCount)];

// Testing-only last-stop trace for lookupValue: records where a lookup
// returned NotFound (or found) so a failing test can classify the stop.
struct LookupStopTrace {
    int outcome = -1;   // 0 prefix-NoMatch, 1 level-exhausted, 2 null-slot, 3 leaf-mismatch, 9 found
    int nodeType = -1;
    std::uint32_t level = 0;
    std::uint8_t kb = 0;
    std::uint64_t leafKeyLow = 0;
    std::uint64_t leafKeyFull = 0;
    std::uint64_t nodePtr = 0;
    int prefixLen = -1;
    int restarts = 0;
    std::uint8_t keyBytes[8] = {};
    std::uint8_t stopKeyBytes[8] = {};
    std::uint64_t stopSlotFirst = 0;
    std::uint64_t stopSlotSecond = 0;
    // Per-hop route record for the transient-miss hunt (testing only).
    struct Hop {
        std::uint32_t level = 0;
        std::uint8_t nodeType = 0xFF;
        std::uint8_t prefixLen = 0xFF;
        std::uint8_t kb = 0;
        std::uint8_t slotKind = 0xFF;  // 0 Null 1 Internal 2 InlineLeaf 3 Malformed
        std::uint64_t nodePtr = 0;
        std::uint64_t slotPtr = 0;
        std::uint8_t prefixBytes[4] = {};
    };
    static constexpr int kMaxHops = 24;
    Hop hops[kMaxHops];
    int hopCount = 0;
    std::uint32_t startLevel = 0;
    void reset() {
        outcome = -1;
        hopCount = 0;
        restarts = 0;
    }
    void addHop(std::uint32_t lv, int nt, int pl, std::uint8_t byte, int sk) {
        if (hopCount >= kMaxHops) return;
        Hop &h = hops[hopCount++];
        h.level = lv;
        h.nodeType = static_cast<std::uint8_t>(nt);
        h.prefixLen = static_cast<std::uint8_t>(pl);
        h.kb = byte;
        h.slotKind = static_cast<std::uint8_t>(sk);
    }
};
extern thread_local LookupStopTrace lookupStopTrace;

// NotFound-path discriminator: each nullopt return site in lookupValue runs
// one bounded inline re-lookup; counters separate the return paths.
extern thread_local int recheckDepth;
extern std::atomic<std::uint64_t> nfTotal[4];
extern std::atomic<std::uint64_t> edgeGuardFires;
extern std::atomic<std::uint64_t> nfRefound[4];

// Testing-only write-side audit: every InlineLeaf publication of the audit
// key (default key 0) is appended to a global ring with its call site.
struct KeyWriteEvent {
    std::uint32_t seq = 0;
    std::uint32_t site = 0;
    std::uint64_t nodePtr = 0;
    std::uint64_t slotPtr = 0;
    std::uint64_t key = 0;
    std::uint64_t value = 0;
    std::uint8_t byte = 0;
};
extern std::atomic<std::uint32_t> keyWriteSeq;
extern KeyWriteEvent keyWriteRing[128];

// Internal-slot publication audit: who linked which child under which byte.
extern std::atomic<std::uint32_t> linkWriteSeq;
extern KeyWriteEvent linkWriteRing[256];
inline void noteLinkWrite(std::uint32_t site, const void *parentNode,
                          const void *slot, std::uint8_t byte,
                          const void *child) {
    const std::uint32_t s = linkWriteSeq.fetch_add(1, std::memory_order_relaxed);
    KeyWriteEvent &e = linkWriteRing[s % 256];
    e.seq = s; e.site = site; e.nodePtr = reinterpret_cast<std::uint64_t>(parentNode);
    e.slotPtr = reinterpret_cast<std::uint64_t>(slot);
    e.key = reinterpret_cast<std::uint64_t>(child); e.byte = byte;
}
inline void noteKeyWrite(std::uint32_t site, const void *node,
                         const void *slot, std::uint8_t byte,
                         std::uint64_t key, std::uint64_t value) {
    const std::uint32_t s = keyWriteSeq.fetch_add(1, std::memory_order_relaxed);
    KeyWriteEvent &e = keyWriteRing[s % 128];
    e.seq = s; e.site = site; e.nodePtr = reinterpret_cast<std::uint64_t>(node);
    e.slotPtr = reinterpret_cast<std::uint64_t>(slot);
    e.key = key; e.value = value; e.byte = byte;
}

inline void hitHook(HookPoint p) {
    HookGate &g = hookGates[static_cast<int>(p)];
    if (!g.armed.load(std::memory_order_acquire)) return;
    g.entered.store(true, std::memory_order_release);
    while (!g.release.load(std::memory_order_acquire)) {
        _mm_pause();
    }
}

inline void armHook(HookPoint p) {
    HookGate &g = hookGates[static_cast<int>(p)];
    g.entered.store(false, std::memory_order_relaxed);
    g.release.store(false, std::memory_order_relaxed);
    g.armed.store(true, std::memory_order_release);
}

inline void disarmHook(HookPoint p) {
    // Stop new arrivals from parking; a thread already spinning on
    // `release` keeps spinning until releaseHook.
    hookGates[static_cast<int>(p)].armed.store(false,
                                                 std::memory_order_release);
}

inline void releaseHook(HookPoint p) {
    HookGate &g = hookGates[static_cast<int>(p)];
    g.release.store(true, std::memory_order_release);
    g.armed.store(false, std::memory_order_release);
}

inline bool hookEntered(HookPoint p) {
    return hookGates[static_cast<int>(p)].entered.load(
        std::memory_order_acquire);
}

}  // namespace ARTPOOL_OLC::testing

#define ARTPOOL_TEST_HOOK(p) ::ARTPOOL_OLC::testing::hitHook(p)

#else

#define ARTPOOL_TEST_HOOK(p) ((void)0)

#endif
