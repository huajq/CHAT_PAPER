#ifndef CHAT_ARTPOOL_OLC_MERGE_BREAKDOWN_H
#define CHAT_ARTPOOL_OLC_MERGE_BREAKDOWN_H

// Merge-scoped evidence counters (MergeBreakdown): relaxed atomics gated by a
// thread-local flag so only BaseLane merge work is measured (WN inserts run
// uncounted). Overhead when disabled: one predictable branch per event.
#include <atomic>
#include <cstdint>

namespace ARTPOOL_OLC {

struct MergeBreakdown {
    std::atomic<std::uint64_t> lockedOps{0};        // slotCas + upgrade CAS + exactCount RMW
    std::atomic<std::uint64_t> newNodes{0};         // activeConstructNode allocations
    std::atomic<std::uint64_t> splitTransitions{0}; // N4->N16->N48->N256 growths
    std::atomic<std::uint64_t> casRetries{0};       // failed slotCas attempts (contention evidence)
    std::atomic<std::uint64_t> restarts{0};         // OLC needRestart events
    std::atomic<std::uint64_t> lockSlotCas{0};      // breakdown: slotCas calls
    std::atomic<std::uint64_t> lockUpgrade{0};      // breakdown: upgradeToWriteLock calls
    std::atomic<std::uint64_t> lockExactCount{0};   // breakdown: exactCount RMWs
    std::atomic<std::uint64_t> nodesN4{0};
    std::atomic<std::uint64_t> nodesN16{0};
    std::atomic<std::uint64_t> nodesN48{0};
    std::atomic<std::uint64_t> nodesN256{0};
};

inline thread_local MergeBreakdown gMergeBreakdown;
inline thread_local bool gMergeBreakdownActive = false;

inline void mbdLocked() {
    if (gMergeBreakdownActive)
        gMergeBreakdown.lockedOps.fetch_add(1, std::memory_order_relaxed);
}
inline void mbdNode() {
    if (gMergeBreakdownActive)
        gMergeBreakdown.newNodes.fetch_add(1, std::memory_order_relaxed);
}
inline void mbdSplit() {
    if (gMergeBreakdownActive)
        gMergeBreakdown.splitTransitions.fetch_add(1, std::memory_order_relaxed);
}
inline void mbdCasRetry() {
    if (gMergeBreakdownActive)
        gMergeBreakdown.casRetries.fetch_add(1, std::memory_order_relaxed);
}
inline void mbdRestart() {
    if (gMergeBreakdownActive)
        gMergeBreakdown.restarts.fetch_add(1, std::memory_order_relaxed);
}
inline void mbdLockSlotCas() {
    if (gMergeBreakdownActive)
        gMergeBreakdown.lockSlotCas.fetch_add(1, std::memory_order_relaxed);
}
inline void mbdLockUpgrade() {
    if (gMergeBreakdownActive)
        gMergeBreakdown.lockUpgrade.fetch_add(1, std::memory_order_relaxed);
}
inline void mbdLockExactCount() {
    if (gMergeBreakdownActive)
        gMergeBreakdown.lockExactCount.fetch_add(1, std::memory_order_relaxed);
}
inline void mbdNodeType(int t) {
    if (!gMergeBreakdownActive) return;
    switch (t) {
        case 0: gMergeBreakdown.nodesN4.fetch_add(1, std::memory_order_relaxed); break;
        case 1: gMergeBreakdown.nodesN16.fetch_add(1, std::memory_order_relaxed); break;
        case 2: gMergeBreakdown.nodesN48.fetch_add(1, std::memory_order_relaxed); break;
        default: gMergeBreakdown.nodesN256.fetch_add(1, std::memory_order_relaxed); break;
    }
}

}  // namespace ARTPOOL_OLC

#endif
