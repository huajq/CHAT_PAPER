// Persistent skeleton pool (generational-frontier L0 layer + delta byte-2).
//
// A skeleton copy is one self-contained prebuilt one-byte N256 directory:
// 1 root + 128 first-level nodes inside one contiguous NUMA-local mapping
// with fixed offsets (~0.5MB); hot first-byte branches may additionally
// carry a delta-maintained byte-2 N256 level backed by a lazily grown
// deepening arena (see deepenBranch/retireBranch).
// The pool owns a small number of copies (default 2) built once at
// construction; generations ADOPT a clean copy instead of rebuilding the
// skeleton per rotation, and return it for slot clearing once the frozen
// generation's data has been flushed (BaseOwned) and reader/lease grace
// has elapsed. Clearing touches only live slots (the dead content of the
// retired generation) - the shape (nodes and routing) persists
// across generations, so rotation stops paying a per-generation skeleton
// rebuild plus the first-touch page-fault storm on the critical path.
//
// Concurrency contract: a copy is used by at most one generation at a
// time (Clean -> InUse -> Dirty -> Clearing -> Clean). The active
// generation writes its copy while the frozen generation's readers drain
// the other copy; acknowledgement + grace is the only safe return point.
#ifndef CHAT_SKELETON_POOL_HPP
#define CHAT_SKELETON_POOL_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "artpool_olc/N.h"

namespace chat {

class SkeletonPool {
public:
    struct Copy {
        void *region = nullptr;   // contiguous mapping base (numa-local)
        std::size_t bytes = 0;
        ARTPOOL_OLC::N256 *root = nullptr;
        ARTPOOL_OLC::N256 *l1 = nullptr;        // 128 nodes, fixed stride
        // No 32768-anchor layer and no direct table: L1 branches grow
        // organically; hot branches get a delta-maintained byte-2 N256
        // level below their slots (see deepenBranch/retireBranch).
        // Delta-maintained deepening arena: freelist of N256-sized chunks
        // backing the per-branch byte-2 N256 level for hot branches.
        void *deepRegion = nullptr;
        std::size_t deepBytes = 0;
        ARTPOOL_OLC::N256 **deepChunks = nullptr;  // freelist stack
        std::uint32_t deepCapacity = 0;
        std::uint32_t deepFree = 0;
        std::uint32_t deepBump = 0;  // lazy bump cursor into deepRegion
        // Per-branch (first-byte) leaf counts recorded by the fused
        // ack-time retire pass (see WorkingNode); the byte-2 deepening
        // decision for the next user of this copy is derived from these.
        std::uint32_t *branchCounts = nullptr;  // 128 entries
        enum class State : std::uint8_t {
            Clean,
            InUse,
            Dirty,
            Clearing
        };
        std::atomic<State> state{State::Clean};
    };

    SkeletonPool() = default;
    // Builds `copies` skeletons eagerly (one-time cost) on `numaNode`.
    // Throws std::bad_alloc when the mapping cannot be created.
    SkeletonPool(int numaNode, std::size_t copies);
    ~SkeletonPool();
    // Deferred construction form (for default-constructed members): builds
    // `copies` skeletons on `numaNode`. Must be called at most once.
    // `ownedBranches` is the 128-bit first-byte ownership map of the
    // calling WorkingNode (see CacheTable::computeOwnedHighBytes): the
    // deepening arena and the eager byte-2 pass cover only owned branches.
    void buildCopies(int numaNode, std::size_t copies,
                     const std::uint64_t ownedBranches[2]);
    SkeletonPool(const SkeletonPool &) = delete;
    SkeletonPool &operator=(const SkeletonPool &) = delete;

    // Deepening arena sizing: how many first-byte branches may carry a
    // prebuilt byte-2 N256 level (256 nodes each) at once. Counts are
    // refreshed by the ack-time retire pass; drift is rebuilt from the
    // freelist only.
    static constexpr std::uint32_t kDeepAnchorMax = 128;
    static constexpr std::uint32_t kL1Count = 128;

    // Allocates / returns one deepening chunk. Returns nullptr when the
    // arena is exhausted (caller leaves the anchor undependend).
    ARTPOOL_OLC::N256 *deepAlloc(Copy *copy) noexcept;
    void deepFree(Copy *copy, ARTPOOL_OLC::N256 *node) noexcept;

    // Ensures the byte-2 level exists below a hot first-byte branch: fills
    // every Null child slot of L1[branch] with a prebuilt empty N256 from
    // the deepening arena. Cold-slot retire is handled by the retire pass.
    void deepenBranch(Copy *copy, std::uint32_t branch) noexcept;

    // Retires the byte-2 level of a branch: nulls its child slots (content
    // is dead by contract) and returns its nodes to the freelist.
    void retireBranch(Copy *copy, std::uint32_t branch) noexcept;

    // Takes a clean copy (state -> InUse), or returns nullptr when none is
    // clean (the caller falls back to the legacy per-generation build).
    Copy *tryAcquire() noexcept;

    // Marks a copy retired by its generation (state -> Dirty). Must only
    // be called after BaseOwned + reader/lease grace: no reader may still
    // reach this copy's nodes.
    void releaseForClearing(Copy *copy) noexcept;

    // Clears one dirty copy's live slots and branch counters, retires any
    // deepened byte-2 levels back to the freelist, and marks it Clean.
    // Safe to run on any thread once releaseForClearing has happened.
    void clear(Copy *copy) noexcept;

    Copy *copies() noexcept { return copies_; }
    std::size_t copyCount() const noexcept { return copyCount_; }
    std::uint64_t allocatedBytes() const noexcept {
        std::uint64_t total = 0;
        for (std::size_t c = 0; c < copyCount_; ++c) {
            total += copies_[c].bytes + copies_[c].deepBytes;
        }
        return total;
    }

private:
    Copy *copies_ = nullptr;
    std::size_t copyCount_ = 0;
    std::mutex mutex_;
};

}  // namespace chat

#endif  // CHAT_SKELETON_POOL_HPP
