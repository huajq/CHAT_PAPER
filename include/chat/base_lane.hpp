#ifndef CHAT_BASE_LANE_HPP
#define CHAT_BASE_LANE_HPP

#include <array>

// Task 7D-2/7E topology revision: one B1 BaseLane is the NUMA-local Base
// tree for one Base shard. Several CN workers on that NUMA node may install
// concurrently through ART OLC; each worker owns a distinct arena slice.
//
// A BaseLane owns exactly one ARTPOOL_OLC::Tree over an internally managed
// NodeAllocator/NumaArena on the shard's base NUMA node (the same ownership
// pattern as the WN CacheTable: the allocator is declared before the tree so
// the tree is destroyed first, and ART nodes are bump-allocated, never
// individually released). The constructor prebuilds the two-level N256
// skeleton for every high byte the shard owns (via initDirectNodes +
// buildBalancedTree(highByte)), so install() always starts from the
// production prebuilt-anchor contract; there is no lazy skeleton
// materialization.
//
// install() consumes one InstallTask in two strictly ordered phases:
//   1. validation (no tree mutation): the task's stable_index must be in
//      range; task generation/shard/cooperative-node/anchor must match the
//      Stable descriptor (and the batch generation) by plain value
//      comparison; the stable's anchor must belong to this lane's catalog
//      (catalog membership IS ShardMap::route ownership); the batch must be
//      format A and the stable span must satisfy the FlushBatch accessor
//      bounds (batch->materialized(stable) enforces them); every entry key
//      must be below 2^63, aligned to the stable's two-byte anchor, and
//      strictly ascending (no duplicates). Any violation throws
//      std::invalid_argument (or std::logic_error from the batch accessors)
//      BEFORE any tree mutation or publication — a rejected task changes
//      nothing.
//   2. publication: the ordered {key, value} span is installed through the
//      verified production B1 Tree::merge. Base leaves hold only the inline
//      {key, value} pair: no TID, payload pointer, owner token, loadKey
//      callback, checksum or validate pass.
//
// lookup() returns the complete stored 64-bit value verbatim with
// authoritative presence in a single ART traversal: Tree::lookupValue
// returns the full stored value (zero, bit63-set and UINT64_MAX included)
// for a matching leaf and std::nullopt for a miss. A key that violates the
// non-negative int64 domain or routes to a different shard is a
// routing-contract violation and throws std::invalid_argument.
//
// Threading: install(task, worker) binds the calling CN consumer to that
// worker's exclusive arena slice. Different workers may install concurrently
// into the same tree; ART OLC serializes conflicting structural mutations.
// A transport lane is the single caller for its worker id. install(task) is
// the single-worker convenience seam retained for direct lane tests/tools.
// lookup() is a read-only OLC path and may overlap all workers.
//
// InstallCounters provenance (per install() call; every field is exact, no
// estimation):
//   - input_entries: entries consumed from the validated batch span.
//   - nodes_visited: 3 x input_entries — the root / first-level / second-
//     level (anchor) skeleton node visits every merged entry performs per
//     the Tree::merge InsertStartMode::PrebuiltTwoByteSkeleton contract
//     (src/artpool_olc/TreeMutation.cpp). The below-anchor descent is
//     internal to the verified B1 merge and is deliberately NOT estimated.
//   - node_publications: ART nodes allocated from the lane arena during the
//     merge (fresh N4 level creations plus growth replacement nodes),
//     counted exactly in the arena allocate callback.
//   - cache_lines_touched: 64-byte lines spanned by those fresh node
//     allocations, sum of ceil(size / 64).
//   - structural_transitions: the subset of publications that are node
//     growth replacements (N16/N48/N256 allocations; N4-sized allocations
//     are new-level creations, not transitions). The ART node sizes are
//     distinct (128/320/1088/4160 B), so the size class identifies the type
//     exactly.

#include "artpool_olc/Tree.h"
#include "chat/base_anchor_catalog.hpp"
#include "chat/install_task.hpp"
#include "chat/node_allocator.hpp"
#include "chat/topology.hpp"

#include <cstdint>
#include <cstddef>
#include <optional>

namespace chat {

struct InstallCounters {
    std::uint64_t input_entries{};
    std::uint64_t nodes_visited{};
    std::uint64_t cache_lines_touched{};
    std::uint64_t node_publications{};
    std::uint64_t structural_transitions{};
};

struct BaseLaneConfig {
    // Capacity of EACH CN worker slice. The total NUMA arena is the exact
    // prebuilt-skeleton slice plus this value times cooperativeThreadCount.
    std::size_t workerArenaBytes = 128ull << 20;
};

class BaseLane {
public:
    // Arena sizing (internally managed). The prebuild slice holds the
    // two-level skeleton: 257 N256 nodes (4160 B each) per owned high byte,
    // at most 128 * 257 * 4160 B ~= 131 MiB for a one-shard map. One worker
    // worker slice backs one persistent CN consumer.
    static constexpr std::uint64_t kDefaultWorkerArenaBytes = 128ull << 20;

    // Validates the (shard, cooperative node) pair against the ShardMap
    // routing (std::out_of_range for a shard outside the map,
    // std::invalid_argument when the cooperative node is not the shard's
    // routed placement), builds the anchor catalog, allocates the arena on
    // the shard's base NUMA node and prebuilds the skeleton for every owned
    // high byte. The ShardMap must outlive the lane (same contract as
    // CacheTableConfig::shardMap).
    BaseLane(ShardId shard, CooperativeNodeId cooperativeNode,
             const ShardMap& shardMap, BaseLaneConfig config = {});
    BaseLane(const BaseLane&) = delete;
    BaseLane& operator=(const BaseLane&) = delete;

    // See the file-level comment for the two-phase contract. Returns the
    // per-install counters defined above.
    InstallCounters install(const InstallTask& task, std::uint32_t worker);
    InstallCounters install(const InstallTask& task) { return install(task, 0); }

    // The complete stored value with authoritative presence (see above).
    std::optional<std::uint64_t> lookup(std::uint64_t key) const;

    // memcpy-delta path: merges every leaf of one frozen shadow-anchor
    // subtree into the Base tree of this lane through the oflat insertActive
    // path. The shadow anchor must be frozen and disjoint from this tree
    // (the generation contract); the worker id selects the persistent arena
    // slice under the same contract as install().
    // replicaDelta translates the verbatim-copied child pointers of the
    // replica back into replica addresses (replica base minus source arena
    // base); zero when merging straight from the frozen arena.
    std::uint64_t mergeShadowAnchor(const ARTPOOL_OLC::N *shadowAnchor,
                                    std::ptrdiff_t replicaDelta,
                                    const chat::ArtAnchor &anchor,
                                    std::uint32_t worker);
    // MergeBreakdown accumulators (merge-scoped, see artpool_olc/MergeBreakdown.h).
    std::atomic<std::uint64_t> dbgMbdLocked_{0};
    std::atomic<std::uint64_t> dbgMbdNew_{0};
    std::atomic<std::uint64_t> dbgMbdSplit_{0};
    std::atomic<std::uint64_t> dbgMbdCas_{0};
    std::atomic<std::uint64_t> dbgMbdUpg_{0};
    std::atomic<std::uint64_t> dbgMbdExc_{0};
    std::atomic<std::uint64_t> dbgMbdN4_{0};
    std::atomic<std::uint64_t> dbgMbdN16_{0};
    std::atomic<std::uint64_t> dbgMbdN48_{0};
    // Structural sorted-run merge (M3) statistics.
    std::atomic<std::uint64_t> dbgRunRuns_{0};
    std::atomic<std::uint64_t> dbgRunBuiltNodes_{0};
    std::atomic<std::uint64_t> dbgRunGraftedKeys_{0};
    std::atomic<std::uint64_t> dbgRunFallbackKeys_{0};
    std::atomic<std::uint64_t> dbgWalkNs_{0};
    std::atomic<std::uint64_t> dbgGraftNs_{0};
    // Graft-only time (Base descent/build/publish per run), excluding the
    // shadow walk; dbgGraftNs_ minus this = shadow-traversal share.
    std::atomic<std::uint64_t> dbgRunGraftNs_{0};

    // Aggregate view of the lane merge diagnostic counters.
    struct DbgCounters {
        std::uint64_t mbdLocked = 0;
        std::uint64_t mbdNew = 0;
        std::uint64_t mbdSplit = 0;
        std::uint64_t mbdCas = 0;
        std::uint64_t mbdUpg = 0;
        std::uint64_t mbdExc = 0;
        std::uint64_t mbdN4 = 0;
        std::uint64_t mbdN16 = 0;
        std::uint64_t mbdN48 = 0;
        std::uint64_t runRuns = 0;
        std::uint64_t runBuiltNodes = 0;
        std::uint64_t runGraftedKeys = 0;
        std::uint64_t runFallbackKeys = 0;
        std::uint64_t walkNs = 0;
        std::uint64_t graftNs = 0;
        std::uint64_t runGraftNs = 0;
    };
    DbgCounters dbgTotals() const {
        DbgCounters t;
        t.mbdLocked = dbgMbdLocked_.load(std::memory_order_relaxed);
        t.mbdNew = dbgMbdNew_.load(std::memory_order_relaxed);
        t.mbdSplit = dbgMbdSplit_.load(std::memory_order_relaxed);
        t.mbdCas = dbgMbdCas_.load(std::memory_order_relaxed);
        t.mbdUpg = dbgMbdUpg_.load(std::memory_order_relaxed);
        t.mbdExc = dbgMbdExc_.load(std::memory_order_relaxed);
        t.mbdN4 = dbgMbdN4_.load(std::memory_order_relaxed);
        t.mbdN16 = dbgMbdN16_.load(std::memory_order_relaxed);
        t.mbdN48 = dbgMbdN48_.load(std::memory_order_relaxed);
        t.runRuns = dbgRunRuns_.load(std::memory_order_relaxed);
        t.runBuiltNodes = dbgRunBuiltNodes_.load(std::memory_order_relaxed);
        t.runGraftedKeys = dbgRunGraftedKeys_.load(std::memory_order_relaxed);
        t.runFallbackKeys = dbgRunFallbackKeys_.load(std::memory_order_relaxed);
        t.walkNs = dbgWalkNs_.load(std::memory_order_relaxed);
        t.graftNs = dbgGraftNs_.load(std::memory_order_relaxed);
        t.runGraftNs = dbgRunGraftNs_.load(std::memory_order_relaxed);
        return t;
    }

    // Read/write access to the lane tree for shadow-path visitors (the
    // frozen walk only needs a NodeHandle; the tree instance merely hosts
    // the traversal methods).
    const ARTPOOL_OLC::Tree &tree() const noexcept { return tree_; }
    ARTPOOL_OLC::Tree &tree() noexcept { return tree_; }
    // Live-structure census: sums sizeof(...) of every node reachable from
    // the root. Diagnostic for the memory report; the tree must be
    // quiescent (it is, at benchmark report time).
    std::uint64_t liveBytesForTesting() const;

    ShardId shard() const noexcept { return shard_; }
    CooperativeNodeId cooperativeNode() const noexcept { return cooperativeNode_; }
    std::uint32_t workerCount() const noexcept { return workerCount_; }
    const BaseAnchorCatalog& catalog() const noexcept { return catalog_; }
    // Diagnostics for tests and benchmarks.
    ArenaStats arenaStats() const { return allocator_.stats(); }
    // Read-only whole-tree leaf collection in key order (a pass-through of
    // Tree::collectLeaves), added for the Task-3 installer parity tests and
    // benchmark digests. Returns the number of entries written, capped at
    // capacity. Never mutates the tree; all structural writes still enter
    // through install(), where multiple worker slices share ART OLC.
    std::size_t collectLeaves(MaterializedEntry out[], std::size_t capacity) const;

private:
    friend class CooperativeNode;

    // The caller has already validated this lane from the same ShardMap
    // placement. Kept private so external callers cannot bypass lookup()'s
    // domain and shard contract.
    std::optional<std::uint64_t> lookupRouted(std::uint64_t key) const;
    // Batch-serving resumable descent for CooperativeNode's delegated-read
    // interleave; identical OLC semantics to lookupRouted().
    bool lookupValueStep(ARTPOOL_OLC::LookupStepper& stepper) const noexcept;

    static NumaArenaConfig validateAndMakeArenaConfig(ShardId shard,
                                                      CooperativeNodeId cn,
                                                      const ShardMap& map,
                                                      const BaseAnchorCatalog& catalog,
                                                      BaseLaneConfig config);
    static void* allocateCallback(void* context, std::size_t size, std::size_t alignment);
    static void* allocateOwnedCallback(void* context, std::size_t size,
                                       std::size_t alignment);
    static void deallocateOwnedCallback(void* context, void* address, std::size_t size,
                                        std::size_t alignment);

    const ShardMap* shardMap_;
    ShardId shard_;
    CooperativeNodeId cooperativeNode_;
    std::uint32_t workerCount_;
    BaseAnchorCatalog catalog_;
    // Declaration order: allocator_ is constructed before tree_ and
    // destroyed after it, so the Tree never outlives its arena.
    NodeAllocator allocator_;
    ARTPOOL_OLC::Tree tree_;
};

}  // namespace chat

#endif  // CHAT_BASE_LANE_HPP
