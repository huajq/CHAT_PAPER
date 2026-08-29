#ifndef CHAT_CACHE_TABLE_HPP
#define CHAT_CACHE_TABLE_HPP

// WN-owned CacheTable with a thin worker-epoch quiescence protocol and a
// Mutable -> Closing -> Quiescent -> Frozen lifecycle.
//
// Each CacheTable exclusively owns:
//   - one generation identifier,
//   - one NodeAllocator/NumaArena (all ART nodes),
//   - one ARTPOOL_OLC::Tree,
//   - per-worker writer/capacity counters (no shared writer hotspot),
//   - the set of high-byte prefixes the owning WN is responsible for.
//
// KV semantics: the production B1 ART stores every record as a 16-byte
// inline child slot holding the {key, tid} pair, so the key is materialized
// inside the index and no operation ever resolves a key from caller payload
// storage. The 8-byte payload TID is stored and returned verbatim; whatever
// it refers to stays caller-owned, exactly as before, but the table never
// dereferences it, so the pointed-to storage no longer needs to hold the
// key or outlive the entry's generation. ART nodes are bump-allocated from
// the current worker's arena slice and are never released individually; the
// whole generation is reclaimed in bulk when the table is destroyed. Member
// declaration order guarantees the Tree is destroyed before the
// NodeAllocator/NumaArena it allocates from.

#include "artpool_olc/Tree.h"
#include "chat/node_allocator.hpp"
#include "chat/topology.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace chat {

// Task 7B key contract: non-negative int64 keys in [0, INT64_MAX]. Callers
// validate at their input boundary (WorkingNode::put/lookupLocal) so routing
// and the ART hot path stay branch-free.
using Key = std::int64_t;
// Caller-defined 8-byte payload stored in the ART leaf slot next to the
// materialized key. The table stores and returns it verbatim and never
// dereferences it; whatever it refers to stays caller-owned. The tree
// accepts the full 64-bit value domain, zero and bit-63-set patterns
// included (see Tree.h insert/lookupValue). Every WorkingNode read path is
// presence-aware since Task 7E-4 (lookupLocal and the direct/batch read all
// probe through Tree::lookupValue), so a stored 0 is an authoritative hit
// returned verbatim exactly like any other value — there is no zero-as-miss
// convention anywhere in the WN layer. DELETE, version conflicts and
// tombstones are deferred to a later stage.
using Value = std::uint64_t;
using GenerationId = std::uint64_t;

enum class CacheTableState : std::uint8_t {
    Mutable,
    Closing,
    Quiescent,
    Frozen,
};

// Result visible from WorkingNode::put().
enum class PutStatus : std::uint8_t {
    Stored,
    StoredRotationSuggested,
    ForeignKey,
    OutOfSpace,
};

// Internal result of one CacheTable mutation. GenerationClosed is consumed by
// WorkingNode and never crosses the public PUT status interface.
enum class InsertResult : std::uint8_t {
    Stored,
    StoredRotationSuggested,
    OutOfSpace,
    GenerationClosed,
};

struct CacheTableConfig {
    // Must outlive the table. Ownership is derived exclusively through
    // ShardMap::route(); ShardId == highByte is never assumed.
    const ShardMap* shardMap = nullptr;
    WorkingNodeId node;
    GenerationId generation = 0;
    std::size_t arenaBytes = 1ull << 30;        // 1 GiB per generation
    // 256 MiB prebuild slice: the B1 two-level skeleton costs 257 N256 nodes
    // (4160 B each) per owned high byte, ~131 MiB for all 128 high bytes.
    std::size_t prebuildBytes = 256ull << 20;
    std::uint32_t workerCount = 0;              // required, matches the arena
    // Soft rotation threshold, NOT a hard cap: each worker re-samples the
    // global write count every kCapacityCheckInterval writes, so successful
    // writes may overshoot the limit by a bounded amount before OutOfSpace is
    // observed.
    // There is deliberately
    // no per-write global reservation counter on the hot path.
    std::uint64_t generationWriteLimit = 5000000;
    std::uint64_t rotationThreshold = 4750000;      // 95%, matches the old system
};

class CacheTable;

class CacheTable {
public:
    // Binds the prebuild slice, initializes the direct-node table, and builds
    // the balanced skeleton for every high byte this WN owns. Throws
    // std::invalid_argument for an invalid config and std::bad_alloc when the
    // arena cannot hold the skeleton; a throwing constructor leaves no
    // partially-owned resources behind.
    explicit CacheTable(CacheTableConfig config);
    // Adopts a prebuilt skeleton borrowed from a SkeletonPool copy instead
    // of building one per generation (see skeleton_pool.hpp).
    CacheTable(CacheTableConfig config, ARTPOOL_OLC::N *skeletonRoot,
               std::atomic<ARTPOOL_OLC::N *> *skeletonTable,
               const void *skeletonToken);
    CacheTable(const CacheTable&) = delete;
    CacheTable& operator=(const CacheTable&) = delete;
    ~CacheTable();

    // Constructs the arena, direct-node table and worker state, but leaves
    // the balanced skeleton as independently claimable high-byte tasks.
    // WorkingNode owns the unpublished table until every task completes.
    static std::unique_ptr<CacheTable> makeDeferredPrebuild(CacheTableConfig config);
    // Pooled-arena construction: the table references (does not own) a WN
    // pool arena, so retirement returns it for cursor-reset reuse instead
    // of munmap.
    static std::unique_ptr<CacheTable> makeWithPooledArena(
        CacheTableConfig config, bool deferPrebuild,
        ARTPOOL_OLC::N *skeletonRoot,
        std::atomic<ARTPOOL_OLC::N *> *skeletonTable,
        const void *skeletonToken, NumaArena *pooledArena);
    // Non-null when this table uses a pooled (non-owned) arena.
    NumaArena *pooledArena() noexcept { return allocator_.externalArena(); }
    static std::unique_ptr<CacheTable> makeWithSkeleton(
        CacheTableConfig config, ARTPOOL_OLC::N *skeletonRoot,
        std::atomic<ARTPOOL_OLC::N *> *skeletonTable, const void *skeletonToken);
    // The borrowed pool skeleton this table adopted (nullptr for legacy
    // per-generation builds). detachSkeleton() releases the tree's grip on
    // it; the pool owns the nodes.
    const void *borrowedSkeleton() const noexcept { return skeletonToken_; }
    void detachSkeleton() noexcept;
    // NUMA node the arena of `config` would be placed on (ShardMap-derived);
    // used by the WorkingNode to place the persistent skeleton pool.
    static int numaNodeForConfig(const CacheTableConfig &config);
    std::size_t prebuildTaskCount() const noexcept {
        return skeletonToken_ != nullptr ? 0 : ownedHighByteCount_;
    }
    void buildPrebuildTask(std::size_t task);

    // One table-level CAS decides the single freezer (Mutable -> Closing).
    // ART itself has no production admission gate.
    bool beginClosing() noexcept;
    // Slow path: a process-private membarrier followed by an O(worker) scan
    // of mutation epoch cells. No ART node traversal occurs here.
    void waitForQuiescence() noexcept;
    // Publishes Frozen; must follow waitForQuiescence().
    void markFrozen() noexcept;

    // Performs one epoch-announced mutation. The caller must have a valid worker id and
    // must have bound this table's worker slice through bindWorkerForGeneration.
    // The {key, payloadTid} pair is materialized in the ART leaf slot
    // directly; the table never reads through the payload. Returns OutOfSpace
    // once this worker's sampled global write count reaches the generation
    // write limit; the write is then not performed. The limit is a soft
    // rotation threshold (see CacheTableConfig), so the actual number of
    // successful writes can exceed it by a bounded overshoot. Returns
    // StoredRotationSuggested at a capacity sampling boundary when the
    // observed write count reaches the rotation threshold. GenerationClosed
    // means the table entered Closing before this mutation committed. std::bad_alloc
    // from ART node growth propagates (arenas must be sized generously, same
    // contract as the Task 6 driver).
    InsertResult insert(Key key, Value payloadTid, std::uint32_t worker,
                        bool measureTiming = false);

    // Rebinds the current thread to this table's worker slice. WorkingNode
    // calls this only on the first PUT for a generation or after a generation
    // switch, so the steady path does not inspect thread-local allocator state.
    void bindWorkerForGeneration(std::uint32_t worker);

    struct InsertTimingStats {
        std::uint64_t rawArtNs = 0;
        std::uint64_t samples = 0;
    };

    static void resetInsertTimingStats() noexcept;
    static InsertTimingStats insertTimingStats() noexcept;

    // Per-generation (per-table) raw-ART timing, same sampling cadence as
    // the process-global counters: lets rotation-time diagnostics attribute
    // insert cost to the exact generation that absorbed it.
    InsertTimingStats generationInsertTiming() const noexcept {
        return {rawArtTimingNs_.load(std::memory_order_relaxed),
                rawArtTimingSamples_.load(std::memory_order_relaxed)};
    }

    std::atomic<std::uint64_t> rawArtTimingNs_{0};
    std::atomic<std::uint64_t> rawArtTimingSamples_{0};

    std::uint64_t quiescenceSpinRounds() const noexcept {
        return quiescenceSpinRounds_.load(std::memory_order_relaxed);
    }
    std::uint64_t protocolViolations() const noexcept {
        return protocolViolations_.load(std::memory_order_relaxed);
    }

#if CHAT_RUNTIME_TESTING
    using MutationHook = void (*)(void*, GenerationId, std::uint32_t);
    using QuiescenceHook = void (*)(void*, GenerationId);
    void setMutationHookForTesting(MutationHook hook, void* context) const noexcept;
    void setQuiescenceHookForTesting(QuiescenceHook hook, void* context) const noexcept;
#endif


    CacheTableState state() const noexcept { return state_.load(std::memory_order_acquire); }
    GenerationId generation() const noexcept { return config_.generation; }
    WorkingNodeId node() const noexcept { return config_.node; }
    std::uint32_t workerCount() const noexcept { return workerCount_; }
    const CacheTableConfig& config() const noexcept { return config_; }

    bool ownsHighByte(std::uint8_t highByte) const noexcept;
    // Number of successful writes on this table (sum of per-worker published
    // counters). While Mutable this may lag the worker-local counters by the
    // publication interval; after waitForQuiescence()/markFrozen() it is exact.
    std::uint64_t writeCount() const noexcept;

    // Prewarm suggestion: set once the generation crosses half full; the
    // first consumer starts the collaborative replacement build early so
    // the rotation no longer pays it inline on the foreground path.
    void suggestPrebuild() noexcept {
        prebuildSuggested_.store(true, std::memory_order_release);
    }
    // Plain-load probe for the hot put path: read before exchanging so the
    // exchange happens at most once per generation instead of every 256 puts.
    bool prebuildSuggested() const noexcept {
        return prebuildSuggested_.load(std::memory_order_acquire);
    }
    bool consumePrebuildSuggestion() noexcept {
        return prebuildSuggested_.exchange(false, std::memory_order_acq_rel);
    }
    ArenaStats arenaStats() const { return allocator_.stats(); }

    // Read access for lookups (epoch-free OLC hot path) and for the Task 7C
    // flush job, which serializes the frozen table through this accessor
    // (Tree::subtreeForPrefix/countLeaves/collectLeaves). The caller must
    // guarantee the table stays alive for the whole access: WorkingNode
    // reader slots pin lookups, a FrozenGenerationLease pins serialization.
    const ARTPOOL_OLC::Tree& tree() const noexcept { return tree_; }
    // Live-structure census (same contract as BaseLane::liveBytesForTesting;
    // the table must be quiescent).
    std::uint64_t liveBytesForTesting() const;

    // Per-generation recency existence filter (insert-built). Returns false
    // ONLY when the key is definitely absent from this table's ART, so a
    // pinned read may skip the OLC descent entirely; true is conservative
    // (proceed to probe). Filter bits are set BEFORE the tree insert
    // publishes the key, so a committed write can never be false-negative —
    // a positive only costs one probe. All accesses go through relaxed
    // per-byte atomic_ref: 0->1 transitions are idempotent and no torn
    // multi-bit state can exist, so there is no data race.
    bool possiblyContains(Key key) const noexcept;

    // Diagnostics for tests and benchmarks.
    const void* arenaBaseAddress() const noexcept { return arenaBase_; }
    struct LifetimeCounts {
        std::uint64_t tablesConstructed = 0;
        std::uint64_t tablesDestroyed = 0;
        std::uint64_t ownedAllocated = 0;
        std::uint64_t ownedReleased = 0;
    };
    static LifetimeCounts lifetimeCountsForTesting() noexcept;

private:
    CacheTable(CacheTableConfig config, bool deferPrebuild);
    CacheTable(CacheTableConfig config, bool deferPrebuild,
               ARTPOOL_OLC::N *skeletonRoot,
               std::atomic<ARTPOOL_OLC::N *> *skeletonTable,
               const void *skeletonToken,
               NumaArena *pooledArena = nullptr);
    // Padded per-worker capacity state. The worker owning a slot updates the
    // plain fields. localWritten is incremented while the mutation cell is
    // active; quiescence publishes it only after no old-generation mutation
    // can still be in flight.
    struct alignas(64) WorkerSlot {
        std::atomic<std::uint64_t> mutationValue{0};
        std::atomic<std::uint64_t> publishedWritten{0};
        std::uint64_t localWritten = 0;
        std::uint64_t globalSnapshot = 0;
        std::uint64_t sampleRemaining = kCapacityCheckInterval;
        bool capacityClosed = false;

        void beginMutation(std::uint64_t epoch) noexcept {
            mutationValue.store((epoch << 1) | 1u, std::memory_order_release);
        }

        void finishMutation(std::uint64_t epoch) noexcept {
            mutationValue.store(epoch << 1, std::memory_order_release);
        }

        bool isActiveFor(std::uint64_t epoch) const noexcept {
            const std::uint64_t observed =
                mutationValue.load(std::memory_order_acquire);
            return observed == ((epoch << 1) | 1u);
        }
    };
    static_assert(sizeof(WorkerSlot) == 64, "worker slots must not share cache lines");
    static constexpr std::uint64_t kCapacityCheckInterval = 1024;

  public:
    static NumaArenaConfig validateAndMakeArenaConfig(const CacheTableConfig& config);
    static int computeOwnedHighBytes(const CacheTableConfig& config,
                                     std::uint64_t owned[2]);
  private:
    static void* allocateCallback(void* context, std::size_t size, std::size_t alignment);
#ifdef CHAT_ABL_MALLOC_NODES
    // Ablation "generic malloc" nodes: per-node malloc with deferred bulk
    // free at table destruction. The quiescence protocol never frees
    // individual nodes mid-generation, so deferral preserves semantics.
    void* mallocTrackNode(std::size_t size, std::size_t alignment);
    std::vector<void*> mallocTracked_;
    std::atomic_flag mallocTrackedLock_ = ATOMIC_FLAG_INIT;
#endif
    static void* allocateOwnedCallback(void* context, std::size_t size,
                                       std::size_t alignment);
    static void deallocateOwnedCallback(void* context, void* address, std::size_t size,
                                        std::size_t alignment);

    void publishWriterCount(WorkerSlot& slot) noexcept {
        slot.publishedWritten.store(slot.localWritten, std::memory_order_release);
    }

    const CacheTableConfig config_;
    // 128-bit bitmap of owned high bytes (non-negative int64 keys have their
    // high byte in [0, 127]).
    std::uint64_t ownedHighBytes_[2] = {0, 0};
    std::uint8_t ownedHighByteOrder_[128]{};
    std::size_t ownedHighByteCount_ = 0;
    // Declaration order: allocator_ is constructed before tree_ and destroyed
    // after it, so the Tree never outlives its arena.
    NodeAllocator allocator_;
    ARTPOOL_OLC::Tree tree_;
    const void* arenaBase_ = nullptr;
    const void *skeletonToken_ = nullptr;
    std::atomic<CacheTableState> state_{CacheTableState::Mutable};
    std::atomic<bool> prebuildSuggested_{false};
    std::unique_ptr<WorkerSlot[]> slots_;
    // Backing store for possiblyContains(): power-of-two bit count sized at
    // ~4 bits per capacity key, allocated on the table's NUMA node and
    // numa_free'd in the destructor. Blocked-word layout: every put performs
    // ONE relaxed fetch_or on a single 64-bit word. nullptr disables the
    // filter (possiblyContains then always returns true).
    std::uint8_t* existenceFilter_ = nullptr;
    std::size_t existenceFilterBits_ = 0;
    std::size_t existenceFilterBytes_ = 0;
    static std::uint64_t filterMix(std::uint64_t x) noexcept;
    void recordInFilter(Key key) noexcept;
    std::uint32_t workerCount_ = 0;
    std::atomic<std::uint64_t> quiescenceSpinRounds_{0};
    std::atomic<std::uint64_t> protocolViolations_{0};
#if CHAT_RUNTIME_TESTING
    mutable MutationHook mutationHook_ = nullptr;
    mutable void* mutationHookContext_ = nullptr;
    mutable QuiescenceHook quiescenceHook_ = nullptr;
    mutable void* quiescenceHookContext_ = nullptr;
#endif
};

}  // namespace chat

#endif  // CHAT_CACHE_TABLE_HPP
