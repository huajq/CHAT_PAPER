#ifndef CHAT_WORKING_NODE_HPP
#define CHAT_WORKING_NODE_HPP

// Task 7B: WorkingNode — owns the active CacheTable generation plus at most
// one unacknowledged frozen generation, and drives safe rotation:
//
//   1. The replacement is fully constructed and prebuilt while the old active
//      table is still Mutable; a construction failure leaves the old active
//      table writable (ReplacementAllocationFailed).
//   2. The old table goes Mutable -> Closing (one CAS), the replacement is
//      published immediately, and the old table reaches Quiescent through an
//      O(worker) epoch scan before it is marked Frozen.
//   3. The closing old generation remains visible as the frozen read source;
//      leases and serialization only accept it after Frozen is published.
//   4. Writers arriving after Closing spin on the published active pointer and
//      retry; they never write the old table again.
//   5. A second rotation is rejected while a frozen generation is still
//      unacknowledged (FrozenGenerationPending). Task 7C consumes the frozen
//      generation through flush job (FrozenGenerationLease in, immutable
//      FlushBatch out) but never acknowledges it; since Task 7E-3 the
//      WorkingNode itself owns the acknowledgement: the driver registers the
//      frozen generation's required cooperative-node set with
//      beginCooperativeCompletion and hands every CN's DrainResult to
//      reportCooperativeCompletion; the report that completes an all-success
//      required set performs the exactly-once acknowledgeFrozen, and a
//      failed report means no acknowledgement at all. Tests/benchmarks may
//      still trigger acknowledgeFrozen explicitly.
//   6. Task 7C serialization pins the frozen generation with a move-only
//      FrozenGenerationLease (acquireFrozenGeneration): acknowledgement
//      unpublishes first, then waits for BOTH the reader grace period and
//      the outstanding lease count before destroying the generation, so a
//      held lease always keeps the frozen table alive.
//
// The hot path uses no shared_ptr: active_/frozen_ are atomic raw pointers;
// real ownership lives in unique_ptrs that only the rotation/acknowledgement
// slow path (serialized by rotationMutex_) touches. Both lookups and writes
// pin the table they are about to touch through a per-worker padded reader
// slot; acknowledgement first unpublishes the frozen table, then waits for a
// reader grace period before destroying the generation.
//
// Task 7E-4 adds the configure-once non-owning CooperativeNode read registry
// and the production direct read: configureReadRegistry publishes an
// immutable pointer table indexed by typed CooperativeNodeId under a
// configure-time-only mutex (release/acquire publication), and
// lookupDirect/lookupDirectBatch resolve fixed recency active -> frozen ->
// BaseLane with the stored value returned verbatim — probeTree is the
// presence-aware Tree::lookupValue, so 0, bit-63-set and UINT64_MAX values
// are all authoritative hits. The direct-read hot path takes no registry
// mutex, performs no heap allocation and keeps the no-shared_ptr rule.

#include "chat/cache_table.hpp"
#include "chat/skeleton_pool.hpp"
#include "chat/stable.hpp"
#include "chat/topology.hpp"
#include "chat/flush_slab_pool.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <optional>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

namespace chat {

// PutStatus is declared in cache_table.hpp. WorkingNode::put consumes the
// internal CacheTable::InsertResult and keeps generation closure private.

enum class RotateStatus : std::uint8_t {
    Rotated,
    RotationInProgress,
    FrozenGenerationPending,
    ReplacementAllocationFailed,
};

// Rotation output only: an observation of the frozen generation taken at
// rotation time. It does NOT pin the table against acknowledgement — Task 7C
// tree access must hold a FrozenGenerationLease instead.
struct FrozenGenerationView {
    GenerationId generation = 0;
    const CacheTable* table = nullptr;
};

struct WorkingNodeConfig {
    WorkingNodeId node;
    std::uint32_t workerCount = 0;  // required; one worker id per thread
    std::size_t arenaBytes = 1ull << 30;        // per generation, 1 GiB
    std::size_t prebuildBytes = 256ull << 20;   // per generation, 256 MiB
    std::uint64_t generationWriteLimit = 5000000;  // soft rotation threshold (see CacheTableConfig)
    std::uint64_t rotationThreshold = 4750000;
    // Persistent skeleton pool size (A/B copies adopted by rotations instead
    // of rebuilding per generation). 0 disables the pool (legacy per-gen
    // build path; required by tests that hook replacement tasks).
    std::size_t skeletonPoolCopies = 3;  // lifecycle needs 3: Frozen G-1 +
                                        // Active G + Ready G+1 (was 2)
};

struct WorkingNodeStats {
    std::uint64_t writerRetries = 0;  // generation-closed mutations that retried
};

// Per-worker put protocol counters. The counters are written only by the
// owning workload thread and must be read after those threads have joined
// (the existing writerRetries counter remains atomic for live polling tests).
// Keeping these counters non-atomic makes the diagnostic ablation observable
// without adding another locked operation to every put.
struct WorkingNodePutProtocolStats {
    std::uint64_t puts = 0;
    std::uint64_t activeLoads = 0;
    std::uint64_t pinFastPathHits = 0;
    std::uint64_t pinSlowPathAttempts = 0;
    std::uint64_t pinRevalidationFailures = 0;
    std::uint64_t artInserts = 0;
    std::uint64_t outOfSpace = 0;
    std::uint64_t retries = 0;
};

// Phase timings of the last completed rotation. Offsets are relative to the
// rotation start; durations measure their own phase. Written under
// rotationMutex_ by the rotating thread.
struct RotationPhaseTimings {
    std::uint64_t replacementBuildNs = 0;   // duration: construct + prebuild
    std::uint64_t replacementReadyNs = 0;   // offset: replacement ready
    std::uint64_t stateCloseNs = 0;         // duration: Mutable -> Closing
    std::uint64_t activePublishNs = 0;      // duration: replacement active publish
    std::uint64_t quiescenceNs = 0;         // duration: membarrier + O(worker) scan
    std::uint64_t quiescenceSpinRounds = 0;
    std::uint64_t serializeStartDelayNs = 0;
    std::uint64_t rotationTotalNs = 0;      // duration: whole rotation
    std::uint64_t replacementTaskCount = 0;
    std::uint64_t replacementTasksCompleted = 0;
    std::uint64_t replacementTasksFailed = 0;
    std::uint64_t replacementMaxTaskNs = 0;
    std::uint64_t replacementHelperThreads = 0;
};

// cooperative_node.hpp (which includes this header) owns the DrainStatus /
// DrainResult definitions; the completion aggregation interface references
// them by declaration.
enum class DrainStatus : std::uint8_t;
struct DrainResult;
// The Task 7E-4 read registry stores non-owning pointers to the persistent
// framework-owned cooperative nodes; only the declaration is needed here.
class CooperativeNode;
class DelegatedReader;

// Driver-visible snapshot of the cooperative completion tracker of the
// current/last frozen generation (diagnostics; see completionForTesting).
struct CooperativeCompletionSnapshot {
    GenerationId generation{};
    std::size_t requiredCount{};
    std::size_t reportedCount{};
    bool failed{};
    bool ackAttempted{};
    bool acknowledged{};
};

class WorkingNode;

// Move-only RAII lease pinning the owned frozen generation against
// acknowledgement destruction (Task 7C: serialization must hold a lease for
// the whole tree access). Non-empty leases come only from
// WorkingNode::acquireFrozenGeneration(); the destructor performs a single
// release decrement on the WorkingNode lease counter — it never touches
// rotationMutex_, so a lease may be released while an acknowledgeFrozen
// call holds the mutex and waits for the count. A lease is not
// thread-affine, but handing one to another thread needs caller-side
// synchronization, and it must not outlive its WorkingNode.
class FrozenGenerationLease {
public:
    FrozenGenerationLease() noexcept = default;
    FrozenGenerationLease(const FrozenGenerationLease&) = delete;
    FrozenGenerationLease& operator=(const FrozenGenerationLease&) = delete;
    FrozenGenerationLease(FrozenGenerationLease&&) noexcept;
    FrozenGenerationLease& operator=(FrozenGenerationLease&&) noexcept;
    ~FrozenGenerationLease();

    // Generation the lease pins; 0 on an empty lease.
    GenerationId generation() const noexcept { return generation_; }
    // The pinned frozen table, guaranteed alive until the lease is released.
    // Calling this on an empty lease is a contract violation and throws
    // std::logic_error.
    const CacheTable& table() const;
    explicit operator bool() const noexcept { return node_ != nullptr; }

private:
    friend class WorkingNode;
    FrozenGenerationLease(WorkingNode* node, GenerationId generation,
                          const CacheTable* table) noexcept
        : node_(node), generation_(generation), table_(table) {}
    void release() noexcept;

    WorkingNode* node_ = nullptr;
    GenerationId generation_ = 0;
    const CacheTable* table_ = nullptr;
};

class WorkingNode {
    friend class DelegatedReader;
public:
    // Move-only, thread-affine worker binding. At most one WorkerContext per
    // worker id exists at any time (bindWorker throws otherwise). The context
    // caches the allocator table binding; it is refreshed only when a
    // generation changes.
    //
    // pin caching: put()/lookupLocal() pin the table they touch through the
    // worker's reader slot; the context caches the pinned table and skips the
    // seq_cst republish while operations keep hitting the same generation.
    // Frozen-generation probes use a transient pin, so the cache only ever
    // holds the ACTIVE table — the acking thread's own pin can then never
    // match the generation it retires (self-deadlock avoidance). The pin is
    // switched atomically on generation change and released on
    // releasePin()/destruction (required before acknowledgeFrozen on the
    // same thread).
    class WorkerContext {
    public:
        WorkerContext() noexcept = default;
        WorkerContext(const WorkerContext&) = delete;
        WorkerContext& operator=(const WorkerContext&) = delete;
        WorkerContext(WorkerContext&& other) noexcept;
        WorkerContext& operator=(WorkerContext&& other) noexcept;
        ~WorkerContext();
        std::uint32_t workerIndex() const noexcept { return worker_; }

    private:
        friend class WorkingNode;
        WorkerContext(WorkingNode* node, std::uint32_t worker) noexcept;
        void release() noexcept;

        WorkingNode* node_ = nullptr;
        std::uint32_t worker_ = 0;
        std::thread::id owner_;
        const CacheTable* pinned_ = nullptr;  // mirrors the worker's reader slot
        const CacheTable* boundTable_ = nullptr;
        std::uint64_t timingSequence_ = 0;
    };

    // Copies the ShardMap so routing stays valid regardless of caller
    // lifetime. The initial active generation is built by the constructor; a
    // construction failure propagates (the WorkingNode simply does not exist).
    WorkingNode(const ShardMap& shardMap, WorkingNodeConfig config);
    WorkingNode(const WorkingNode&) = delete;
    WorkingNode& operator=(const WorkingNode&) = delete;
    ~WorkingNode();

    WorkerContext bindWorker(std::uint32_t worker);

    // Writes one {key, payload} pair into the currently published active
    // table. Hot path goes straight to pin/epoch-announced raw insert — the key
    // contract (non-negative int64), the ownership contract (key belongs to
    // this WN) and the payload contract (opaque 8-byte value from the full
    // 64-bit domain — the tree imposes no nonzero or bit-63 restriction —
    // stored verbatim and never dereferenced by the table; the read paths
    // are presence-aware since Task 7E-4, so a stored 0 reads back verbatim
    // like any other value) are CALLER obligations, exactly like ARTOLC:
    // they are validated nowhere on this path.
    // Never starts a rotation from inside the mutation; a full table only
    // yields StoredRotationSuggested / OutOfSpace.
    PutStatus put(Key key, Value payloadTid, WorkerContext& ctx);

    // Fixed recency: active -> frozen -> miss. A newer value in the active
    // table shadows an older value of the same key in the frozen table.
    std::optional<Value> lookupLocal(Key key, WorkerContext& ctx) const;

    // Drives one full rotation as described above. `out` identifies the
    // frozen generation on Rotated and is untouched otherwise.
    RotateStatus tryFreezeAndRotate(FrozenGenerationView& out);

    // Returns a move-only lease pinning the owned frozen generation against
    // acknowledgement destruction; Task 7C serialization must hold one for
    // its entire tree access. Returns std::nullopt when no frozen generation
    // exists. Slow path only: the rotation mutex is held just long enough to
    // confirm the owned frozen pointer and increment the lease count.
    std::optional<FrozenGenerationLease> acquireFrozenGeneration();

    // Unpublishes the frozen generation, waits until no worker reader slot
    // references it (reader grace period) and no FrozenGenerationLease is
    // outstanding (lease grace period), then destroys the generation.
    // Returns false — without unpublishing anything — when there is no
    // frozen generation or the id mismatches.
    //
    // CONTRACT: the CALLING thread must not hold a reader pin (its
    // WorkerContext must not have touched any table since its last pin was
    // released) — otherwise the grace period waits for the caller itself,
    // which is a self-deadlock. Call releasePin(ctx) (or destroy the context)
    // first. Pins held by OTHER threads are exactly what the grace period is
    // for; it waits until their next operation or context destruction.
    bool acknowledgeFrozen(GenerationId generation);

    // Pins the current active generation through this worker's reader slot
    // for one short scan-view capture (scan contract: the pin is released
    // again as soon as one page is materialized, so acknowledgeFrozen is
    // never held back beyond a page). Returns nullptr if there is no active
    // generation or the pin revalidation fails (caller retries).
    const CacheTable* pinActiveForScan(WorkerContext& ctx) noexcept;
    // Scan-only Frozen pin: per-worker publication paired with the same
    // unpublish/grace discipline as the active reader slot. Held for one
    // materialized page; uses neither rotationMutex_ nor frozenLeaseCount_.
    const CacheTable* pinFrozenForScan(WorkerContext& ctx) noexcept;
    void releaseFrozenForScan(WorkerContext& ctx) const noexcept;

    // Releases the reader pin currently cached by this context, if any.
    // Required before acknowledgeFrozen() on the same thread (see its
    // contract). Context destruction releases the pin as well.
    void releasePin(WorkerContext& ctx) const noexcept;

    // --- Task 7E-3 cooperative completion aggregation (driver slow path) ---
    //
    // Registers the required cooperative-node set of the CURRENT frozen
    // generation (called after rotation, once the generation routing is
    // determined). std::logic_error: a previous acknowledgement is still in
    // flight (ackAttempted && !acknowledged && !failed), the generation is
    // not the currently published frozen generation, a tracker for this
    // generation already exists, the set is empty, exceeds the shard count,
    // contains a duplicate id, or names a cooperative node that serves no
    // shard of this working node. A rejected begin publishes nothing.
    void beginCooperativeCompletion(GenerationId generation,
                                    std::span<const CooperativeNodeId> required);
    // Hands one required CN's immutable drain report to the aggregation.
    // Fail-closed (std::logic_error): WorkingNode/generation mismatch, a
    // cooperative node outside the required set, a duplicate report, or a
    // source/topology identity mismatch — a rejected report changes nothing.
    // The report completing an all-success required set performs the
    // exactly-once acknowledgeFrozen AFTER releasing completionMutex_ (the
    // ack waits for the reader/lease grace periods under rotationMutex_);
    // any failed report means no acknowledgement at all, and an ack refusal
    // or exception is recorded as a failure without a retry.
    void reportCooperativeCompletion(const DrainResult& report);
    // Diagnostic snapshot of the completion tracker (tests/benchmarks).
    CooperativeCompletionSnapshot completionForTesting() const {
        std::lock_guard<std::mutex> lock(completionMutex_);
        return {completion_.generation, completion_.requiredCount,
                completion_.reportedCount, completion_.failed,
                completion_.ackAttempted, completion_.acknowledged};
    }

    // --- Task 7E-4 configure-once read registry and production direct read ---
    //
    // Publishes the immutable non-owning CooperativeNode registry used by the
    // direct read path, indexed by typed CooperativeNodeId. Configure-once:
    // a second call is std::logic_error. The entries must be non-null, free
    // of duplicate typed ids, run the SAME ShardMap content as this Working
    // Node (every ShardPlacement field of every shard is compared) and cover
    // the routed cooperative node of every shard this WorkingNode owns; any
    // violation is std::invalid_argument and publishes nothing. The registry
    // stores framework-owned persistent addresses only: WorkingNode never
    // deletes them and never shared-owns them, and they must outlive the
    // direct reads.
    void configureReadRegistry(
        std::span<const CooperativeNode* const> cooperativeNodes);

    // --- Task 8 (变更 1) write-path collaborative flush ---
    //
    // Replicates the CHAT_OLD writer-inline flush: the flush lives on the WN
    // write path instead of a separate helper pool. The trigger is
    // return-code driven — put() receiving PutStatus::OutOfSpace drives (or
    // joins) the flush of the full active generation, then retries the write.
    // The flush is phase-split: writers that joined the full old generation
    // help rotation and return after active publication + quiescence; the
    // owner serializes/enqueues in the background, joined only by writers
    // naturally backpressured after filling the replacement. The routed CNs
    // persist InstallTasks into BaseLane, and deferred drain + acknowledgement
    // still run through
    // beginCooperativeCompletion/reportCooperativeCompletion.
    //
    // configureFlushTargets registers the configure-once non-owning flush
    // targets: the CooperativeNode of every routed shard of this WorkingNode
    // plus all pre-bound ProducerEndpoints for that CN's transport lanes. The
    // caller binds each endpoint exactly once. Configures nothing on
    // failure. Validation mirrors configureReadRegistry (null/duplicate/
    // coverage/topology-identity checks).
    struct FlushTargetConfig {
        CooperativeNode* cooperativeNode = nullptr;  // non-owning
        // One opaque ProducerEndpoint address per persistent CN transport
        // lane. cooperative_node.hpp owns the nested endpoint type, so the
        // public interface carries non-owning addresses only.
        std::span<const void* const> producerEndpoints;
    };
    void configureFlushTargets(std::span<const FlushTargetConfig> targets);

    // Drains and acknowledges the tail frozen generation left Closed-but-
    // undrained by the write-path flush (the driver calls this at the end of
    // a LOAD phase). No-op when no frozen generation is pending. Blocks until
    // an in-flight collaborative serialize+enqueue has closed, then drives
    // the drain of the pending generation through the cooperative completion
    // aggregation (reportCooperativeCompletion performs the exactly-once
    // acknowledgeFrozen). A failed drain is recorded and throws
    // std::logic_error. The tail ACTIVE generation is deliberately NOT
    // flushed (it remains a read source; CHAT_OLD discards its tail
    // memtable, and this path is outside the LOAD timing window).
    void finishPendingFlush();

    // Diagnostics for tests/benchmarks: the last completed flush and the
    // cumulative claim accounting of the collaborative serialize.
    struct FlushStats {
        GenerationId lastFlushedGeneration = 0;  // owner-written under flushMutex_
        std::uint64_t entriesFlushed = 0;        // owner-written under flushMutex_
        std::uint64_t stablesFlushed = 0;        // owner-written under flushMutex_
        std::uint64_t tasksClaimed = 0;    // fetch_add outcomes (all passes)
        std::uint64_t tasksCompleted = 0;  // finishedTasks increments (all passes)
        std::uint64_t inlineClaims = 0;    // successful put-path task claims
        std::uint64_t inlineClaimTasks = 0;
        std::uint64_t inlineClaimNs = 0;
        std::uint64_t lanesUsed = 0;       // distinct producer lanes in last flush
        std::uint64_t slabPoolHits = 0;    // generational slab reuse hits
        std::uint64_t slabPoolMisses = 0;  // slab pool misses (new NUMA alloc)
        std::uint64_t flushCycles = 0;
        std::uint64_t rotationNs = 0;
        std::uint64_t replacementBuildNs = 0;
        std::uint64_t stateCloseNs = 0;
        std::uint64_t activePublishNs = 0;
        std::uint64_t quiescenceNs = 0;
        std::uint64_t quiescenceSpinRounds = 0;
        std::uint64_t serializeStartDelayNs = 0;
        std::uint64_t serializeEnqueueNs = 0;
        std::uint64_t rotationInFlightNs = 0;
        std::uint64_t serializeInFlightNs = 0;
        std::uint64_t writerReleaseNs = 0;
        std::uint64_t serializeBackgroundNs = 0;
        std::uint64_t cnInstallStartDelayNs = 0;
        std::uint64_t serializePass1Ns = 0;
        std::uint64_t serializePass2Ns = 0;
        std::uint64_t serializeTasks = 0;  // old-compatible grouped collect tasks
        std::uint64_t serializeSegments = 0;
        std::uint64_t segmentAllocationNs = 0;
        std::uint64_t segmentPayloadTouchedPages = 0;
        std::uint64_t segmentReservedEntries = 0;
        std::uint64_t segmentUsedEntries = 0;
        std::uint64_t serializeTaskMaxNs = 0;
        std::uint64_t serializeWallNs = 0;
        std::uint64_t serializeEnqueueLagNs = 0;
        std::uint64_t batchBuildNs = 0;
        std::uint64_t enqueueNs = 0;
        std::uint64_t drainAckNs = 0;
        std::uint64_t drainResolutionWaitNs = 0;
        std::uint64_t ackGraceNs = 0;
        std::uint64_t drainInCycleNs = 0;
        std::uint64_t drainFinalNs = 0;
        std::uint64_t ackGraceSpinNs = 0;
        std::uint64_t ackSkeletonRetireNs = 0;
        std::uint64_t ackOwnerResetNs = 0;
        std::uint64_t putTotalNs = 0;       // sampled full put() duration, extrapolated
        std::uint64_t rawArtNs = 0;         // sampled CacheTable::tree_.insert duration, extrapolated
        std::uint64_t putTimingSamples = 0;
        std::uint64_t replacementTaskCount = 0;
        std::uint64_t replacementTasksCompleted = 0;
        std::uint64_t replacementTasksFailed = 0;
        std::uint64_t replacementMaxTaskNs = 0;
        std::uint64_t replacementHelperThreads = 0;
        std::uint64_t wrongGenerationWrites = 0;
        std::uint64_t arenaPoolReuse = 0;    // checkout reused a pooled arena
        std::uint64_t arenaPoolFills = 0;    // checkout created a slot arena
        std::uint64_t arenaPoolMisses = 0;   // pool empty: owned-arena fallback
        std::uint64_t skelPoolHits = 0;      // skeleton tryAcquire succeeded
        std::uint64_t skelPoolMisses = 0;    // skeleton tryAcquire came up empty
        std::uint64_t prewarmSkeletonSkips = 0;  // prewarm skipped on a miss
    };
    FlushStats flushStats() const noexcept;

    // Returns the aggregate put-protocol counters. Call only after all
    // WorkerContext-owning workload threads have joined.
    WorkingNodePutProtocolStats putProtocolStats() const noexcept;
    void resetPutProtocolStats() noexcept;

    static void resetPutTimingStats() noexcept;

    // Production three-source read, fixed recency active -> frozen ->
    // BaseLane. The readiness acquire and the routed CN pointer resolution
    // happen BEFORE any active/frozen probe: an unconfigured registry is
    // std::logic_error even for a key that would hit active or frozen, and a
    // configured registry missing the routed slot is std::logic_error as
    // well (never a silent miss). std::invalid_argument: a negative key or a
    // key routing to a different WorkingNode. A hit returns the stored value
    // verbatim (0, bit-63-set and UINT64_MAX included); a full miss is
    // std::nullopt. Hot path: no heap allocation, no registry mutex, no
    // shared/weak ownership, no per-op clock.
    std::optional<Value> lookupDirect(Key key, WorkerContext& worker) const;

    // Plain ordered loop over caller-owned spans: results[i] receives
    // lookupDirect(keys[i]). The readiness acquire gate runs once up front
    // (before the length check); a length mismatch is std::invalid_argument.
    // Performs no heap allocation.
    void lookupDirectBatch(std::span<const Key> keys,
                           std::span<std::optional<Value>> results,
                           WorkerContext& worker) const;

    WorkingNodeStats stats() const noexcept;
    RotationPhaseTimings lastRotationTimings() const;
    WorkingNodeId node() const noexcept { return config_.node; }
    const WorkingNodeConfig& config() const noexcept { return config_; }
    const ShardMap& shardMap() const noexcept { return shardMap_; }

    // Diagnostics (tests/benchmarks). The returned pointers are stable under
    // the caller's own synchronization (benchmarks read them after joins).
    const CacheTable* activeForTesting() const noexcept {
        return active_.load(std::memory_order_acquire);
    }
    const CacheTable* frozenForTesting() const noexcept {
        return frozen_.load(std::memory_order_acquire);
    }
    std::uint64_t skeletonPoolBytesForTesting() const noexcept {
        return skeletonPool_.allocatedBytes();
    }
    // Overrides the arena size of the NEXT constructed generation. Tests use
    // it to force real replacement-construction failures.
    void setNextGenerationArenaBytesForTesting(std::size_t bytes) noexcept {
        nextArenaBytes_.store(bytes, std::memory_order_relaxed);
    }
    // Claims at most one published frozen-generation serialize task. This is
    // called after a successful put has left the mutation guard. The method
    // is intentionally harmless when no serialize phase is published.
    bool tryClaimFlushTask() noexcept;
#if CHAT_RUNTIME_TESTING
    void setReplacementTaskHookForTesting(
        void (*hook)(void* context, std::size_t task), void* context) noexcept {
        replacementTaskHook_ = hook;
        replacementTaskHookContext_ = context;
    }
    // Called at the serialize entry point after the frozen lease has been
    // acquired. Test code uses this to prove that serialization never starts
    // before the old generation is Frozen.
    void setSerializeStartHookForTesting(
        void (*hook)(void* context, GenerationId, const CacheTable*),
        void* context) noexcept {
        serializeStartHook_ = hook;
        serializeStartHookContext_ = context;
    }
    // Called after a serialize anchor has been claimed but before its frozen
    // subtree is visited. Tests use this to hold one claimed task while other
    // writers exercise the phase hand-off and backpressure paths.
    void setSerializeTaskHookForTesting(
        void (*hook)(void* context, GenerationId, std::size_t),
        void* context) noexcept {
        serializeTaskHook_ = hook;
        serializeTaskHookContext_ = context;
    }
#endif
    // Pins the currently published frozen table in the worker's reader slot
    // through the exact lookupLocal path; false when no frozen table exists.
    // Used to verify the acknowledgement reader grace period without sleeps.
    bool testingPinFrozenReader(std::uint32_t worker) noexcept;
    void testingUnpinReader(std::uint32_t worker) noexcept { unpinTable(worker); }
    // Number of outstanding frozen-generation leases.
    std::uint64_t frozenLeaseCountForTesting() const noexcept {
        return frozenLeaseCount_.load(std::memory_order_acquire);
    }

private:
    // Top-level (non-nested) class, so it needs explicit friendship to
    // decrement the lease counter from its destructor.
    friend class FrozenGenerationLease;

    struct alignas(64) ReaderSlot {
        std::atomic<const CacheTable*> pinned{nullptr};
    };
    static_assert(sizeof(ReaderSlot) == 64, "reader slots must not share cache lines");

    struct alignas(64) RetrySlot {
        std::atomic<std::uint64_t> count{0};
    };

    struct alignas(64) PutProtocolSlot {
        WorkingNodePutProtocolStats stats{};
    };

    // One preallocated report slot per potentially required cooperative node
    // (sized to the shard count once by the constructor; every CN owns at
    // least one routed shard, so the required set can never exceed it).
    struct CooperativeReportSlot {
        CooperativeNodeId cn{};
        GenerationId generation{};
        bool required{};
        bool reported{};
        // DrainStatus is an opaque declaration in this header; the cpp
        // resets every slot to DrainStatus::Failed in beginCooperativeCompletion.
        DrainStatus status{};
    };

    struct CooperativeCompletionState {
        GenerationId generation{};
        std::size_t requiredCount{};
        std::size_t reportedCount{};
        bool failed{};
        bool ackAttempted{};
        bool acknowledged{};
        std::array<char, 256> firstError{};
    };

    // Copies the failure text into the fixed firstError buffer (truncated,
    // NUL-terminated, no allocation). Call only under completionMutex_.
    void retainCompletionErrorLocked(std::string_view error) noexcept;

    CacheTableConfig makeTableConfig(GenerationId generation) const;
    void checkContext(const WorkerContext& ctx) const;
    void validateDelegatedReadAdmission() const;
    std::optional<Value> lookupDelegatedLocalReady(
        Key key, WorkerContext& worker) const;
    // Batch local-probe API for the delegated-read hot path: the frozen
    // generation is held by a FrozenGenerationLease for the whole slot fill
    // (one mutex-protected lease acquisition instead of per-key transient
    // pin/unpin pairs, which were ~25ns of the ~80ns/key probe cost). The
    // reader slot stays dedicated to the active-probe pin cache. Exact
    // hit/miss semantics are preserved by the slot-end change-check +
    // re-probe slow path. probeActiveLocalReady keeps the
    // domain/ownership checks but skips the frozen part.
    std::optional<Value> probeActiveLocalReady(Key key,
                                               WorkerContext& worker) const;
    const CacheTable* frozenNowForBatch() const noexcept {
        return frozen_.load(std::memory_order_seq_cst);
    }
    // Filter + descent against an ALREADY batch-pinned frozen table.
    std::optional<Value> probeFrozenPinned(const CacheTable* table,
                                           Key key) const noexcept;

    template <bool TrackProtocol>
    PutStatus putImpl(Key key, Value payloadTid, WorkerContext& ctx);

    // Ensures `candidate` (loaded from active_/frozen_ by the caller) is
    // pinned in the worker's reader slot. Fast path: the context already
    // pins exactly this table, so nothing is republished. Slow path: the pin
    // is switched with one seq_cst store (atomic T0 -> T1 handover for the
    // acknowledgement scan) and the publication is revalidated. Returns false
    // when the table was concurrently retired (caller must reload and retry).
    template <bool TrackProtocol>
    bool ensurePinned(WorkerContext& ctx, const CacheTable* candidate) const noexcept;
    // Slow-path pin implementation shared by ensurePinned and test hooks.
    const CacheTable* pinTable(std::uint32_t worker, const CacheTable* candidate) const noexcept;
    void unpinTable(std::uint32_t worker) const noexcept;
    // Probes the active source with the cached pin.
    std::optional<Value> probePublished(const std::atomic<CacheTable*>& source, Key key,
                                        WorkerContext& ctx) const noexcept;
    // Probes the frozen source with a TRANSIENT pin: the context never caches
    // the frozen generation, so the acking thread's own pin can never block
    // the grace period on the table it retires.
    std::optional<Value> probeFrozenTransient(Key key, WorkerContext& ctx) const noexcept;
    // Shared leaf probe on the production B1 tree: the Task 7E-4
    // presence-aware Tree::lookupValue returns the complete stored value
    // verbatim (0, bit-63-set and UINT64_MAX included) with authoritative
    // presence in a single traversal; a miss is std::nullopt. The caller
    // holds the pin.
    static std::optional<Value> probeTree(const CacheTable* table, Key key) noexcept {
        return table->tree().lookupValue(static_cast<std::uint64_t>(key));
    }

    const ShardMap shardMap_;
    const WorkingNodeConfig config_;

    std::atomic<CacheTable*> active_{nullptr};
    std::atomic<CacheTable*> frozen_{nullptr};
    // Slow-path ownership; only touched under rotationMutex_.
    std::unique_ptr<CacheTable> activeOwner_;
    std::unique_ptr<CacheTable> frozenOwner_;
    // Lock-free shadow of frozenOwner_.get() for the scan fast path: a
    // null read means there is definitely no frozen generation to lease,
    // so acquireFrozenGeneration can skip rotationMutex_ entirely. The
    // acknowledgement slow path re-validates under the mutex.
    std::atomic<const CacheTable*> frozenForScan_{nullptr};
    mutable std::mutex rotationMutex_;  // serializes rotation and acknowledgement
    // Outstanding FrozenGenerationLease count. Incremented only under
    // rotationMutex_ (acquire), decremented lock-free by lease destructors,
    // so acknowledgeFrozen can spin on it while holding the mutex without
    // any lock-ordering hazard. Never touched by the put/lookup hot path.
    std::atomic<std::uint64_t> frozenLeaseCount_{0};
    RotationPhaseTimings lastRotationTimings_;
    GenerationId nextGenerationId_ = 1;
    std::atomic<std::size_t> nextArenaBytes_{0};

    std::unique_ptr<std::atomic<bool>[]> boundFlags_;
    mutable std::unique_ptr<ReaderSlot[]> readerSlots_;
    mutable std::unique_ptr<ReaderSlot[]> scanFrozenReaderSlots_;
    std::unique_ptr<RetrySlot[]> retrySlots_;
    mutable std::unique_ptr<PutProtocolSlot[]> putProtocolSlots_;
    // Diagnostic-only switch. It is set before workload threads start and is
    // intentionally plain: putProtocolStats/resetPutProtocolStats are not
    // concurrent with puts, matching the snapshot's join-before-read rule.
    bool putProtocolCountersEnabled_ = false;

    // Cooperative completion aggregation state (Task 7E-3). completionMutex_
    // protects ONLY this report state and is a lifecycle/report slow path:
    // the put/probe hot paths never take it, and it is never held across an
    // acknowledgeFrozen call (which takes rotationMutex_ and may wait for
    // the reader/lease grace periods).
    mutable std::mutex completionMutex_;
    std::vector<CooperativeReportSlot> completionSlots_;  // resize once in ctor
    CooperativeCompletionState completion_;

    // Task 7E-4 read registry (see configureReadRegistry). readRegistryMutex_
    // serializes the configure-once publication ONLY; the lookupDirect hot
    // path never takes it — it acquires readRegistryReady_ and then reads the
    // published immutable vector.
    mutable std::mutex readRegistryMutex_;
    std::vector<const CooperativeNode*> readRegistry_;
    std::atomic<bool> readRegistryReady_{false};

    // --- Task 8 (变更 1) write-path collaborative flush state ---
    //
    // The put() OutOfSpace trigger owns the cycle with a compare-exchange on
    // flushOwner_; the owner drains any Closed-undrained generation, rotates,
    // and publishes a collaborative single-pass segment serialize job
    // (FlushJob, defined in the cpp). Rotation waiters return to put after the
    // replacement is active; successful puts inline-claim at most one
    // published serialize task. Replacement-generation backpressure only
    // waits for the owner and never claims as a fallback.
    // The job lives in persistent storage inside the node (never freed while
    // the node exists): helpers read flushJobAtomic_/replacementJobAtomic_
    // lock-free and register in activeHelpers before touching the job, so the
    // claim path pays no mutex and no shared_ptr refcount.
    // flushPendingGeneration_ names the generation that has been serialized,
    // enqueued and closed on its routed CNs but not yet drained+acknowledged;
    // the NEXT owner (or finishPendingFlush) drains it. The hot put path
    // costs one branch on the returned PutStatus — nothing else.
    struct FlushJob;
    struct ReplacementJob;
    // memcpy-delta descriptor: the WN copies the frozen arena into its
    // NUMA-local shadow replica (discover-and-copy chunk job) and publishes
    // this descriptor once the copy drained; CN consumers then merge each
    // anchor subtree straight from the shadow.
    struct DeltaDescriptor {
        const void* sourceArenaBase = nullptr;
        const void* shadowBase = nullptr;  // WN-side replica the CN merges from
        std::size_t arenaCapacity = 0;
        std::size_t prebuildCapacity = 0;
        std::size_t workerSliceCapacity = 0;
        std::size_t prebuildUsed = 0;
        std::vector<std::size_t> workerUsed;
        std::vector<std::uint64_t> anchorOffsets;  // 32768 entries, ~0 = empty
    };
    struct FlushTarget {
        CooperativeNode* cooperativeNode = nullptr;  // non-owning
        std::vector<const void*> producerEndpoints;  // non-owning, configure-time copy
    };

    void handleOutOfSpace(GenerationId observedGeneration);
    void helpFlushAndWait(GenerationId observedGeneration);
    bool runFlushCycle(std::chrono::steady_clock::time_point accepted);
    void completeFlushCycle(
        GenerationId generation, const CacheTable* frozen,
        std::chrono::steady_clock::time_point accepted,
        std::chrono::steady_clock::time_point rotationStarted,
        std::chrono::steady_clock::time_point rotationFinished,
        RotationPhaseTimings rotation) noexcept;
    void throwIfFlushFatal() const;
    RotateStatus buildReplacementCollaboratively(FrozenGenerationView& out);
    void executeReplacementTasks(ReplacementJob& job,
                                 std::size_t budget) noexcept;
    // Starts the collaborative replacement build once the generation is
    // half full, so the flush cycle adopts a finished replacement instead
    // of building it inline on the foreground stall path.
    void prewarmReplacement() noexcept;

    // Arena pool: recycled arenas rotate through generations so retirement
    // returns the mapping for O(1) cursor-reset reuse instead of munmap
    // (~10.3 ms per generation). Three slots cover the brief coexistence
    // of frozen N, active N+1 and prebuilding N+2.
    static constexpr std::size_t kArenaPoolSize = 3;
    std::unique_ptr<NumaArena> arenaPool_[kArenaPoolSize];
    bool arenaUsed_[kArenaPoolSize] = {false, false, false};
    std::mutex arenaPoolMutex_;
    std::atomic<std::uint64_t> arenaPoolReuse_{0};
    std::atomic<std::uint64_t> arenaPoolFills_{0};
    std::atomic<std::uint64_t> arenaPoolMisses_{0};
    std::atomic<std::uint64_t> skelPoolHits_{0};
    std::atomic<std::uint64_t> skelPoolMisses_{0};
    std::atomic<std::uint64_t> prewarmSkeletonSkips_{0};
    NumaArena* checkoutArena(const CacheTableConfig& config);
    void checkinArena(NumaArena* arena) noexcept;

    // Deferred retire: acknowledgeFrozen unpublishes and queues the retired
    // table; the retire pass (pooled-skeleton maintenance + shell teardown
    // + arena checkin) runs on this worker off the foreground stall path.
    // The arena is checked in only AFTER the retire pass, because the pass
    // reads the retired tree that lives in that arena.
    std::mutex retireMutex_;
    std::condition_variable retireCv_;
    std::vector<std::unique_ptr<CacheTable>> retireQueue_;
    std::atomic<bool> retireStop_{false};
    std::thread retireThread_;
    void retireWorkerMain() noexcept;
    void startRetireWorker();
    void stopRetireWorker() noexcept;
    RotateStatus publishReplacement(CacheTable* expectedActive,
                                    std::unique_ptr<CacheTable> replacement,
                                    std::chrono::steady_clock::time_point started,
                                    const ReplacementJob* job,
                                    FrozenGenerationView& out);
    // Atomically claims the single pending generation for a drain (only one
    // thread drains each generation). Returns std::nullopt when nothing is
    // pending; on success the pending marker is cleared and the generation's
    // opened-CN set is returned with it.
    std::optional<std::pair<GenerationId, std::vector<CooperativeNodeId>>>
    tryClaimPending();
    void drainPendingGeneration(GenerationId generation,
                                std::vector<CooperativeNodeId> required);
    // Serializes the frozen table collaboratively (this thread + joining
    // writers claim tasks) and opens/enqueues/closes the routed CNs.
    void serializeAndEnqueue(GenerationId generation, const CacheTable* frozen);
    bool transportDeltaToShadow(GenerationId generation, const CacheTable* frozen);
    // Publishes the drained shadow to the routed CNs and marks the generation
    // pending; invoked by the last copy-chunk claimer.
    void publishShadowToCNs(GenerationId generation);
    DeltaDescriptor shadowDescriptors_[2];
    std::uint32_t shadowParity_ = 0;
    bool shadowFlushEnabled_ = false;
    // WN-side shadow and discover-and-copy chunk job: every writer that
    // discovers the flush (GenerationClosed retry, OutOfSpace, put absorb)
    // claims chunks until the transport drains (the serialize-claim model).
    // Double-buffered shadow replicas (indexed by generation parity via
    // shadowParity_): serializing generation N+1 proceeds while generation
    // N still merges from the other replica.
    void* shadowBase_ = nullptr;
    std::size_t shadowCapacity_ = 0;
    struct ShadowChunk {
        const char* src;
        char* dst;
        std::size_t bytes;
    };
    std::vector<ShadowChunk> shadowChunks_;
    std::atomic<std::uint32_t> shadowChunkCount_{0};
    std::atomic<std::uint32_t> shadowNextChunk_{0};
    std::atomic<std::uint32_t> shadowChunksDone_{0};
    std::atomic<bool> shadowChunkActive_{false};
    // Transport record of the in-flight generation, read by the last
    // copy-chunk claimer when it publishes the drained shadow.
    GenerationId shadowTransportGeneration_ = 0;
    std::uint64_t shadowTransportEntries_ = 0;
    DeltaDescriptor* shadowTransportDescriptor_ = nullptr;
    bool claimOneShadowChunk() noexcept;
    void drainShadowTransport() noexcept;
    FlushJob* beginFlushJob(const CacheTable* frozen);
    void runFlushPhase(FlushJob* job, int phase, std::size_t taskCount);
    bool claimOneFlushTask(FlushJob& job) noexcept;
    void finalizeCnFlush(FlushJob& job, std::size_t cnIndex,
                         std::chrono::steady_clock::time_point serializeEntered,
                         std::uint64_t& firstCnEnqueueNs);
    void executeFlushPhaseTasks(FlushJob& job) noexcept;
    void executeFlushTask(FlushJob& job, std::size_t index) noexcept;
    bool claimAndExecuteFlushTask(FlushJob& job) noexcept;
    void recordFlushFatal(std::string_view error);

    mutable std::mutex flushMutex_;       // guards flush job publication, flushOpenCNs_, flushFatalError_
    // Per-node slab pool for generational reuse (see FlushSlabPool).
    FlushSlabPool slabPool_;
    // Persistent job storage allocated once at construction (never freed
    // while the node lives): helpers read the atomic pointers lock-free and
    // register in activeHelpers before touching the job, so the claim path
    // pays no mutex and no refcount.
    std::unique_ptr<FlushJob> flushJobStorage_;
    // Persistent A/B skeleton pool (generational frontier reuse): adopted
    // by replacement CacheTables instead of rebuilding 137MB per rotation.
    chat::SkeletonPool skeletonPool_;

    // Fused ack-time retire pass for a pooled skeleton: clears every live
    // anchor slot (counting leaves per anchor for the deepening decision),
    // then delta-maintains the hot anchors' prebuilt byte-3 N256 level.
    // Must run after BaseOwned + reader/lease grace and before the retired
    // table's arena is released.
    void retirePooledSkeleton(const CacheTable *retired,
                              chat::SkeletonPool::Copy *skel) noexcept;
    std::unique_ptr<ReplacementJob> replacementJobStorage_;
    std::atomic<FlushJob*> flushJobAtomic_{nullptr};
    std::atomic<ReplacementJob*> replacementJobAtomic_{nullptr};
    std::vector<FlushTarget> flushTargets_;        // indexed by CooperativeNodeId
    std::vector<CooperativeNodeId> flushOpenCNs_;  // CNs opened for the pending gen
    bool flushTargetsConfigured_ = false;
    // Phase publication for writer self-regulation. Old-generation writers
    // wait only for rotation; a writer that fills the published replacement
    // while serialize is still active helps that job until it closes.
    std::atomic<bool> rotationInFlight_{false};
    std::atomic<bool> serializeInFlight_{false};
    std::atomic<bool> flushOwner_{false};           // single-cycle ownership CAS
    std::atomic<GenerationId> flushPendingGeneration_{0};  // Closed-undrained
    std::atomic<bool> flushFatal_{false};           // latched on a failed flush
    std::array<char, 256> flushFatalError_{};       // guarded by flushMutex_
    // Owner-written plain fields (under flushMutex_) plus concurrent counters.
    GenerationId flushLastGeneration_ = 0;
    std::uint64_t flushEntries_ = 0;
    std::uint64_t flushStables_ = 0;
    std::uint64_t flushLanesUsed_ = 0;
    std::uint64_t flushCycles_ = 0;
    std::uint64_t flushRotationNs_ = 0;
    std::uint64_t flushReplacementBuildNs_ = 0;
    std::uint64_t flushStateCloseNs_ = 0;
    std::uint64_t flushActivePublishNs_ = 0;
    std::uint64_t flushQuiescenceNs_ = 0;
    std::uint64_t flushQuiescenceSpinRounds_ = 0;
    std::uint64_t flushSerializeStartDelayNs_ = 0;
    std::uint64_t flushSerializeEnqueueNs_ = 0;
    std::uint64_t flushRotationInFlightNs_ = 0;
    std::uint64_t flushSerializeInFlightNs_ = 0;
    std::uint64_t flushWriterReleaseNs_ = 0;
    std::uint64_t flushSerializeBackgroundNs_ = 0;
    std::uint64_t flushCnInstallStartDelayNs_ = 0;
    // Shadow-mode analog of the legacy serialize-entered timestamp used for
    // the CN-install start-delay metric.
    std::uint64_t shadowSerializeEnteredNs_ = 0;
    std::uint64_t flushSerializePass1Ns_ = 0;
    std::uint64_t flushSerializePass2Ns_ = 0;
    std::uint64_t flushSerializeTasks_ = 0;
    std::uint64_t flushSerializeSegments_ = 0;
    std::uint64_t flushSegmentAllocationNs_ = 0;
    std::uint64_t flushSegmentPayloadTouchedPages_ = 0;
    std::uint64_t flushSegmentReservedEntries_ = 0;
    std::uint64_t flushSegmentUsedEntries_ = 0;
    std::uint64_t flushSerializeTaskMaxNs_ = 0;
    std::uint64_t flushSerializeWallNs_ = 0;
    std::uint64_t flushSerializeEnqueueLagNs_ = 0;
    std::uint64_t flushBatchBuildNs_ = 0;
    std::uint64_t flushEnqueueNs_ = 0;
    std::uint64_t flushDrainAckNs_ = 0;
    // drainAck decomposition: merge-wait (CN shadow-drain resolution) vs
    // ack grace (acknowledgeFrozen reader/lease grace + retire).
    std::uint64_t flushDrainResolutionWaitNs_ = 0;
    std::uint64_t flushAckGraceNs_ = 0;
    std::uint64_t flushDrainInCycleNs_ = 0;
    std::uint64_t flushDrainFinalNs_ = 0;
    std::uint64_t flushAckGraceSpinNs_ = 0;
    std::uint64_t flushAckSkeletonRetireNs_ = 0;
    std::uint64_t flushAckOwnerResetNs_ = 0;
    std::uint64_t flushReplacementTaskCount_ = 0;
    std::uint64_t flushReplacementTasksCompleted_ = 0;
    std::uint64_t flushReplacementTasksFailed_ = 0;
    std::uint64_t flushReplacementMaxTaskNs_ = 0;
    std::uint64_t flushReplacementHelperThreads_ = 0;
    mutable std::atomic<std::uint64_t> flushTasksClaimed_{0};
    mutable std::atomic<std::uint64_t> flushTasksCompleted_{0};
    mutable std::atomic<std::uint64_t> flushInlineClaims_{0};
    mutable std::atomic<std::uint64_t> flushInlineClaimTasks_{0};
    mutable std::atomic<std::uint64_t> flushInlineClaimNs_{0};
    std::atomic<std::uint64_t> wrongGenerationWrites_{0};
    // One atomic prediction per global two-byte anchor (high * 256 + second).
    // A job copies it before helpers begin, then helpers use only that immutable
    // copy while publishing a next-cycle hint with a CAS update.
    std::array<std::atomic<std::uint32_t>, 128 * 256> flushAnchorCapacityHints_;

    std::atomic<bool> replacementBuildInProgress_{false};
    // Once-per-generation prewarm guard: the generation this prewarm job
    // was built for. Without it, repeated 50% sampling triggers reset the
    // shared job storage mid-build/mid-adoption (the 2026-10-19 key-loss).
    std::atomic<GenerationId> prewarmedFor_{0};
#if CHAT_RUNTIME_TESTING
    void (*replacementTaskHook_)(void*, std::size_t) = nullptr;
    void* replacementTaskHookContext_ = nullptr;
    void (*serializeStartHook_)(void*, GenerationId, const CacheTable*) = nullptr;
    void* serializeStartHookContext_ = nullptr;
    void (*serializeTaskHook_)(void*, GenerationId, std::size_t) = nullptr;
    void* serializeTaskHookContext_ = nullptr;
#endif

};

}  // namespace chat

#endif  // CHAT_WORKING_NODE_HPP
