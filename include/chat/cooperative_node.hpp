#ifndef CHAT_COOPERATIVE_NODE_HPP
#define CHAT_COOPERATIVE_NODE_HPP

// Task 7E topology revision: CooperativeNode is the framework-lifetime
// persistent install service for exactly one CN-NUMA Base shard. It owns one
// BaseLane/Base tree and cooperativeThreadCount fixed transport lanes. Each
// lane is one producer endpoint + one bounded SPSC ring + one persistent CN
// consumer/worker; all consumers install concurrently into the shared tree.
//
//   start()  -> [openGeneration -> enqueueInstall* -> closeGeneration ->
//                drainGeneration]*  -> stop() -> join()
//
// Scope and shape (2026-08-12 revision):
//   - Persistence: the CooperativeNode, its single BaseLane, the bounded
//     transport rings and consumer threads are created exactly once (ring/lane/
//     bookkeeping storage in the constructor, threads in start()) and are
//     NEVER rebuilt, reallocated or respawned across generations. At most
//     one generation is Open/Closed/Draining at any time; generations reuse
//     the persistent service in sequence and never overlap.
//   - The constructor requires exactly one ShardPlacement naming this CN,
//     builds its prebuilt BaseLane, and creates one transport lane per CN
//     thread. Exact Stable capacity and all generation bookkeeping are
//     allocated once. Per-generation paths do not allocate.
//   - Optional production CPU mapping contains one distinct, NUMA-local CPU
//     per CN worker. start() returns only after every consumer has pinned and
//     observed that CPU; any failure stops and joins all consumers first.
//   - start() spawns the consumer threads BEFORE any generation can open,
//     so no accepted task can outrun its consumer. It does not open
//     generation admission by itself.
//   - openGeneration(generation, expected) is the per-generation admission
//     gate: it validates the expected Stable descriptor set (matching
//     generation, owned (shard, anchor), no duplicates, within the
//     precomputed capacity), tags the fixed slots with the generation id,
//     snapshots the cumulative per-lane ring counters and only then
//     publishes Open. An invalid descriptor set throws
//     std::invalid_argument and publishes nothing (the service stays
//     StartedIdle and the failed attempt leaves no partial tags); a call
//     outside StartedIdle throws std::logic_error.
//   - enqueueInstall routes by plain value comparison in a fixed gate
//     order: service Open/admission, cooperative node, owned shard, exact
//     open-generation match, bounded ring. Every rejection leaves the
//     caller's task untouched (not moved); only Accepted consumes it. Deep
//     validation (task metadata vs batch/stable descriptors, content
//     shape) is the consumer-side BaseLane contract, not the transport's.
//   - The generation close is a CN-level admission barrier only:
//     closeGeneration flips the admission flag; it deliberately does NOT
//     touch the rings. The driver contract is a per-generation
//     enqueue-complete barrier, not thread joins: every producer of the
//     generation must have passed the generation's enqueue-complete barrier
//     before closeGeneration (proving no thread is mid-enqueueInstall for
//     this generation). This is required because enqueueInstall checks
//     admission, then tryEnqueue; a ring-full task retries with
//     RejectedQueueFull, and that retry racing a close would leave the
//     open-time expected Stable set unsatisfiable and fail the whole drain.
//     Framework-lifetime WN writers (never joined) are the producers under
//     this contract.
//   - Consumers install only through their own BaseLane via
//     BacktrackingInstaller (default config). A Stable/task is marked
//     complete only AFTER the install result commits (ring.markCompleted);
//     a dequeue (pop) is never treated as completion. Completion
//     bookkeeping is a bounded dense-index slot lookup plus a generation
//     tag store. An install rejection (std::exception from the lane's
//     two-phase validation) is recorded into one of 64 fixed 256-byte
//     failure records (length-capped copy, no allocation) and counted as
//     failed; the task is resolved but NOT completed, and the lane is left
//     unchanged. A consumer never exits while the framework runs: a
//     momentarily empty ring, a drained generation or a not-yet-opened
//     next generation all keep it spinning (_mm_pause style; no
//     condition variable). Only stop() lets it exit once every accepted
//     task of its ring is resolved, and only then does stop() perform the
//     rings' one-way shutdown admission close (the rings are never closed
//     per generation).
//   - drainGeneration(generation) requires Closed, moves to Draining and
//     waits for the COMPLETION condition — per transport lane, the accepted
//     delta equals the completed + failed deltas since the openGeneration
//     snapshot (unsigned subtraction on cumulative counters; wraparound is
//     benign) — never for ring emptiness. It then evaluates the generation
//     completion gate (zero failures AND the completed Stable tag set equal
//     to the expected set) and returns an immutable DrainResult carrying
//     the framework-stable identity (source = this, working/cooperative
//     node ids, generation) and the per-generation deltas. It NEVER calls
//     WorkingNode::acknowledgeFrozen: acknowledgement is owned by the
//     WorkingNode-side aggregation (Task 7E-3
//     beginCooperativeCompletion/reportCooperativeCompletion consumes this
//     report), and a failed generation is never acknowledged. The result is kept in the generation result slot and
//     the service returns to StartedIdle; draining the same generation
//     again, or an older/future generation, throws std::logic_error.
//   - stop() + join() happen exactly once at framework shutdown. After
//     stop() every entry point fails closed: start/openGeneration/
//     closeGeneration/drainGeneration throw std::logic_error and
//     enqueueInstall rejects with RejectedAdmissionClosed. The destructor
//     backstops with stop()+join() so threads never leak.
//
// Threading contract:
//   - Lifecycle methods (start/openGeneration/closeGeneration/
//     drainGeneration/stop/join) are called by a single driver thread;
//     drainGeneration may be a different thread than the producers but only
//     one drain runs at a time.
//   - Each ProducerEndpoint is used by exactly one producer thread at a time;
//     different endpoints may enqueue concurrently through separate rings.
//   - accepted()/completed()/failed() are cumulative for the framework
//     lifetime and may be read from any thread; per-generation deltas are
//     derived from snapshots at openGeneration/drainGeneration time.
//   - The ShardMap and the working node must outlive the service.
//
// The hot handoff path keeps the Task-1 queue contract: fixed capacity, no
// allocation, no spinning inside the ring, and no payload owner tokens, TID
// transport, checksums or validation beyond the routing value comparisons
// above.

#include "chat/backtracking_installer.hpp"
#include "chat/base_lane.hpp"
#include "chat/delegated_reader.hpp"
#include "chat/install_task.hpp"
#include "chat/spsc_ring.hpp"
#include "chat/stable.hpp"
#include "chat/topology.hpp"
#include "chat/working_node.hpp"
#include "artpool_olc/ScanReader.h"

#include <array>
#include <atomic>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace chat {

// enqueueInstall outcome. Every Rejected* status leaves the caller's task
// untouched (not moved); only Accepted consumes it.
enum class EnqueueResult : std::uint8_t {
    Accepted,
    RejectedAdmissionClosed,        // the service is not in Open, or the generation is closed
    RejectedWrongCooperativeNode,   // task.cooperative_node != this node
    RejectedWrongShard,             // task.shard is not owned by this node
    RejectedWrongGeneration,        // task.generation != the open generation
    RejectedQueueFull,              // this endpoint's bounded transport ring is full
};

enum class DrainStatus : std::uint8_t {
    Completed,  // every accepted task resolved and every expected Stable completed
    Failed,     // inspect DrainResult::firstError / failures()
};

// The persistent service state machine (driver-thread transitions;
// published for the enqueue gate and diagnostics):
//   Constructed -> StartedIdle -> Open -> Closed -> Draining -> StartedIdle
//   -> ... -> Stopped -> Joined. stop() may leave any state for Stopped.
enum class CooperativeServiceState : std::uint8_t {
    Constructed,
    StartedIdle,
    Open,
    Closed,
    Draining,
    Stopped,
    Joined,
};

// One per-lane snapshot of the cumulative ring counters, captured at
// openGeneration (opening) and at drain resolution (closing); the
// per-generation deltas are their unsigned differences.
struct LaneCounterSnapshot {
    std::uint64_t accepted{};
    std::uint64_t completed{};
    std::uint64_t failed{};
};

class CooperativeNode;

// The immutable per-generation drain report. Identity fields are the
// framework-stable non-owning source address plus the routing ids; the
// counters are this generation's deltas (never cumulative across
// generations). There is deliberately NO acknowledgement field: the CN
// never acknowledges; the WorkingNode-side aggregation consumes this
// report (Task 7E-3 WorkingNode::reportCooperativeCompletion).
struct DrainResult {
    DrainStatus status{DrainStatus::Failed};
    const CooperativeNode* source{};  // framework-stable non-owning identity
    WorkingNodeId workingNode{};
    CooperativeNodeId cooperativeNode{};
    GenerationId generation{};
    std::uint64_t accepted{};
    std::uint64_t completed{};
    std::uint64_t failed{};
    std::uint64_t stablesExpected{};
    std::uint64_t stablesCompleted{};
    // Drain entry -> every accepted task of the generation resolved
    // (steady_clock; 0 when installs already finished — installs overlap
    // the handoff).
    std::uint64_t resolutionWaitNs{};
    std::string firstError;  // first failure detail; empty on success
};

// One rejected install, preserved for post-drain diagnosis (a copy of the
// bounded fixed record; see the cpp). The full task metadata plus the
// lane's validation error.
struct InstallFailure {
    GenerationId generation = 0;
    ShardId shard{};
    CooperativeNodeId cooperative_node{};
    ArtAnchor anchor{};
    std::uint32_t stable_index = 0;
    std::uint64_t sequence = 0;
    std::uint64_t epoch = 0;
    std::string error;
};

// Startup-time placement evidence for one persistent CN consumer. A
// requested value of -1 denotes the explicit unit-test/development mode in
// which this CooperativeNode does not pin its consumer threads. Production
// configurations provide one non-negative requested CPU per CN worker;
// start() then guarantees requested == observed before it returns.
struct ConsumerCpuPlacement {
    std::uint32_t worker{};
    int requested = -1;
    int observed = -1;
};

struct CooperativeNodeConfig {
    CooperativeNodeId node;
    // Per-transport-lane ring capacity, a non-zero power of two (the SpscRing
    // contract); storage is allocated once by the constructor.
    std::size_t ringCapacity = 1024;
    // Capacity of each CN worker's NUMA-local Base arena slice.
    std::size_t baseWorkerArenaBytes = BaseLane::kDefaultWorkerArenaBytes;
    // Fixed physical CPU for each transport-lane consumer, indexed by CN
    // worker. Empty explicitly disables pinning (unit tests/development).
    // A non-empty production mapping must contain exactly one distinct,
    // non-negative CPU per cooperative thread. start() fails closed if any
    // consumer cannot pin itself and observe the requested CPU.
    std::vector<int> consumerPhysicalCpus;
    // Mailbox capacity cap per transport lane (the readSlots array holds up
    // to kReadSlotsPerLane=4; this knob limits how many may actually be
    // bound). Default 2 preserves the measured per-CN bank mapping.
    std::size_t maxReadSlotsPerLane = 2;
};

class CooperativeNode {
public:
    // Move-only producer identity for one fixed SPSC transport lane. It is
    // bound once during framework construction and reused across generations.
    class ProducerEndpoint {
    public:
        ProducerEndpoint(const ProducerEndpoint&) = delete;
        ProducerEndpoint& operator=(const ProducerEndpoint&) = delete;
        ProducerEndpoint(ProducerEndpoint&& other) noexcept;
        ProducerEndpoint& operator=(ProducerEndpoint&& other) noexcept;

        EnqueueResult enqueueInstall(InstallTask&& task) noexcept;
        std::size_t transportLane() const noexcept { return transportLane_; }

    private:
        friend class CooperativeNode;
        ProducerEndpoint(CooperativeNode* owner, std::size_t transportLane) noexcept
            : owner_(owner), transportLane_(transportLane) {}
        CooperativeNode* owner_ = nullptr;
        std::size_t transportLane_ = 0;
    };

    // Builds exactly one BaseLane for config.node's CN-NUMA Base shard and
    // one transport lane per configured CN thread. Throws
    // std::invalid_argument when the capacity is not a non-zero power of
    // two, when the node owns no shard, or when an owned shard belongs to a
    // working node other than ackTarget.node() (a single service routes its
    // drain reports to exactly one WN's generations).
    CooperativeNode(const ShardMap& shardMap, CooperativeNodeConfig config,
                    WorkingNode& ackTarget);
    CooperativeNode(const CooperativeNode&) = delete;
    CooperativeNode& operator=(const CooperativeNode&) = delete;
    // Backstop: stop() + join() if the driver did not. Never throws.
    ~CooperativeNode();

    // Binds the next unbound fixed producer->consumer transport lane.
    // Framework construction calls this once per producer before start().
    // Throws std::logic_error after start or when every lane is already
    // bound. The returned move-only endpoint is the sole producer identity.
    ProducerEndpoint bindProducer();

    // Startup-only binding of one fixed read mailbox to the next existing
    // transport consumer. This never creates a thread and is independent of
    // the install SPSC rings.
    void bindReadSlot(DelegatedReadSlot& slot);
    void bindScanSlot(ScanDelegateSlot& slot);
    std::size_t availableScanSlotBindings() const noexcept {
        return transportLanes_.size() * kScanSlotsPerWorker -
               boundScanSlotCount_;
    }
    std::size_t availableReadSlotBindings() const noexcept;

    // Configure-once immutable directory used by delegated-read consumers.
    // A batch may contain keys for every Base shard; routing is always via
    // ShardMap and the directory, never by a numeric shortcut.
    void configureBaseReadDirectory(
        std::span<const CooperativeNode* const> cooperativeNodes);
    bool baseReadDirectoryConfigured() const noexcept {
        return baseReadDirectoryReady_.load(std::memory_order_acquire);
    }

    // Spawns the consumer threads (before any generation can open) and moves
    // Constructed -> StartedIdle. Does NOT open generation admission.
    // Exactly once per framework lifetime: throws std::logic_error when
    // called twice or after stop().
    void start();

    // Opens one generation's admission (see the file-level comment for the
    // validation and publication order). The expected set is the Stable
    // descriptor span of this generation's batches routing to this CN.
    // std::invalid_argument: generation 0, empty/over-capacity expected set,
    // descriptor generation/shard/anchor not owned here, or a duplicate —
    // nothing is published. std::logic_error: the service is not
    // StartedIdle (not started, a generation still in flight, stopped).
    void openGeneration(GenerationId generation,
                        std::span<const Stable> expected);

    // The per-generation admission barrier: no new task of this generation
    // is admitted afterwards; already-accepted tasks remain drainable. The
    // generation's producers must have passed the per-generation
    // enqueue-complete barrier before this call (driver contract; see the
    // file-level comment — the framework-lifetime WN writers enqueue
    // cooperatively and are never joined). std::logic_error: not Open, or a
    // generation mismatch.
    void closeGeneration(GenerationId generation);

    // Waits for the completion condition, evaluates the generation
    // completion gate and returns the immutable DrainResult (never
    // acknowledges; see above). std::logic_error: not Closed, a generation
    // mismatch, or the generation was already drained.
    DrainResult drainGeneration(GenerationId generation);

    // memcpy-delta shadow path: the WorkingNode replicates the frozen
    // generation arena into its NUMA-local shadow (a discover-and-copy
    // chunk job absorbed by writers) and publishes the descriptor below
    // once the copy drains. Lane consumers claim catalog anchors and merge
    // each subtree from the shadow into the Base tree through
    // BaseLane::mergeShadowAnchor; a soft cap paces concurrent merges so
    // the bandwidth burst does not collide with the active fill.
    // ShadowRef: the published descriptor (arena layout, the base to merge
    // from, and per-anchor byte offsets into it).
    struct ShadowRef {
        const void* sourceArenaBase = nullptr;
        const void* shadowBase = nullptr;  // WN-side replica to merge from
        std::size_t arenaCapacity = 0;
        std::size_t prebuildCapacity = 0;
        std::size_t workerSliceCapacity = 0;
        std::size_t prebuildUsed = 0;
        const std::vector<std::size_t>* workerUsed = nullptr;
        const std::uint64_t* anchorOffsets = nullptr;  // 32768 entries
    };
    void setShadowForGeneration(GenerationId generation, ShadowRef ref);
    DrainResult drainShadowGeneration(GenerationId generation);

    // anchorOffsets[] entries with this tag are NOT arena offsets but the
    // raw address of a borrowed pool-skeleton subtree root (byte-3 deepened
    // level lives in the SkeletonPool, outside the arena). The CN reads the
    // root node directly; its children remain arena pointers and are
    // resolved through the replica delta. The borrowed skeleton outlives
    // the merge because the acknowledgement is drain-gated.
    static constexpr std::uint64_t kShadowAnchorRawPointer = 1ull << 63;

    // Framework shutdown: signals the consumers to exit once every accepted
    // task of their ring is resolved and performs the rings' one-way
    // shutdown admission close (the only ring close of the framework
    // lifetime). Idempotent; safe before start() (a later start() is then
    // rejected) and after join().
    void stop() noexcept;
    // Joins the consumer threads. The driver must stop() first; a join()
    // without stop() would wait for consumers that never exit. Idempotent.
    void join();

    // Read-only base lookup routed through the ShardMap to the owning
    // lane's presence-aware ART traversal; the complete stored value is
    // returned verbatim (0, bit-63-set and UINT64_MAX included). This is the
    // Task 7E-4 production direct-read Base seam. Throws
    // std::invalid_argument for a key outside the non-negative int64 domain
    // or routing to a different CooperativeNode; std::logic_error when the
    // routed shard has no BaseLane here. Hot path: one ShardMap route and one
    // direct BaseLane call — no topology scan and no transport-lane lookup.
    std::optional<Value> lookupBase(Key key) const;

    const ShardMap& shardMap() const noexcept { return *shardMap_; }

    std::uint64_t accepted() const noexcept;   // cumulative over transport rings
    std::uint64_t completed() const noexcept;  // cumulative committed installs
    std::uint64_t failed() const noexcept;     // cumulative rejected installs

    struct DelegatedReadServiceStats {
        std::uint64_t batches{};
        std::uint64_t keys{};
        std::uint64_t installQuotaServices{};
        // Mailbox segment sums (ns, all serviced mailboxes): queue/discovery
        // lag (detect - submit) and CN service (complete - detect).
        std::uint64_t qWaitNs{};
        std::uint64_t svcNs{};
        // Delegated SCAN services were previously invisible: count and ns.
        std::uint64_t scanSvcNs{};
        std::uint64_t scanSvcCount{};
        std::uint64_t scanCompleted{};
    };
    DelegatedReadServiceStats delegatedReadStats() const noexcept;
    // Cumulative wall time the transport consumers spent inside install /
    // delegated-read batch services (single-writer lanes, cold reads only).
    std::uint64_t consumerServiceNs() const noexcept;
#if CHAT_RUNTIME_TESTING
    // Test-only deterministic hold point for a read mailbox after Ready has
    // been acquired but before its Base lookup. The hook must not throw and
    // must be set before start(), mirroring setInstallHookForTesting.
    void setDelegatedReadHookForTesting(void (*hook)(void*), void* context) {
        delegatedReadHook_ = hook;
        delegatedReadHookContext_ = context;
        delegatedReadHookArmed_.store(hook != nullptr, std::memory_order_release);
    }
    // Test-only post-completion handoff. The hook runs after Complete has
    // release-published the Base results.
    void setDelegatedReadCompletionHookForTesting(
        void (*hook)(void*, const DelegatedReadSlot&), void* context) {
        delegatedReadCompletionHook_ = hook;
        delegatedReadCompletionHookContext_ = context;
        delegatedReadCompletionHookArmed_.store(hook != nullptr,
                                                 std::memory_order_release);
    }
#endif

    CooperativeNodeId node() const noexcept { return config_.node; }
    std::vector<ShardId> ownedShards() const;
    std::size_t transportLaneCount() const noexcept { return transportLanes_.size(); }
    // Copies of the retained failure records of the current/last generation
    // (bounded; see the cpp). Empty when no install was rejected.
    std::vector<InstallFailure> failures() const;
    // Diagnostics for tests/benchmarks (framework-stable addresses; read
    // under the caller's own synchronization). Never used on hot paths.
    const BaseLane* laneForTesting(ShardId shard) const noexcept;
    const SpscRing* ringStorageForTesting(std::size_t transportLane) const noexcept;
    // The consumer thread id of the transport lane, captured in start(); a
    // default id before start(). Framework-stable evidence only.
    std::thread::id consumerIdForTesting(std::size_t transportLane) const noexcept;
    // Startup-time requested/observed physical CPU evidence in worker order.
    // Explicitly pinned services can exist only when every pair is equal;
    // any startup mismatch makes start() stop/join all consumers and throw.
    std::vector<ConsumerCpuPlacement> consumerCpuPlacement() const;
    // Arms a hook invoked by each transport lane's consumer thread after
    // dequeuing a task and BEFORE installing it (a deterministic hold point:
    // the task is already popped, yet neither completed nor failed). Set before start();
    // must not be changed while consumers run (the WorkingNode admission
    // hook precedent). The hook runs on the consumer path and must never
    // throw.
    void setInstallHookForTesting(void (*hook)(void* context, const InstallTask&),
                                  void* context) {
        installHook_ = hook;
        installHookContext_ = context;
        installHookArmed_.store(hook != nullptr, std::memory_order_release);
    }

private:
    friend class WorkingNode;

    // WorkingNode::lookupDirect has already validated the key and resolved
    // this exact CooperativeNode from the shared ShardMap. Keeping the seam
    // private prevents unrelated callers from bypassing lookupBase().
    std::optional<Value> lookupBaseRouted(Key key) const;

    struct TransportLane {
        std::uint32_t worker{};
        std::unique_ptr<SpscRing> ring;
        std::atomic<std::uint64_t> failed{0};  // cumulative rejected installs
        std::thread consumer;
        std::thread::id consumerId;  // captured at start(); never respawned
        int requestedCpu = -1;
        std::atomic<int> observedCpu{-1};
        // 0 = pending, 1 = ready, 2 = placement failure. start() waits until
        // every spawned consumer has published a non-pending state.
        std::atomic<std::uint8_t> startupState{0};
        std::atomic<int> startupError{0};
        // Startup-bound mailboxes (non-owning), up to kReadSlotsPerLane per
        // lane; each stays single-producer/single-consumer, the consumer
        // alternates service between them.
        DelegatedReadSlot* readSlots[4] = {nullptr, nullptr, nullptr, nullptr};
        std::uint32_t readSlotCount = 0;
        // Scan mailboxes (non-owning), up to two per lane; each is SPSC and
        // a scan service counts as one read-batch service for arbitration.
        ScanDelegateSlot* scanSlots[8] = {nullptr, nullptr, nullptr,
                                          nullptr, nullptr, nullptr,
                                          nullptr, nullptr};
        std::uint32_t scanSlotCount = 0;
        std::uint32_t scanCursor = 0;
        // Interleaved scan execution: one resumable cursor per slot. A
        // service round advances each Running cursor by a small work
        // budget instead of draining a whole scanRange serially, so the
        // in-flight scans of the lane pipeline their memory misses.
        ARTPOOL_OLC::ScanCursor scanSteppers[8];
        std::uint32_t readCursor = 0;
#if CHAT_RUNTIME_TESTING
        std::atomic<std::uint64_t> delegatedReadBatches{0};
        std::atomic<std::uint64_t> delegatedReadKeys{0};
        std::atomic<std::uint64_t> quotaInstallServices{0};
#else
        // Single-consumer counters. Production reads them only after every
        // submitted mailbox has completed and the WN readers have joined.
        std::uint64_t delegatedReadBatches = 0;
        std::uint64_t delegatedReadKeys = 0;
        std::uint64_t quotaInstallServices = 0;
#endif
        // Busy accounting: written by the owning consumer only (cold reads).
        std::uint64_t serviceNs = 0;
        std::uint64_t dbgQWaitNs = 0;
        std::uint64_t dbgScanSvcNs = 0;
        std::uint64_t dbgScanSvcCount = 0;
        std::uint64_t dbgScanCompleted = 0;
        std::uint64_t dbgSvcNs = 0;
    };

    // Fixed generation bookkeeping (storage resized once in the
    // constructor; never on any per-generation path). Generation ids are
    // non-zero and never repeat, so a tag from an older generation is
    // self-invalidating and slots need no clearing.
    struct StableSlot {
        std::uint32_t key{};
        GenerationId expectedGeneration{};
        std::atomic<GenerationId> completedGeneration{0};

        StableSlot() = default;
        StableSlot(const StableSlot&) = delete;
        StableSlot& operator=(const StableSlot&) = delete;
        StableSlot(StableSlot&& other) noexcept
            : key(other.key),
              expectedGeneration(other.expectedGeneration),
              completedGeneration(other.completedGeneration.load(
                  std::memory_order_relaxed)) {}
        StableSlot& operator=(StableSlot&& other) noexcept {
            key = other.key;
            expectedGeneration = other.expectedGeneration;
            completedGeneration.store(other.completedGeneration.load(
                                          std::memory_order_relaxed),
                                      std::memory_order_relaxed);
            return *this;
        }
    };
    struct FailureSlot {
        GenerationId generation{};
        ShardId shard{};
        CooperativeNodeId cooperativeNode{};
        ArtAnchor anchor{};
        std::uint32_t stableIndex{};
        std::uint64_t sequence{};
        std::uint64_t epoch{};
        std::array<char, 256> error{};  // bounded, copied without allocation
    };

    void requireState(CooperativeServiceState expected, const char* what) const;
    EnqueueResult enqueueInstall(std::size_t transportLane,
                                 InstallTask&& task) noexcept;
    void consumerMain(TransportLane& lane) noexcept;
    void processInstall(TransportLane& lane, InstallTask& task) noexcept;
    void processDelegatedRead(TransportLane& lane,
                              DelegatedReadSlot& slot) noexcept;
    void processDelegatedScan(TransportLane& lane,
                              ScanDelegateSlot& slot) noexcept;
    // Atomic exactly-once completion for multiple transport consumers
    // sharing one Base shard. False denotes a duplicate completion.
    bool recordStableCompletion(const InstallTask& task) noexcept;
    // Bounded fixed 64 x 256-byte records; a claimed slot is filled
    // without allocation. Retention overflow is dropped (the exact failed
    // counters are unaffected).
    void recordFailure(TransportLane& lane, const InstallTask& task,
                       const char* error) noexcept;

    const ShardMap* shardMap_;
    CooperativeNodeConfig config_;
    WorkingNode* ackTarget_;

    ShardId shard_{};
    std::unique_ptr<BaseLane> baseLane_;
    std::vector<std::unique_ptr<TransportLane>> transportLanes_;

    // Shadow (memcpy-delta) merge state: the lane consumers themselves
    // claim catalog anchors via shadowNextAnchor_ when their ring is empty
    // (no separate pool; merge work is the consumer function).
    bool claimShadowWork(std::uint32_t worker);
    // Enabled unconditionally at start(): lane consumers also claim
    // shadow merge anchors when their ring is empty.
    std::atomic<bool> shadowModeActive_{false};
    ShadowRef shadowRef_{};
    std::atomic<GenerationId> shadowGeneration_{0};
    std::atomic<std::uint32_t> shadowNextAnchor_{0};
    std::atomic<std::uint64_t> shadowOutstanding_{0};
    std::atomic<std::uint64_t> shadowMerged_{0};
    // Per-consumer merge composition for the current shadow generation
    // (skew diagnostics; reset at setShadowForGeneration).
    static constexpr std::size_t kShadowWorkerStats = 64;
    std::array<std::atomic<std::uint64_t>, kShadowWorkerStats>
        shadowWorkerAnchors_{};
    std::array<std::atomic<std::uint64_t>, kShadowWorkerStats>
        shadowWorkerKeys_{};
    std::array<std::atomic<std::uint64_t>, kShadowWorkerStats>
        shadowWorkerNs_{};
    std::mutex shadowMutex_;
    std::condition_variable shadowCv_;
    std::mutex shadowDoneMutex_;
    std::condition_variable shadowDoneCv_;
    std::size_t boundProducerCount_ = 0;  // construction-driver only
    std::size_t boundReadSlotCount_ = 0;  // construction-driver only
    std::size_t boundScanSlotCount_ = 0;
public:
    // Two mailboxes may share one transport lane (see readSlots above).
    static constexpr std::size_t kReadSlotsPerLane = 4;
private:
    // Per-CN mailbox registration for stop() admission closing.
    std::vector<DelegatedReadSlot*> registeredReadSlots_;
    bool hasReadWork_ = false;
    BacktrackingInstaller installer_;  // default config; stateless

    // Fixed-capacity generation bookkeeping (see above; constructor-sized).
    std::size_t stableCapacity_{};
    std::vector<StableSlot> stableSlots_;
    // Dense (shard << 16 | anchor.high << 8 | anchor.second) -> slot, -1
    // for foreign/unowned keys; sized shardCount << 16 once.
    std::vector<std::int32_t> stableIndexByKey_;
    std::vector<FailureSlot> failureSlots_;       // resize(64) once
    std::size_t expectedSize_{};
    // Bounded retention claim for failureSlots_ (transport consumers may fail
    // concurrently while sharing this node's one Base shard); reset at each
    // openGeneration.
    std::atomic<std::size_t> failureSize_{0};
    std::vector<LaneCounterSnapshot> opening_;  // resize(transportLanes_.size()) once
    std::vector<LaneCounterSnapshot> closing_;  // resize(transportLanes_.size()) once

    std::atomic<GenerationId> openGeneration_{0};  // 0 = none (ids are non-zero)
    std::atomic<bool> generationAdmissionOpen_{false};
    std::atomic<CooperativeServiceState> serviceState_{
        CooperativeServiceState::Constructed};
    std::atomic<bool> stopRequested_{false};
    mutable std::mutex readDirectoryMutex_;
    std::vector<const BaseLane*> baseReadDirectory_;
    std::atomic<bool> baseReadDirectoryReady_{false};
    // The last drained generation's immutable report (generation result
    // slot). Driver-thread only.
    std::optional<DrainResult> lastResult_;

#if CHAT_RUNTIME_TESTING
    std::atomic<bool> delegatedReadHookArmed_{false};
    void (*delegatedReadHook_)(void*) = nullptr;
    void* delegatedReadHookContext_ = nullptr;
    std::atomic<bool> delegatedReadCompletionHookArmed_{false};
    void (*delegatedReadCompletionHook_)(void*, const DelegatedReadSlot&) = nullptr;
    void* delegatedReadCompletionHookContext_ = nullptr;
#endif
    std::atomic<bool> installHookArmed_{false};
    void (*installHook_)(void*, const InstallTask&) = nullptr;
    void* installHookContext_ = nullptr;
};

}  // namespace chat

#endif  // CHAT_COOPERATIVE_NODE_HPP
