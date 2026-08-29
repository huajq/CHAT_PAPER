#include <deque>
#include "chat/working_node.hpp"
#if defined(CHAT_WN_LIFECYCLE_TRACE)
#include "chat/lifecycle_trace.hpp"
#endif

#include <numa.h>
#include <sys/mman.h>
#include <emmintrin.h>

#include <numeric>
#include <vector>

#include "chat/cooperative_node.hpp"
#include "chat/install_task.hpp"

#include "flush/flush_storage.hpp"  // FlushBatchBuilder: the sole FlushBatch producer

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include <immintrin.h>

namespace {

void* allocateShadowArena(std::size_t capacity, int /*baseNumaNode*/,
                          unsigned long /*cnNodeMask*/) {
    return numa_alloc_interleaved(capacity);
}

}  // namespace

namespace chat {

namespace {

constexpr std::uint64_t kPutTimingSampleMask = 1023;
std::atomic<std::uint64_t> gPutTotalNs{0};
std::atomic<std::uint64_t> gPutTimingSamples{0};

// The collaborative serialize enumerates the frozen table's owned
// two-byte anchors exactly like the Task 7C pipeline (high 0..127 filtered by
// CacheTable::ownsHighByte, second 0..255).
constexpr std::size_t kFlushMaxHighBytes = 128;
constexpr std::size_t kFlushAnchorsPerHigh = 256;
// CHAT_OLD's parse queue has one task for 32 consecutive level-3 children.
// Keep that scheduling granularity while retaining one Stable per two-byte
// anchor in the current handoff contract.

constexpr std::size_t kFlushSegmentCapacity = 320;
constexpr std::size_t kFlushAnchorsPerTask = 1;

std::size_t nextSegmentCapacity(std::size_t capacity) noexcept {
    return capacity > std::numeric_limits<std::uint32_t>::max() / 2
               ? std::numeric_limits<std::uint32_t>::max()
               : capacity * 2;
}

std::uint32_t nextAnchorCapacityHint(std::uint32_t previous,
                                     std::uint32_t observed) noexcept {
    if (observed <= kFlushSegmentCapacity) {
        return kFlushSegmentCapacity;
    }
    // Favor the just-finished generation while retaining enough history to
    // avoid capacity thrash around a busy anchor's normal working set.
    const std::uint64_t weighted = (static_cast<std::uint64_t>(previous) +
                                    3ull * observed) / 4;
    const std::uint64_t headroom = observed / 8 + 16;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(
        std::numeric_limits<std::uint32_t>::max(),
        std::max<std::uint64_t>(kFlushSegmentCapacity, weighted + headroom)));
}

// Bounded wait for a condition; fails closed instead of hanging forever when
// the implementation is broken (the focused WN flush gate covers this path).
template <typename Fn>
void flushSpinUntil(Fn&& condition, const char* what) {
    for (std::uint64_t spin = 0; spin < 2000000000ull; ++spin) {
        if (condition()) {
            return;
        }
        _mm_pause();
    }
    throw std::logic_error(std::string("collaborative flush timed out waiting for ") + what);
}

}  // namespace

// One collaborative single-pass serialization job. The phase-state atomics follow
// the EXACT two-stage publication discipline of the retired Task 7C helper
// pool (flush_pipeline.cpp): the coordinator stores the phase metadata and
// resets finishedTasks (relaxed) BEFORE the release store that resets the
// claim index, so a late helper claim either synchronizes with the new phase
// (its claiming fetch_add is acq_rel) or observes the previous phase's
// exhausted index and is rejected by the taskCount bound without touching
// finishedTasks. The barrier counts TASKS, not workers; the job is
// shared_ptr-owned so a helper that wakes late can pin it and drop out.
struct WorkingNode::FlushJob {
    struct AnchorWork {
        ArtAnchor anchor;
        ShardId shard;
        std::size_t initialSegmentCapacity = kFlushSegmentCapacity;
    };
    struct TaskRange {
        std::size_t begin = 0;
        std::size_t end = 0;
    };

    const ARTPOOL_OLC::Tree* tree = nullptr;
    GenerationId generation = 0;
    int numaNode = -1;

    std::vector<AnchorWork> catalog;  // every owned anchor, ascending
    std::vector<TaskRange> taskRanges;  // one task per anchor
    // Per-CN progressive completion state (R2 streaming handoff): catalog
    // anchors form contiguous high-byte bands per CooperativeNode (shard
    // layout is high * cnCount / 128), so band c completes as soon as its
    // anchors are collected and can be finalized/opened/enqueued/closed
    // while later bands are still being serialized.
    struct CnFlush {
        CooperativeNodeId node;
        std::size_t catalogBegin = 0;
        std::size_t catalogEnd = 0;
        std::atomic<std::size_t> collected{0};
        std::unique_ptr<FlushBatchBuilder> builder;
        std::shared_ptr<const FlushBatch> batch;
    };
    std::deque<CnFlush> cnFlushes;       // ordered by catalog band (atomic member: no vector moves)
    std::vector<std::uint32_t> anchorCn;  // catalog index -> cnFlushes index
    // Derived by the owner after direct segment collection (non-empty anchors only).
    std::vector<std::size_t> catalogOfStable;  // stable index -> catalog index
    std::size_t stableCount = 0;

    FlushBatchBuilder* builder = nullptr;
    std::vector<std::uint32_t> segmentHeads;
    std::vector<std::uint32_t> segmentCounts;
    std::vector<std::uint8_t> collectOk;
    std::vector<std::uint32_t> anchorSegmentCounts;
    std::vector<std::uint64_t> taskNs;  // one duration per grouped task
    std::vector<std::uint32_t> taskSegmentCounts;  // aggregate per grouped task
    std::vector<std::string> taskErrors;
    // Published phase state (see the struct comment for the ordering).
    std::atomic<int> activePhase{0};  // 3 = direct segment collection
    std::atomic<std::size_t> taskCount{0};
    std::atomic<std::size_t> nextTask{0};
    std::atomic<std::size_t> finishedTasks{0};
    // The finished-task count does not prove that a helper has left its
    // claimed task. Close the phase and wait for all active helpers before
    // finalizing the segment metadata.
    std::atomic<std::size_t> activeHelpers{0};
    std::atomic<bool> phaseClosing{true};
    // Steady-clock timestamps are stored as nanoseconds since epoch. They are
    // diagnostics only; the phase/barrier atomics remain the correctness
    // protocol.
    std::atomic<std::uint64_t> firstTaskClaimNs{0};
    std::atomic<std::uint64_t> lastTaskCompletionNs{0};
};

struct WorkingNode::ReplacementJob {
    std::unique_ptr<CacheTable> replacement;
    CacheTable* expectedActive = nullptr;
    std::size_t taskCount = 0;
    std::atomic<std::size_t> nextTask{0};
    std::atomic<std::size_t> completedTasks{0};
    std::atomic<std::size_t> activeHelpers{0};
    std::atomic<std::size_t> peakHelpers{0};
    std::atomic<std::uint64_t> maxTaskNs{0};
    std::atomic<std::uint64_t> failedTasks{0};
    std::atomic<bool> failed{false};
    std::chrono::steady_clock::time_point startedAt{};
};

struct SegmentCollectContext {
    FlushBatchBuilder* builder = nullptr;
    std::uint32_t head = Stable::kInvalidSegment;
    std::uint32_t tail = Stable::kInvalidSegment;
    std::uint32_t current = Stable::kInvalidSegment;
    // Copied from the job catalog before helpers start. Each later segment
    // doubles this value, preserving the direct-segment growth contract.
    std::size_t nextCapacity = kFlushSegmentCapacity;
    std::size_t entries = 0;
    std::uint32_t segmentCount = 0;
};

bool provideMaterializedSegment(std::size_t minimumCapacity,
                                std::span<MaterializedEntry>& output,
                                void* opaque) {
    auto* context = static_cast<SegmentCollectContext*>(opaque);
    const std::size_t capacity = std::max(minimumCapacity, context->nextCapacity);
    const auto allocation = context->builder->allocateMaterializedSegment(capacity);
    context->current = allocation.index;
    output = allocation.entries;
    context->nextCapacity = nextSegmentCapacity(capacity);
    ++context->segmentCount;
    return true;
}

void commitMaterializedSegment(std::span<MaterializedEntry> entries, std::size_t initialized,
                               void* opaque) {
    auto* context = static_cast<SegmentCollectContext*>(opaque);
    if (initialized == 0) return;
    (void)entries;
    context->builder->commitMaterializedSegment(context->current, initialized);
    if (context->head == Stable::kInvalidSegment) {
        context->head = context->current;
    } else {
        context->builder->linkMaterializedSegments(context->tail, context->current);
    }
    context->tail = context->current;
    context->entries += initialized;
}

WorkingNode::WorkerContext::WorkerContext(WorkingNode* node, std::uint32_t worker) noexcept
    : node_(node), worker_(worker), owner_(std::this_thread::get_id()) {}

WorkingNode::WorkerContext::WorkerContext(WorkerContext&& other) noexcept
    : node_(std::exchange(other.node_, nullptr)),
      worker_(other.worker_),
      owner_(other.owner_),
      pinned_(std::exchange(other.pinned_, nullptr)),
      boundTable_(std::exchange(other.boundTable_, nullptr)),
      timingSequence_(other.timingSequence_) {}

WorkingNode::WorkerContext& WorkingNode::WorkerContext::operator=(
    WorkerContext&& other) noexcept {
    if (this != &other) {
        release();
        node_ = std::exchange(other.node_, nullptr);
        worker_ = other.worker_;
        owner_ = other.owner_;
        pinned_ = std::exchange(other.pinned_, nullptr);
        boundTable_ = std::exchange(other.boundTable_, nullptr);
        timingSequence_ = other.timingSequence_;
    }
    return *this;
}

WorkingNode::WorkerContext::~WorkerContext() {
    release();
}

void WorkingNode::WorkerContext::release() noexcept {
    if (node_ != nullptr) {
        if (pinned_ != nullptr) {
            node_->readerSlots_[worker_].pinned.store(nullptr, std::memory_order_release);
            pinned_ = nullptr;
        }
        // A context may outlive the generation it last used. Clear the
        // thread-local arena binding before the table can be reclaimed.
        NodeAllocator::unbindCurrent();
        boundTable_ = nullptr;
        node_->boundFlags_[worker_].store(false, std::memory_order_release);
        node_ = nullptr;
    }
}

FrozenGenerationLease::FrozenGenerationLease(FrozenGenerationLease&& other) noexcept
    : node_(std::exchange(other.node_, nullptr)),
      generation_(std::exchange(other.generation_, 0)),
      table_(std::exchange(other.table_, nullptr)) {}

FrozenGenerationLease& FrozenGenerationLease::operator=(
    FrozenGenerationLease&& other) noexcept {
    if (this != &other) {
        release();
        node_ = std::exchange(other.node_, nullptr);
        generation_ = std::exchange(other.generation_, 0);
        table_ = std::exchange(other.table_, nullptr);
    }
    return *this;
}

FrozenGenerationLease::~FrozenGenerationLease() {
    release();
}

// Release-only path: the atomic decrement IS the notification for the
// acknowledgeFrozen lease spin. rotationMutex_ is deliberately never taken
// here — the acking thread holds it while waiting for this decrement, so
// taking it would self-deadlock.
void FrozenGenerationLease::release() noexcept {
    WorkingNode* node = node_;
    if (node == nullptr) {
        return;
    }
    node_ = nullptr;
    generation_ = 0;
    table_ = nullptr;
    // acq_rel chains with the other lease-count RMWs and the ack's acquire
    // spin: every holder's table accesses happen-before the destroy.
    node->frozenLeaseCount_.fetch_sub(1, std::memory_order_acq_rel);
}

const CacheTable& FrozenGenerationLease::table() const {
    if (node_ == nullptr) {
        throw std::logic_error("FrozenGenerationLease::table() on an empty lease");
    }
    return *table_;
}

WorkingNode::WorkingNode(const ShardMap& shardMap, WorkingNodeConfig config)
    : shardMap_(shardMap), config_(config), nextArenaBytes_(config.arenaBytes) {
    if (config_.workerCount == 0) {
        throw std::invalid_argument("WorkingNode requires a non-zero worker count");
    }
    boundFlags_ = std::make_unique<std::atomic<bool>[]>(config_.workerCount);
    readerSlots_ = std::make_unique<ReaderSlot[]>(config_.workerCount);
    scanFrozenReaderSlots_ = std::make_unique<ReaderSlot[]>(config_.workerCount);
    retrySlots_ = std::make_unique<RetrySlot[]>(config_.workerCount);
    putProtocolSlots_ = std::make_unique<PutProtocolSlot[]>(config_.workerCount);
    for (auto& hint : flushAnchorCapacityHints_) {
        hint.store(kFlushSegmentCapacity, std::memory_order_relaxed);
    }
    // Fixed completion-aggregation storage, allocated once: every required
    // cooperative node owns at least one routed shard, so the required set
    // of any frozen generation fits in shardCount() slots.
    completionSlots_.resize(shardMap_.shardCount());
    flushJobStorage_ = std::make_unique<FlushJob>();
    replacementJobStorage_ = std::make_unique<ReplacementJob>();
    // Eagerly build the persistent skeleton copies once (one-time cost);
    // every later rotation adopts a clean copy instead of rebuilding.
    if (config_.skeletonPoolCopies > 0) {
        std::uint64_t ownedBranches[2];
        (void)CacheTable::computeOwnedHighBytes(
            makeTableConfig(nextGenerationId_), ownedBranches);
        skeletonPool_.buildCopies(
            CacheTable::numaNodeForConfig(makeTableConfig(nextGenerationId_)),
            config_.skeletonPoolCopies, ownedBranches);
    }
    // Shadow flush is the only flush transport: the CHAT_SHADOW_FLUSH env
    // toggle was removed, so benchmarks can never silently fall back to the
    // legacy per-anchor serialize pipeline (the 2026-08-21/22 measurement
    // accident where a missing env var cost ~46% throughput).
    // Ablation override: CHAT_ABL_FLAT_PRIMITIVE forces the legacy
    // flat per-anchor serialize pipeline (flat handoff + per-key install)
    // for the Frozen-to-Base mechanism comparison. Production stays shadow.
    shadowFlushEnabled_ = (std::getenv("CHAT_ABL_FLAT_PRIMITIVE") == nullptr);
    activeOwner_ = CacheTable::makeWithPooledArena(
        makeTableConfig(nextGenerationId_), false, nullptr, nullptr, nullptr,
        checkoutArena(makeTableConfig(nextGenerationId_)));
    if (shadowFlushEnabled_) {
        // Allocate and pre-fault the shadow replica OUTSIDE any timed region.
        // The discover-and-copy job rewrites the same offsets every
        // generation, so an on-demand first touch would put ~280MB of
        // mmap-lock-serialized 4KB faults (measured 46-85ms) inside the
        // first generation copy window instead of a warm ~3-5ms burst.
        const auto stats = activeOwner_->arenaStats();
        // Interleaved across every NUMA node: the merge reads the replica
        // through a uniform pointer delta, so its read traffic spreads over
        // all memory controllers instead of hammering the WN node. Both
        // parity replicas are allocated and pre-faulted here, outside any
        // timed region.
        shadowCapacity_ = stats.capacity;
        unsigned long cnNodeMask = 0;
        for (std::size_t sh = 0; sh < shardMap_.shardCount(); ++sh) {
            cnNodeMask |= 1ul << shardMap_
                              .placement(chat::ShardId(
                                  static_cast<std::uint16_t>(sh)))
                              .baseNumaNode;
        }
        const int pairedCnNode = shardMap_
            .placement(chat::ShardId(
                static_cast<std::uint16_t>(config_.node.value())))
            .baseNumaNode;
        shadowBase_ = allocateShadowArena(shadowCapacity_, pairedCnNode,
                                          cnNodeMask);
        if (shadowBase_ != nullptr) {
            (void)madvise(shadowBase_, shadowCapacity_, MADV_HUGEPAGE);
            char* base = static_cast<char*>(shadowBase_);
            std::memset(base, 0, stats.prebuildCapacity);
            constexpr std::size_t kSlicePreTouch = 32ull << 20;
            for (std::uint32_t w = 0; w < stats.workerUsed.size(); ++w) {
                const std::size_t off =
                    stats.prebuildCapacity +
                    static_cast<std::size_t>(w) * stats.workerSliceCapacity;
                std::memset(base + off, 0,
                            std::min(kSlicePreTouch,
                                     stats.workerSliceCapacity));
            }
        }
    }
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    // A new WorkingNode means a fresh fixture: retire the process-wide
    // destroyed registry so cross-fixture address recycling cannot alias.
    for (auto& e : chat_trace::g_destroyed) {
        e.ptr.store(nullptr, std::memory_order_release);
        e.gen.store(0, std::memory_order_release);
    }
    chat_trace::log(chat_trace::PIN_FAIL, 9000 + nextGenerationId_, activeOwner_.get());
#endif
    ++nextGenerationId_;
    active_.store(activeOwner_.get(), std::memory_order_release);
    startRetireWorker();
}

WorkingNode::~WorkingNode() { stopRetireWorker(); }

WorkingNode::WorkerContext WorkingNode::bindWorker(std::uint32_t worker) {
    if (worker >= config_.workerCount) {
        throw std::out_of_range("worker id is outside the WorkingNode worker count");
    }
    bool expected = false;
    if (!boundFlags_[worker].compare_exchange_strong(expected, true,
                                                     std::memory_order_acq_rel)) {
        throw std::logic_error("worker id is already bound to a WorkerContext");
    }
    return WorkerContext(this, worker);
}

CacheTableConfig WorkingNode::makeTableConfig(GenerationId generation) const {
    return CacheTableConfig{&shardMap_,
                            config_.node,
                            generation,
                            nextArenaBytes_.load(std::memory_order_relaxed),
                            config_.prebuildBytes,
                            config_.workerCount,
                            config_.generationWriteLimit,
                            config_.rotationThreshold};
}

void WorkingNode::checkContext(const WorkerContext& ctx) const {
    if (ctx.node_ != this) {
        throw std::invalid_argument("WorkerContext belongs to a different WorkingNode");
    }
    if (ctx.owner_ != std::this_thread::get_id()) {
        throw std::logic_error("WorkerContext used from a thread that did not bind it");
    }
}

const CacheTable* WorkingNode::pinActiveForScan(WorkerContext& ctx) noexcept {
    const CacheTable* candidate = active_.load(std::memory_order_acquire);
    if (candidate == nullptr) return nullptr;
    if (!ensurePinned</*TrackProtocol=*/false>(ctx, candidate)) return nullptr;
    return candidate;
}

const CacheTable* WorkingNode::pinFrozenForScan(WorkerContext& ctx) noexcept {
    if (frozenForScan_.load(std::memory_order_acquire) == nullptr) return nullptr;
    const CacheTable* candidate = frozen_.load(std::memory_order_seq_cst);
    if (candidate == nullptr) return nullptr;
    ReaderSlot& slot = scanFrozenReaderSlots_[ctx.worker_];
    slot.pinned.store(candidate, std::memory_order_seq_cst);
    if (frozen_.load(std::memory_order_seq_cst) == candidate &&
        candidate->state() == CacheTableState::Frozen) {
        return candidate;
    }
    slot.pinned.store(nullptr, std::memory_order_seq_cst);
    return nullptr;
}

void WorkingNode::releaseFrozenForScan(WorkerContext& ctx) const noexcept {
    if (ctx.node_ != this) return;
    scanFrozenReaderSlots_[ctx.worker_].pinned.store(nullptr,
                                                     std::memory_order_release);
}

const CacheTable* WorkingNode::pinTable(std::uint32_t worker,
                                        const CacheTable* candidate) const noexcept {
    ReaderSlot& slot = readerSlots_[worker];
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::CLOSED_RETRY,
                    (std::uint64_t)(active_.load(std::memory_order_relaxed) == candidate),
                    candidate);
#endif
    slot.pinned.store(candidate, std::memory_order_seq_cst);
    // Seq-cst pairing with acknowledgeFrozen: either the acknowledgement scan
    // observes this pin (and waits), or this revalidation observes the
    // unpublished state and the caller retries.
    if (active_.load(std::memory_order_seq_cst) == candidate ||
        frozen_.load(std::memory_order_seq_cst) == candidate) {
#if defined(CHAT_WN_LIFECYCLE_TRACE)
        chat_trace::log(chat_trace::PIN_OK, candidate->generation(), candidate);
#endif
        return candidate;
    }
    slot.pinned.store(nullptr, std::memory_order_seq_cst);
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::PIN_FAIL, 0, candidate);
#endif
    return nullptr;
}

template <bool TrackProtocol>
bool WorkingNode::ensurePinned(WorkerContext& ctx,
                               const CacheTable* candidate) const noexcept {
    PutProtocolSlot& protocol = putProtocolSlots_[ctx.worker_];
    if (ctx.pinned_ == candidate) {
#if defined(CHAT_WN_LIFECYCLE_TRACE)
        const void* sp = readerSlots_[ctx.worker_].pinned.load(std::memory_order_acquire);
        if (sp != candidate) {
            chat_trace::log(chat_trace::SENTINEL_HIT, 777, candidate);
        }
#endif
        if constexpr (TrackProtocol) {
            ++protocol.stats.pinFastPathHits;
        }
        return true;  // the reader slot already publishes exactly this table
    }
    if constexpr (TrackProtocol) {
        ++protocol.stats.pinSlowPathAttempts;
    }
    if (pinTable(ctx.worker_, candidate) == nullptr) {
        if constexpr (TrackProtocol) {
            ++protocol.stats.pinRevalidationFailures;
        }
        ctx.pinned_ = nullptr;  // pinTable already cleared the stale slot
        return false;
    }
    ctx.pinned_ = candidate;
    return true;
}

void WorkingNode::unpinTable(std::uint32_t worker) const noexcept {
    readerSlots_[worker].pinned.store(nullptr, std::memory_order_release);
}

std::optional<Value> WorkingNode::probePublished(const std::atomic<CacheTable*>& source,
                                                 Key key, WorkerContext& ctx) const noexcept {
    for (;;) {
        const CacheTable* candidate = source.load(std::memory_order_seq_cst);
        if (candidate == nullptr) {
            return std::nullopt;
        }
        if (!ensurePinned<false>(ctx, candidate)) {
            continue;  // retired between load and pin; reload
        }
        // Pinned, so the filter below stays alive: a definitely-absent
        // answer skips the OLC descent entirely.
        if (!candidate->possiblyContains(key)) return std::nullopt;
        return probeTree(candidate, key);
    }
}

std::optional<Value> WorkingNode::probeFrozenTransient(Key key,
                                                       WorkerContext& ctx) const noexcept {
    for (;;) {
        const CacheTable* candidate = frozen_.load(std::memory_order_seq_cst);
        if (candidate == nullptr) {
            return std::nullopt;
        }
        if (pinTable(ctx.worker_, candidate) == nullptr) {
            continue;  // retired between load and pin; reload
        }
        if (!candidate->possiblyContains(key)) {
            unpinTable(ctx.worker_);
            ctx.pinned_ = nullptr;  // the slot no longer matches the cached pin
            return std::nullopt;
        }
        std::optional<Value> result = probeTree(candidate, key);
        unpinTable(ctx.worker_);
        ctx.pinned_ = nullptr;  // the slot no longer matches the cached pin
        return result;
    }
}

PutStatus WorkingNode::put(Key key, Value payloadTid, WorkerContext& ctx) {
#if CHAT_DEBUG_CONTEXT_CHECKS
    checkContext(ctx);
#endif
#if CHAT_ENABLE_PUT_DIAGNOSTICS
    if (putProtocolCountersEnabled_) {
        return putImpl<true>(key, payloadTid, ctx);
    }
#endif
    return putImpl<false>(key, payloadTid, ctx);
}

#if defined(CHAT_WN_LIFECYCLE_TRACE)
static void logSlotMismatchTrace(const char* where, const void* ctxPinned,
                                 const void* slotPinned, const void* candidate) {
    std::fprintf(stderr,
        "SLOT-MISMATCH %s ctxPinned=%p slotPinned=%p candidate=%p\n",
        where, ctxPinned, slotPinned, candidate);
}
#endif

template <bool TrackProtocol>
PutStatus WorkingNode::putImpl(Key key, Value payloadTid, WorkerContext& ctx) {
    PutProtocolSlot& protocol = putProtocolSlots_[ctx.worker_];
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    {
        const void* cp = ctx.pinned_;
        const void* sp = readerSlots_[ctx.worker_].pinned.load(std::memory_order_acquire);
        if (cp != sp) {
            logSlotMismatchTrace("putImpl-entry", cp, sp, nullptr);
        }
    }
#endif
#if CHAT_ENABLE_PUT_DIAGNOSTICS
    if constexpr (TrackProtocol) {
        ++protocol.stats.puts;
    }
#endif
#if CHAT_ENABLE_PUT_DIAGNOSTICS
    const bool measureTiming =
        ((ctx.timingSequence_++) & kPutTimingSampleMask) == 0;
    const auto putStarted = measureTiming ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{};
#else
    constexpr bool measureTiming = false;
#endif
    bool sampledSlowPath = false;
    // No entry validation chain: the key/ownership/payload contracts are
    // caller obligations (see the header), the same as ARTOLC.
    for (;;) {
        CacheTable* candidate = const_cast<CacheTable*>(ctx.pinned_);
        if (candidate == nullptr) {
            candidate = active_.load(std::memory_order_acquire);
        }
        if constexpr (TrackProtocol) {
            ++protocol.stats.activeLoads;
        }
        // Pin before touching the table: a stale active pointer could
        // otherwise reference a generation that acknowledgement already
        // destroyed. The acknowledgement grace scan covers these slots too.
        // The pin stays cached in the context across puts (see WorkerContext).
        if (!ensurePinned<TrackProtocol>(ctx, candidate)) {
            continue;  // retired between load and pin; reload
        }
        if (ctx.boundTable_ != candidate) {
            candidate->bindWorkerForGeneration(ctx.worker_);
            ctx.boundTable_ = candidate;
        }

        const InsertResult insertResult =
            candidate->insert(key, payloadTid, ctx.worker_, measureTiming);
        if (insertResult == InsertResult::GenerationClosed) {
            if constexpr (TrackProtocol) {
                ++protocol.stats.retries;
            }
            // The cached candidate is still pinned and therefore alive, but
            // its generation is Closing. Clear it so the next iteration reloads the
            // published active generation.
            readerSlots_[ctx.worker_].pinned.store(nullptr, std::memory_order_seq_cst);
            ctx.pinned_ = nullptr;
            ctx.boundTable_ = nullptr;
            retrySlots_[ctx.worker_].count.fetch_add(1, std::memory_order_relaxed);
            // Deterministic drain of a pending closed generation: any writer
            // that crosses a generation boundary retires it now, instead of
            // depending on a future OutOfSpace firing to start a new cycle.
            // tryClaimPending is atomic, so exactly one drainer wins.
            if (auto claimed = tryClaimPending()) {
                drainPendingGeneration(claimed->first,
                                       std::move(claimed->second));
            }
            if (shadowFlushEnabled_ &&
                serializeInFlight_.load(std::memory_order_acquire)) {
                // Hard barrier: a writer discovering the frozen generation
                // joins the copy until the transport drains (the whole point
                // of discover-and-copy; without this, writers escape to the
                // next fill and the owner copies alone).
                drainShadowTransport();
            }
            _mm_pause();
            continue;
        }
        if (insertResult == InsertResult::OutOfSpace) {
            // Return-code-driven flush trigger (变更 1): the full table is
            // frozen (or the writer joined an in-flight flush). Either way
            // the write is retried against the newly-published active table
            // after the flush. This branch is never taken on the Stored /
            // StoredRotationSuggested / ForeignKey paths.
            sampledSlowPath = true;
            if constexpr (TrackProtocol) {
                ++protocol.stats.outOfSpace;
                ++protocol.stats.retries;
            }
            // The flush owner may acknowledge this generation before the
            // retry returns. Drop the caller's reader pin first; otherwise
            // acknowledgeFrozen would wait on the same thread forever.
            const GenerationId observedGeneration = candidate->generation();
            readerSlots_[ctx.worker_].pinned.store(nullptr, std::memory_order_seq_cst);
            ctx.pinned_ = nullptr;
            ctx.boundTable_ = nullptr;
            handleOutOfSpace(observedGeneration);
            continue;
        }
        if constexpr (TrackProtocol) {
            ++protocol.stats.artInserts;
        }
#if CHAT_ENABLE_PUT_DIAGNOSTICS
        if (measureTiming && !sampledSlowPath) {
            const auto finished = std::chrono::steady_clock::now();
            gPutTotalNs.fetch_add(static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(finished - putStarted).count()),
                std::memory_order_relaxed);
            gPutTimingSamples.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        // Prewarm: once the generation crosses half full, start (and help)
        // the collaborative replacement build in small budgets, so the
        // rotation no longer pays the build inline.
        static const bool prewarmDisabled =
            std::getenv("CHAT_PREWARM_DISABLE") != nullptr;
        thread_local std::uint32_t prewarmTick = 0;
        if (!prewarmDisabled && (++prewarmTick & 0xFF) == 0) {
            if (candidate->prebuildSuggested() &&
                candidate->consumePrebuildSuggestion()) {
                prewarmReplacement();
            }
            if (auto* job =
                    replacementJobAtomic_.load(std::memory_order_acquire)) {
                // Cheap work-exists gate: with nothing left to build the
                // helper path must cost zero RMWs (the fetch_add/CAS storm
                // on the job lines measured ~25% of the burst window).
                if (job->expectedActive ==
                        active_.load(std::memory_order_acquire) &&
                    job->nextTask.load(std::memory_order_relaxed) <
                        job->taskCount) {
                    executeReplacementTasks(*job, 1);
                }
            }
        }
        // The mutation guard is finished by CacheTable::insert before this
        // call. A successful put absorbs at most one frozen serialize task.
        (void)tryClaimFlushTask();
        return insertResult == InsertResult::StoredRotationSuggested
                   ? PutStatus::StoredRotationSuggested
                   : PutStatus::Stored;
    }
}

std::optional<Value> WorkingNode::lookupLocal(Key key, WorkerContext& ctx) const {
#if CHAT_DEBUG_CONTEXT_CHECKS
    checkContext(ctx);
#endif
    // Fixed recency: active shadows frozen. A hit returns the stored payload
    // verbatim (the B1 slot owns its key; nothing reads caller storage).
    if (std::optional<Value> hit = probePublished(active_, key, ctx)) {
        return hit;
    }
    return probeFrozenTransient(key, ctx);
}

void WorkingNode::configureReadRegistry(
    std::span<const CooperativeNode* const> cooperativeNodes) {
    std::lock_guard<std::mutex> lock(readRegistryMutex_);
    if (readRegistryReady_.load(std::memory_order_acquire)) {
        throw std::logic_error("WorkingNode read registry is already configured");
    }
    // The candidate is built off to the side, indexed by typed
    // CooperativeNodeId; a rejected configuration publishes nothing.
    std::size_t slots = 0;
    for (const CooperativeNode* cn : cooperativeNodes) {
        if (cn == nullptr) {
            throw std::invalid_argument(
                "read registry contains a null CooperativeNode");
        }
        slots = std::max(slots, static_cast<std::size_t>(cn->node().value()) + 1);
    }
    std::vector<const CooperativeNode*> candidate(slots, nullptr);
    for (const CooperativeNode* cn : cooperativeNodes) {
        const std::size_t index = cn->node().value();
        if (candidate[index] != nullptr) {
            throw std::invalid_argument(
                "read registry contains a duplicate CooperativeNode id");
        }
        candidate[index] = cn;
    }
    // Topology identity: every registered CooperativeNode must run the SAME
    // ShardMap content — every ShardPlacement field of every shard — so the
    // configure-time routing agreement is exact, not sampled.
    for (const CooperativeNode* cn : cooperativeNodes) {
        const ShardMap& cnMap = cn->shardMap();
        if (cnMap.shardCount() != shardMap_.shardCount()) {
            throw std::invalid_argument("read registry topology size mismatch");
        }
        for (std::size_t shard = 0; shard < shardMap_.shardCount(); ++shard) {
            const ShardId id(static_cast<std::uint16_t>(shard));
            const ShardPlacement& expected = shardMap_.placement(id);
            const ShardPlacement& observed = cnMap.placement(id);
            if (expected.shard != observed.shard ||
                expected.workingNode != observed.workingNode ||
                expected.cooperativeNode != observed.cooperativeNode ||
                expected.endpoint != observed.endpoint ||
                expected.workerNumaNode != observed.workerNumaNode ||
                expected.baseNumaNode != observed.baseNumaNode ||
                expected.cooperativeThreadCount !=
                    observed.cooperativeThreadCount) {
                throw std::invalid_argument(
                    "read registry topology identity mismatch");
            }
        }
    }
    // Coverage: every shard this WorkingNode owns must find its routed
    // CooperativeNode in the registry.
    for (std::size_t shard = 0; shard < shardMap_.shardCount(); ++shard) {
        const ShardPlacement& placement =
            shardMap_.placement(ShardId(static_cast<std::uint16_t>(shard)));
        if (placement.workingNode != node()) {
            continue;
        }
        const std::size_t index = placement.cooperativeNode.value();
        if (index >= candidate.size() || candidate[index] == nullptr) {
            throw std::invalid_argument(
                "read registry lacks a routed CooperativeNode of this WorkingNode");
        }
    }
    // Release publication: a reader that observes readiness acquires the
    // complete immutable vector. The pointers are non-owning — the
    // framework-owned persistent CooperativeNodes outlive the direct reads.
    readRegistry_ = std::move(candidate);
    readRegistryReady_.store(true, std::memory_order_release);
}

void WorkingNode::configureFlushTargets(
    std::span<const FlushTargetConfig> targets) {
    std::lock_guard<std::mutex> lock(flushMutex_);
    if (flushTargetsConfigured_) {
        throw std::logic_error("WorkingNode flush targets are already configured");
    }
    if (targets.empty()) {
        throw std::invalid_argument("flush targets must be non-empty");
    }
    std::size_t slots = 0;
    for (const FlushTargetConfig& target : targets) {
        if (target.cooperativeNode == nullptr) {
            throw std::invalid_argument("flush targets contain a null CooperativeNode");
        }
        if (target.producerEndpoints.empty()) {
            throw std::invalid_argument("flush targets contain no producer endpoints");
        }
        if (target.producerEndpoints.size() != target.cooperativeNode->transportLaneCount()) {
            throw std::invalid_argument(
                "flush target endpoint count does not match CN transport lanes");
        }
        std::vector<const void*> endpoints;
        endpoints.reserve(target.producerEndpoints.size());
        for (const void* endpoint : target.producerEndpoints) {
            if (endpoint == nullptr) {
                throw std::invalid_argument("flush targets contain a null producer endpoint");
            }
            if (std::find(endpoints.begin(), endpoints.end(), endpoint) != endpoints.end()) {
                throw std::invalid_argument("flush targets contain a duplicate producer endpoint");
            }
            endpoints.push_back(endpoint);
        }
        slots = std::max(slots,
                         static_cast<std::size_t>(target.cooperativeNode->node().value()) + 1);
    }
    std::vector<FlushTarget> candidate(slots);
    for (const FlushTargetConfig& target : targets) {
        const std::size_t index = target.cooperativeNode->node().value();
        if (candidate[index].cooperativeNode != nullptr) {
            throw std::invalid_argument("flush targets contain a duplicate CooperativeNode id");
        }
        std::vector<const void*> endpoints;
        endpoints.reserve(target.producerEndpoints.size());
        for (const void* endpoint : target.producerEndpoints) {
            if (endpoint == nullptr ||
                std::find(endpoints.begin(), endpoints.end(), endpoint) != endpoints.end()) {
                throw std::invalid_argument("flush targets contain invalid producer endpoints");
            }
            endpoints.push_back(endpoint);
        }
        candidate[index] = FlushTarget{target.cooperativeNode, std::move(endpoints)};
    }
    // Topology identity: every target must run the SAME ShardMap content as
    // this WorkingNode, exactly like configureReadRegistry.
    for (const FlushTargetConfig& target : targets) {
        const ShardMap& cnMap = target.cooperativeNode->shardMap();
        if (cnMap.shardCount() != shardMap_.shardCount()) {
            throw std::invalid_argument("flush target topology size mismatch");
        }
        for (std::size_t shard = 0; shard < shardMap_.shardCount(); ++shard) {
            const ShardId id(static_cast<std::uint16_t>(shard));
            const ShardPlacement& expected = shardMap_.placement(id);
            const ShardPlacement& observed = cnMap.placement(id);
            if (expected.shard != observed.shard ||
                expected.workingNode != observed.workingNode ||
                expected.cooperativeNode != observed.cooperativeNode ||
                expected.endpoint != observed.endpoint ||
                expected.workerNumaNode != observed.workerNumaNode ||
                expected.baseNumaNode != observed.baseNumaNode ||
                expected.cooperativeThreadCount !=
                    observed.cooperativeThreadCount) {
                throw std::invalid_argument("flush target topology identity mismatch");
            }
        }
    }
    // Coverage: every shard this WorkingNode owns must find its routed
    // CooperativeNode among the targets.
    for (std::size_t shard = 0; shard < shardMap_.shardCount(); ++shard) {
        const ShardPlacement& placement =
            shardMap_.placement(ShardId(static_cast<std::uint16_t>(shard)));
        if (placement.workingNode != node()) {
            continue;
        }
        const std::size_t index = placement.cooperativeNode.value();
        if (index >= candidate.size() || candidate[index].cooperativeNode == nullptr) {
            throw std::invalid_argument(
                "flush targets lack a routed CooperativeNode of this WorkingNode");
        }
    }
    flushTargets_ = std::move(candidate);
    flushTargetsConfigured_ = true;
}

void WorkingNode::finishPendingFlush() {
    // The explicit slow path: drains every Closed-undrained tail generation.
    // The loop waits for any in-flight serialize+enqueue to close its CNs
    // first (a pending generation is published only after the last close),
    // then claims and drains it. The tail ACTIVE generation is deliberately
    // not flushed (see the header).
    for (;;) {
        while (rotationInFlight_.load(std::memory_order_acquire) ||
               serializeInFlight_.load(std::memory_order_acquire)) {
            if (flushFatal_.load(std::memory_order_acquire)) break;
            if (shadowFlushEnabled_ && claimOneShadowChunk()) {
                // Put-path inline absorption of the shadow copy: same role
                // as legacy inline serialize claims, counted likewise.
                flushInlineClaimTasks_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            _mm_pause();
        }
        throwIfFlushFatal();
        auto claimed = tryClaimPending();
        if (!claimed) break;
        const auto started = std::chrono::steady_clock::now();
        drainPendingGeneration(claimed->first, std::move(claimed->second));
        const auto finished = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(flushMutex_);
        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                finished - started).count());
        flushDrainAckNs_ += elapsed;
        flushDrainFinalNs_ += elapsed;
    }
}

NumaArena* WorkingNode::checkoutArena(const CacheTableConfig& config) {
    std::lock_guard<std::mutex> lock(arenaPoolMutex_);
    for (std::size_t i = 0; i < kArenaPoolSize; ++i) {
        if (!arenaUsed_[i]) {
            arenaUsed_[i] = true;
            if (arenaPool_[i] == nullptr) {
                arenaPoolFills_.fetch_add(1, std::memory_order_relaxed);
                arenaPool_[i] = std::make_unique<NumaArena>(
                    CacheTable::validateAndMakeArenaConfig(config));
            } else {
                arenaPoolReuse_.fetch_add(1, std::memory_order_relaxed);
                arenaPool_[i]->resetForReuse();
            }
            return arenaPool_[i].get();
        }
    }
    arenaPoolMisses_.fetch_add(1, std::memory_order_relaxed);
    return nullptr;  // callers fall back to an owned arena
}

void WorkingNode::checkinArena(NumaArena* arena) noexcept {
    std::lock_guard<std::mutex> lock(arenaPoolMutex_);
    for (std::size_t i = 0; i < kArenaPoolSize; ++i) {
        if (arenaPool_[i].get() == arena) {
            arenaUsed_[i] = false;
            return;
        }
    }
}

void WorkingNode::startRetireWorker() {
    if (retireThread_.joinable()) return;
    retireThread_ = std::thread([this] {
        // Pin to the first SMT sibling of this WN NUMA node: the retire
        // pass must not preempt a physical-core writer or CN consumer
        // (384 physical cores fully assigned; siblings 384..767 are idle).
        const int workerNuma = shardMap_
            .placement(chat::ShardId(
                static_cast<std::uint16_t>(config_.node.value())))
            .workerNumaNode;
        if (workerNuma >= 0) {
            const int cpu = 384 + workerNuma * 48;
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        retireWorkerMain();
    });
}

void WorkingNode::stopRetireWorker() noexcept {
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        retireStop_.store(true, std::memory_order_release);
    }
    retireCv_.notify_all();
    if (retireThread_.joinable()) {
        retireThread_.join();  // drains the queue before returning
    }
}

void WorkingNode::retireWorkerMain() noexcept {
    for (;;) {
        std::unique_ptr<CacheTable> retired;
        {
            std::unique_lock<std::mutex> lock(retireMutex_);
            retireCv_.wait(lock, [&] {
                return retireStop_.load(std::memory_order_acquire) ||
                       !retireQueue_.empty();
            });
            if (retireQueue_.empty()) {
                if (retireStop_.load(std::memory_order_acquire)) return;
                continue;
            }
            retired = std::move(retireQueue_.front());
            retireQueue_.erase(retireQueue_.begin());
        }
        CacheTable* table = retired.get();
        // Retire pass FIRST (it reads the retired tree living in the
        // pooled arena), only then may the arena return for reuse.
        if (const void* token = table->borrowedSkeleton()) {
            auto* skel = const_cast<chat::SkeletonPool::Copy*>(
                static_cast<const chat::SkeletonPool::Copy*>(token));
            retirePooledSkeleton(table, skel);
            table->detachSkeleton();
            skeletonPool_.releaseForClearing(skel);
            skel->state.store(chat::SkeletonPool::Copy::State::Clean,
                              std::memory_order_release);
        }
        if (NumaArena* pooled = table->pooledArena()) {
            checkinArena(pooled);
        }
        retired.reset();
    }
}

void WorkingNode::handleOutOfSpace(GenerationId observedGeneration) {
    // Winner semantics: one thread takes the cycle ownership and drives it;
    // every other writer JOINS the flush as a helper (claiming tasks from the
    // published collaborative job) instead of merely spinning, exactly like
    // CHAT_OLD's writer-inline parse claim loop. The owner drains any
    // Closed-undrained generation first, so a late OutOfSpace observer never
    // sees a generation left with enqueued tasks but no drain. The ownership
    // flag is cleared even on failure (fail-closed: the latched flushFatal_
    // makes the next owner throw instead of livelocking on a stuck owner).
    throwIfFlushFatal();
    bool expected = false;
    if (flushOwner_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        const auto accepted = std::chrono::steady_clock::now();
        try {
            const bool continued = runFlushCycle(accepted);
            if (!continued) {
                flushOwner_.store(false, std::memory_order_release);
            }
        } catch (...) {
            flushOwner_.store(false, std::memory_order_release);
            throw;
        }
    } else {
        helpFlushAndWait(observedGeneration);
        throwIfFlushFatal();
    }
}

bool WorkingNode::tryClaimFlushTask() noexcept {
    if (shadowFlushEnabled_) {
        return claimOneShadowChunk();  // put-path absorb of the copy job
    }
    if (!serializeInFlight_.load(std::memory_order_acquire)) {
        return false;
    }

    // Lock-free tiered acquisition: the job lives in persistent node storage,
    // so dereferencing the atomic pointer is always safe. Read-only rejects
    // dominate (no job, wrong phase, tasks exhausted); RMWs happen only when
    // this call actually claims a task (~one per task, not per put).
    FlushJob* job = flushJobAtomic_.load(std::memory_order_acquire);
    if (job == nullptr ||
        job->activePhase.load(std::memory_order_acquire) != 3 ||
        job->phaseClosing.load(std::memory_order_acquire) ||
        job->nextTask.load(std::memory_order_acquire) >=
            job->taskCount.load(std::memory_order_acquire)) {
        return false;
    }

    job->activeHelpers.fetch_add(1, std::memory_order_acq_rel);
    if (job->phaseClosing.load(std::memory_order_acquire) ||
        job->activePhase.load(std::memory_order_acquire) != 3) {
        job->activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
        return false;
    }

    const std::size_t task = job->nextTask.fetch_add(1, std::memory_order_acq_rel);
    const std::size_t taskCount = job->taskCount.load(std::memory_order_acquire);
    if (task >= taskCount) {
        job->activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
        return false;
    }

    const auto started = std::chrono::steady_clock::now();
    const auto startedNs = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            started.time_since_epoch()).count());
    std::uint64_t first = 0;
    job->firstTaskClaimNs.compare_exchange_strong(
        first, startedNs, std::memory_order_acq_rel, std::memory_order_acquire);

    flushInlineClaims_.fetch_add(1, std::memory_order_relaxed);
    flushInlineClaimTasks_.fetch_add(1, std::memory_order_relaxed);
    flushTasksClaimed_.fetch_add(1, std::memory_order_relaxed);
    const FlushJob::TaskRange range = job->taskRanges[task];
    std::uint32_t segmentCount = 0;
    for (std::size_t anchor = range.begin; anchor < range.end; ++anchor) {
        executeFlushTask(*job, anchor);
        segmentCount += job->anchorSegmentCounts[anchor];
    }
    job->taskSegmentCounts[task] = segmentCount;
    job->taskNs[task] = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
    job->finishedTasks.fetch_add(1, std::memory_order_acq_rel);
    flushTasksCompleted_.fetch_add(1, std::memory_order_relaxed);
    const auto finished = std::chrono::steady_clock::now();
    const auto finishedNs = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            finished.time_since_epoch()).count());
    job->lastTaskCompletionNs.store(finishedNs, std::memory_order_release);
    job->activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
    flushInlineClaimNs_.fetch_add(
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            finished - started).count()),
        std::memory_order_relaxed);
    return true;
}

// Joining writers help replacement construction and wait for the owner thread
// to finish the published serialize job. Serialize work itself is claimed only
// from the successful-put path and by the owner; this path never claims it as
// a backpressure fallback.
void WorkingNode::helpFlushAndWait(GenerationId observedGeneration) {
    for (;;) {
        // Everyone that observed the old full generation helps/waits only for
        // replacement publication + quiescence. Once this acquire observes
        // false, that writer is free to retry put against the new active even
        // though serialize remains in flight.
        if (!rotationInFlight_.load(std::memory_order_acquire)) {
            if (!serializeInFlight_.load(std::memory_order_acquire)) return;
            if (!shadowFlushEnabled_) {
                CacheTable* current = active_.load(std::memory_order_acquire);
                if (current == nullptr ||
                    current->generation() != observedGeneration) {
                    return;
                }
            }
            // Shadow mode: do NOT return on new-active publication while the
            // transport drains - the writer joins the burst copy below so the
            // whole writer set drains 300-500MB in ~5-10ms instead of the
            // owner copying alone for ~60ms.
        }
        if (shadowFlushEnabled_) {
            if (flushFatal_.load(std::memory_order_acquire)) return;
            if (serializeInFlight_.load(std::memory_order_acquire) &&
                claimOneShadowChunk()) {
                // Put-path inline absorption of the shadow copy (see the
                // put-loop site above).
                flushInlineClaimTasks_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
        }
        ReplacementJob* replacement = replacementJobAtomic_.load(std::memory_order_acquire);
        if (replacement != nullptr &&
            replacement->completedTasks.load(std::memory_order_acquire) <
                replacement->taskCount) {
            executeReplacementTasks(
                *replacement, std::numeric_limits<std::size_t>::max());
            continue;
        }
        FlushJob* job = flushJobAtomic_.load(std::memory_order_acquire);
        if (job != nullptr) {
            const std::size_t tasks = job->taskCount.load(std::memory_order_acquire);
            if (tasks > 0 &&
                job->finishedTasks.load(std::memory_order_acquire) < tasks) {
                _mm_pause();
                continue;
            }
        }
        _mm_pause();
    }
}

bool WorkingNode::runFlushCycle(std::chrono::steady_clock::time_point accepted) {
    // flushOwner_ serializes cycle ownership. Publish rotation first so every
    // old-generation OutOfSpace observer joins replacement construction.
    rotationInFlight_.store(true, std::memory_order_release);
    // Transport reuse gate: flushOwner_ is released one cycle earlier, while
    // the shadow copy may still be draining (the last chunk claimer clears
    // serializeInFlight_ only after publishShadowToCNs). The single-slot
    // transport state (chunk vector, replica arena, descriptor) is therefore
    // only safe to reuse once that flag cleared; otherwise a preempted
    // claimer of the previous generation observes this cycle chunk
    // descriptors torn, corrupts the replica mid-merge, and wedges every
    // downstream wait. Help drain the previous copy while waiting; the
    // pending marker of that generation is published before the flag
    // clears, so the tryClaimPending below then drains it in order.
    while (serializeInFlight_.load(std::memory_order_acquire)) {
        if (shadowFlushEnabled_ && claimOneShadowChunk()) {
            continue;
        }
        if (flushFatal_.load(std::memory_order_acquire)) {
            return false;
        }
        _mm_pause();
    }
    struct RotationGuard {
        WorkingNode* self;
        bool active = true;
        ~RotationGuard() {
            if (active) self->rotationInFlight_.store(false, std::memory_order_release);
        }
        void finish() noexcept {
            self->rotationInFlight_.store(false, std::memory_order_release);
            active = false;
        }
    } rotationGuard{this};

    // Drain the previous generation if it was closed on the CNs but never
    // drained (the drain also drives the ack, so the frozen generation is
    // retired before the next rotation).
    if (auto claimed = tryClaimPending()) {
        const auto started = std::chrono::steady_clock::now();
        drainPendingGeneration(claimed->first, std::move(claimed->second));
        const auto finished = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(flushMutex_);
        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count());
        flushDrainAckNs_ += elapsed;
        flushDrainInCycleNs_ += elapsed;
    }

    FrozenGenerationView view;
    const auto rotationStarted = std::chrono::steady_clock::now();
    if (buildReplacementCollaboratively(view) != RotateStatus::Rotated) {
        // A concurrent winner rotated already; the writers retry against the
        // new active table. Nothing to flush here.
        return false;
    }
    const auto rotationFinished = std::chrono::steady_clock::now();
    const RotationPhaseTimings rotation = lastRotationTimings();
    // Publish serialize before releasing rotation waiters. The ordering lets
    // a replacement-generation OutOfSpace observer distinguish backpressure
    // from an old-generation waiter without a gap where both phases are false.
    serializeInFlight_.store(true, std::memory_order_release);
    rotationGuard.finish();
    try {
        // No continuation thread: the cycle owner drives serialize/enqueue/
        // completion inline. flushOwner_ and serializeInFlight_ are cleared by
        // completeFlushCycle's guard when it returns.
        completeFlushCycle(view.generation, view.table, accepted, rotationStarted,
                           rotationFinished, rotation);
    } catch (...) {
        serializeInFlight_.store(false, std::memory_order_release);
        recordFlushFatal("flush owner continuation failed");
        throw;
    }
    return true;
}

void WorkingNode::completeFlushCycle(
    GenerationId generation, const CacheTable* frozen,
    std::chrono::steady_clock::time_point accepted,
    std::chrono::steady_clock::time_point rotationStarted,
    std::chrono::steady_clock::time_point rotationFinished,
    RotationPhaseTimings rotation) noexcept {
    struct CompletionGuard {
        WorkingNode* self;
        ~CompletionGuard() {
            // Shadow mode: serializeInFlight_ spans the whole discover-and-
            // copy drain; the last chunk claimer clears it after publishing.
            if (!self->shadowFlushEnabled_) {
                self->serializeInFlight_.store(false, std::memory_order_release);
            }
            self->flushOwner_.store(false, std::memory_order_release);
        }
    } guard{this};

    const auto serializeStarted = rotationFinished;
    try {
        serializeAndEnqueue(generation, frozen);
        const auto serializeFinished = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(flushMutex_);
        flushCycles_ += 1;
        flushRotationNs_ += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                rotationFinished - rotationStarted).count());
        flushReplacementBuildNs_ += rotation.replacementBuildNs;
        flushReplacementTaskCount_ += rotation.replacementTaskCount;
        flushReplacementTasksCompleted_ += rotation.replacementTasksCompleted;
        flushReplacementTasksFailed_ += rotation.replacementTasksFailed;
        flushReplacementMaxTaskNs_ =
            std::max(flushReplacementMaxTaskNs_, rotation.replacementMaxTaskNs);
        flushReplacementHelperThreads_ =
            std::max(flushReplacementHelperThreads_, rotation.replacementHelperThreads);
        flushStateCloseNs_ += rotation.stateCloseNs;
        flushActivePublishNs_ += rotation.activePublishNs;
        flushQuiescenceNs_ += rotation.quiescenceNs;
        flushQuiescenceSpinRounds_ += rotation.quiescenceSpinRounds;
        flushSerializeStartDelayNs_ += rotation.serializeStartDelayNs;
        const auto serializeInFlightNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                serializeFinished - serializeStarted).count());
        flushSerializeEnqueueNs_ += serializeInFlightNs;
        const auto rotationInFlightNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                rotationFinished - accepted).count());
        flushRotationInFlightNs_ += rotationInFlightNs;
        flushSerializeInFlightNs_ += serializeInFlightNs;
        flushWriterReleaseNs_ += rotationInFlightNs;
        flushSerializeBackgroundNs_ += serializeInFlightNs;
        // Fine-grained serialize timings are published by serializeAndEnqueue
        // under the same mutex after its enqueue/close boundary.
    } catch (const std::exception& error) {
        recordFlushFatal(error.what());
    } catch (...) {
        recordFlushFatal("collaborative flush owner continuation failed");
    }
}

void WorkingNode::throwIfFlushFatal() const {
    if (!flushFatal_.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(flushMutex_);
    throw std::logic_error(flushFatalError_.data());
}

std::optional<std::pair<GenerationId, std::vector<CooperativeNodeId>>>
WorkingNode::tryClaimPending() {
    // Atomic claim of the single pending generation: only one drainer per
    // generation. The opened-CN set is stored with the marker; the drainer
    // never reads flushOpenCNs_ without holding it (the serialize publishes
    // the set BEFORE the pending marker, so the acquire load of the marker
    // synchronizes with the set's publication).
    std::lock_guard<std::mutex> lock(flushMutex_);
    const GenerationId pending =
        flushPendingGeneration_.load(std::memory_order_acquire);
    if (pending == 0) {
        return std::nullopt;
    }
    flushPendingGeneration_.store(0, std::memory_order_release);
    return std::pair<GenerationId, std::vector<CooperativeNodeId>>(
        pending, flushOpenCNs_);
}

void WorkingNode::drainPendingGeneration(GenerationId generation,
                                         std::vector<CooperativeNodeId> required) {
    if (required.empty()) {
        // No CNs were opened for this generation (e.g. the frozen table owned
        // no owned high byte); retire it directly. The pending marker is
        // already cleared by tryClaimPending.
        (void)acknowledgeFrozen(generation);
        return;
    }
    beginCooperativeCompletion(generation, required);
    bool anyFailed = false;
    std::string firstError;
    for (const CooperativeNodeId cn : required) {
        const FlushTarget& target = flushTargets_[cn.value()];
        const DrainResult report =
            shadowFlushEnabled_
                ? target.cooperativeNode->drainShadowGeneration(generation)
                : target.cooperativeNode->drainGeneration(generation);
        if (report.status != DrainStatus::Completed) {
            anyFailed = true;
            if (firstError.empty()) {
                firstError = report.firstError;
            }
        }
        {
            std::lock_guard<std::mutex> lock(flushMutex_);
            flushDrainResolutionWaitNs_ += report.resolutionWaitNs;
        }
        reportCooperativeCompletion(report);  // acks exactly once on all-success
    }
    if (anyFailed) {
        recordFlushFatal(firstError);
        throw std::logic_error(
            "collaborative flush drain failed: " + firstError);
    }
}

namespace {

// Non-temporal chunk copy: NT stores skip the destination
// read-for-ownership (halving copy traffic) and do not evict the writers
// working set from the LLC. The tail below 64B uses ordinary stores.
void copyChunkNonTemporal(void* dst, const void* src, std::size_t bytes) {
    auto* d = static_cast<char*>(dst);
    const auto* s = static_cast<const char*>(src);
    std::size_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + i),
                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i)));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 16),
                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 16)));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 32),
                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 32)));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 48),
                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 48)));
    }
    for (; i < bytes; ++i) d[i] = s[i];
    _mm_sfence();
}

}  // namespace

bool WorkingNode::claimOneShadowChunk() noexcept {
    if (!shadowChunkActive_.load(std::memory_order_acquire)) return false;
    const std::uint32_t count = shadowChunkCount_.load(std::memory_order_acquire);
    // Read-only exhausted gate: writers absorb chunks in a spin loop, so an
    // unconditional fetch_add here was a contended RMW storm on one line
    // long after the job drained (same bug class as the prewarm helper).
    if (shadowNextChunk_.load(std::memory_order_acquire) >= count) {
        return false;
    }
    const std::uint32_t i = shadowNextChunk_.fetch_add(1, std::memory_order_relaxed);
    if (i >= count) return false;
    flushTasksClaimed_.fetch_add(1, std::memory_order_relaxed);
    const ShadowChunk& c = shadowChunks_[i];
#if CHAT_RUNTIME_TESTING
    // Same role as the legacy serialize-task hook: lets a test hold the
    // shadow copy at a chosen chunk (e.g. block the first one).
    if (serializeTaskHook_ != nullptr) {
        serializeTaskHook_(serializeTaskHookContext_,
                           shadowTransportGeneration_, i);
    }
#endif
    copyChunkNonTemporal(c.dst, c.src, c.bytes);
    flushTasksCompleted_.fetch_add(1, std::memory_order_relaxed);
    // Re-read the count at completion: the entry-time load may be stale
    // across a republish, and comparing against it could publish early.
    if (shadowChunksDone_.fetch_add(1, std::memory_order_acq_rel) + 1 ==
        shadowChunkCount_.load(std::memory_order_acquire)) {
        // The replica is drained: publish BEFORE clearing the in-flight flags
        // so a pending-generation observer never sees the flags down without
        // the pending marker set.
        try {
            publishShadowToCNs(shadowTransportGeneration_);
        } catch (...) {
            try {
                recordFlushFatal("shadow flush CN publication failed");
            } catch (...) {
            }
        }
        shadowChunkActive_.store(false, std::memory_order_release);
        serializeInFlight_.store(false, std::memory_order_release);
    }
    return true;
}

void WorkingNode::drainShadowTransport() noexcept {
    while (serializeInFlight_.load(std::memory_order_acquire) &&
           claimOneShadowChunk()) {
    }
}

bool WorkingNode::transportDeltaToShadow(GenerationId generation,
                                         const CacheTable* frozen) {
    // Discover-and-copy form: build the descriptor (ranges + anchor offsets)
    // and the chunk job, then let every writer claim memcpy chunks until the
    // shadow replica drains. The last claimer publishes the descriptor to the
    // routed CNs (publishShadowToCNs) and clears serializeInFlight_.
    serializeInFlight_.store(true, std::memory_order_release);
    const auto stats = frozen->arenaStats();
    const char* arenaBase = static_cast<const char*>(frozen->arenaBaseAddress());
    if (arenaBase == nullptr || stats.capacity == 0) return false;
    if (shadowBase_ != nullptr && stats.capacity > shadowCapacity_) return false;

    DeltaDescriptor& descriptor = shadowDescriptors_[shadowParity_];
    shadowParity_ ^= 1;
    void*& shadowBase = shadowBase_;
    std::size_t& shadowCapacity = shadowCapacity_;
    if (shadowBase == nullptr) {
        shadowCapacity = stats.capacity;
        {
            unsigned long cnNodeMask = 0;
            for (std::size_t sh = 0; sh < shardMap_.shardCount(); ++sh) {
                cnNodeMask |= 1ul << shardMap_
                                  .placement(chat::ShardId(
                                      static_cast<std::uint16_t>(sh)))
                                  .baseNumaNode;
            }
            const int pairedCnNode = shardMap_
                .placement(chat::ShardId(
                    static_cast<std::uint16_t>(config_.node.value())))
                .baseNumaNode;
            shadowBase = allocateShadowArena(shadowCapacity, pairedCnNode,
                                             cnNodeMask);
        }
        if (shadowBase == nullptr) return false;
    }
    descriptor.shadowBase = shadowBase;
    descriptor.sourceArenaBase = arenaBase;
    descriptor.arenaCapacity = stats.capacity;
    descriptor.prebuildCapacity = stats.prebuildCapacity;
    descriptor.workerSliceCapacity = stats.workerSliceCapacity;
    descriptor.prebuildUsed = stats.prebuildUsed;
    descriptor.workerUsed.assign(stats.workerUsed.begin(), stats.workerUsed.end());
    if (descriptor.anchorOffsets.empty()) {
        descriptor.anchorOffsets.assign(32768, ~std::uint64_t{0});
    }
    for (std::uint32_t a = 0; a < 32768; ++a) {
        const ARTPOOL_OLC::TwoBytePrefix p{static_cast<std::uint8_t>(a >> 8),
                                           static_cast<std::uint8_t>(a & 0xFF)};
        const auto handle = frozen->tree().subtreeForPrefix(p);
        if (handle.slot().kind() != ARTPOOL_OLC::SlotKind::Internal) {
            descriptor.anchorOffsets[a] = ~std::uint64_t{0};
            continue;
        }
        const char* subtreePtr =
            static_cast<const char*>(handle.slot().decodeInternal());
        const std::uint64_t off =
            static_cast<std::uint64_t>(subtreePtr - arenaBase);
        // A subtree root outside the arena is a borrowed pool-skeleton
        // node: publish the raw pointer (tagged) instead of a bogus offset.
        descriptor.anchorOffsets[a] =
            off < stats.capacity
                ? off
                : (chat::CooperativeNode::kShadowAnchorRawPointer |
                   reinterpret_cast<std::uint64_t>(subtreePtr));
    }

    shadowTransportGeneration_ = generation;
    shadowTransportEntries_ = frozen->writeCount();
    shadowTransportDescriptor_ = &descriptor;

    // Build the copy chunks (prebuild partition + used worker slices) and
    // publish the discover-and-copy job: writers claim these until drained.
    {
        std::vector<ShadowChunk> chunks;
        const auto appendChunks = [&](const char* src, char* dst, std::size_t bytes) {
            std::size_t off = 0;
            while (off < bytes) {
                const std::size_t n = std::min<std::size_t>(bytes - off, 2ull << 20);
                chunks.push_back({src + off, dst + off, n});
                off += n;
            }
        };
        // The prebuild region is one partition per owned high byte, each
        // with its own cursor: copy partition by partition, not one prefix.
        for (std::size_t p = 0; p < stats.prebuildPartitionUsed.size(); ++p) {
            const std::size_t used = stats.prebuildPartitionUsed[p];
            if (used == 0) continue;
            appendChunks(arenaBase + stats.prebuildPartitionOffsets[p],
                         static_cast<char*>(shadowBase) +
                             stats.prebuildPartitionOffsets[p],
                         used);
        }
        for (std::uint32_t w = 0; w < stats.workerUsed.size(); ++w) {
            const std::size_t used = stats.workerUsed[w];
            if (used == 0) continue;
            const std::size_t off = stats.prebuildCapacity +
                                    static_cast<std::size_t>(w) * stats.workerSliceCapacity;
            appendChunks(arenaBase + off, static_cast<char*>(shadowBase) + off, used);
        }
        // Ablation: CHAT_ABL_NO_SHADOW keeps the descriptor + publish + ack
        // lifecycle but zeroes the actual copy chunks, isolating rotation
        // machinery from transport bandwidth. With zero chunks the
        // last-claimer publish would never fire (serializeInFlight_ would
        // stay set and helpers would spin forever), so publish directly.
        static const bool noShadow =
            std::getenv("CHAT_ABL_NO_SHADOW") != nullptr;
        if (noShadow) {
            chunks.clear();
        }
        if (chunks.empty()) {
            // No transport payload: the ablation, or a generation whose
            // inserts were absorbed entirely by the borrowed pool skeleton
            // (every arena cursor zero). No claim can ever fire, so the
            // last-claimer publish would never happen and the serialize
            // flag would latch. Publish directly, in the same order as the
            // last-chunk path (pending marker before the flag opens).
            publishShadowToCNs(shadowTransportGeneration_);
            shadowChunkActive_.store(false, std::memory_order_release);
            serializeInFlight_.store(false, std::memory_order_release);
            return true;
        }
        if (shadowChunks_.size() < chunks.size()) shadowChunks_.resize(chunks.size());
        for (std::size_t i = 0; i < chunks.size(); ++i) shadowChunks_[i] = chunks[i];
        shadowChunksDone_.store(0, std::memory_order_relaxed);
        shadowChunkCount_.store(static_cast<std::uint32_t>(chunks.size()),
                                std::memory_order_release);
        // Release-publish the claim index AFTER the descriptor writes and
        // the count: a claimer that observes the reset (acquire below)
        // also observes this generation chunk descriptors and count, so it
        // can neither copy a torn descriptor nor complete against a stale
        // count. Claim-side fetch_add RMWs continue the release sequence.
        shadowNextChunk_.store(0, std::memory_order_release);
        shadowChunkActive_.store(true, std::memory_order_release);
    }
    return true;
}

void WorkingNode::publishShadowToCNs(GenerationId generation) {
    // Invoked by the last copy-chunk claimer: the shadow replica is fully
    // drained, so the routed CNs may start merging from it. Publishing any
    // earlier would let a CN read half-copied nodes.
    const DeltaDescriptor* descriptor = shadowTransportDescriptor_;
    CooperativeNode::ShadowRef ref;
    ref.sourceArenaBase = descriptor->sourceArenaBase;
    ref.shadowBase = descriptor->shadowBase;
    ref.arenaCapacity = descriptor->arenaCapacity;
    ref.prebuildCapacity = descriptor->prebuildCapacity;
    ref.workerSliceCapacity = descriptor->workerSliceCapacity;
    ref.prebuildUsed = descriptor->prebuildUsed;
    ref.workerUsed = &descriptor->workerUsed;
    ref.anchorOffsets = descriptor->anchorOffsets.data();
    std::lock_guard<std::mutex> lock(flushMutex_);
    flushOpenCNs_.clear();
    const chat::ShardMap& map = shardMap_;
    for (std::size_t cn = 0; cn < flushTargets_.size(); ++cn) {
        if (flushTargets_[cn].cooperativeNode == nullptr) continue;
        const auto& placement = map.placement(
            chat::ShardId(static_cast<std::uint16_t>(cn)));
        if (placement.workingNode != config_.node) continue;
        flushOpenCNs_.push_back(CooperativeNodeId(static_cast<std::uint16_t>(cn)));
        flushTargets_[cn].cooperativeNode->setShadowForGeneration(generation, ref);
    }
    if (shadowSerializeEnteredNs_ != 0) {
        // Shadow-mode analog of the legacy CN install start delay: from
        // serialize entry to the first CN descriptor publish (when CNs may
        // start merging from the replica).
        const auto nowNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        if (nowNs >= shadowSerializeEnteredNs_) {
            flushCnInstallStartDelayNs_ += nowNs - shadowSerializeEnteredNs_;
        }
    }
    flushLastGeneration_ = generation;
    flushEntries_ += shadowTransportEntries_;
    flushPendingGeneration_.store(generation, std::memory_order_release);
}

void WorkingNode::serializeAndEnqueue(GenerationId generation,
                                      const CacheTable* frozen) {
    const auto serializeEntered = std::chrono::steady_clock::now();
    static const bool genRawLog =
        std::getenv("CHAT_ABL_GEN_RAWART_LOG") != nullptr;
    if (genRawLog) {
        const auto t = frozen->generationInsertTiming();
        const std::uint64_t nowMs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                serializeEntered.time_since_epoch()).count());
        std::fprintf(stderr,
                     "GENRAW wn=%u gen=%llu rawNs=%llu samples=%llu nowMs=%llu\n",
                     static_cast<unsigned>(config_.node.value()),
                     static_cast<unsigned long long>(generation),
                     static_cast<unsigned long long>(t.rawArtNs),
                     static_cast<unsigned long long>(t.samples),
                     static_cast<unsigned long long>(nowMs));
    }
    // The collaborative serialize pins the frozen generation with a lease for
    // the whole tree access (Task 7C semantics): the batch is built from the
    // frozen table, and an acknowledgement must not destroy it mid-serialize.
    // The lease is released on every exit path (RAII).
    const std::optional<FrozenGenerationLease> lease = acquireFrozenGeneration();
    if (!lease || lease->generation() != generation || &lease->table() != frozen) {
        recordFlushFatal("collaborative flush lost the frozen generation lease");
        throw std::logic_error("collaborative flush lost the frozen generation lease");
    }
#if CHAT_RUNTIME_TESTING
    if (serializeStartHook_ != nullptr) {
        serializeStartHook_(serializeStartHookContext_, generation, frozen);
    }
#endif
    if (shadowFlushEnabled_) {
        shadowSerializeEnteredNs_ = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                serializeEntered.time_since_epoch()).count());
        if (!transportDeltaToShadow(generation, frozen)) {
            throw std::logic_error("shadow flush transport failed");
        }
        return;
    }
    // The collaborative job lives in persistent node storage; helpers find it
    // through flushJobAtomic_ and register in activeHelpers before claiming.
    FlushJob* job = nullptr;
    try {
        job = beginFlushJob(frozen);
    } catch (const std::exception& error) {
        recordFlushFatal(error.what());
        throw;
    }

    const auto batchStarted = std::chrono::steady_clock::now();
    // Per-CN progressive batches (R2 streaming handoff): each CN's batch is
    // finalized and enqueued as soon as its contiguous anchor band is fully
    // collected, so CN merge starts after the first band instead of after the
    // whole generation's serialize wall. The flush owner is the ONLY enqueue
    // producer per CN ring (SPSC invariant preserved).
    for (auto& cn : job->cnFlushes) {
        cn.builder = std::make_unique<FlushBatchBuilder>(
            StablePayloadFormat::MaterializedKeyTid, job->generation, 0, 0,
            job->numaNode);
        cn.builder->setSlabPool(&slabPool_);
        cn.builder->enableMaterializedSegments(kFlushSegmentCapacity);
        cn.builder->reserveMaterializedSegments(
            (cn.catalogEnd - cn.catalogBegin) * 2, kFlushSegmentCapacity);
    }
    const auto batchFinished = std::chrono::steady_clock::now();
    job->segmentHeads.assign(job->catalog.size(), Stable::kInvalidSegment);
    job->segmentCounts.assign(job->catalog.size(), 0);
    job->collectOk.assign(job->catalog.size(), 0);
    job->anchorSegmentCounts.assign(job->catalog.size(), 0);
    job->taskNs.assign(job->taskRanges.size(), 0);
    job->taskSegmentCounts.assign(job->taskRanges.size(), 0);
    job->taskErrors.resize(job->catalog.size());
    {
        std::lock_guard<std::mutex> lock(flushMutex_);
        flushOpenCNs_.clear();
    }

    // Two-stage phase publication (see the FlushJob comment for ordering);
    // the owner streams below instead of waiting at the phase barrier.
    job->activePhase.store(3, std::memory_order_relaxed);
    job->taskCount.store(job->taskRanges.size(), std::memory_order_relaxed);
    job->finishedTasks.store(0, std::memory_order_relaxed);
    job->nextTask.store(0, std::memory_order_release);
    job->phaseClosing.store(false, std::memory_order_release);
    const auto pass1Finished = std::chrono::steady_clock::now();

    std::uint64_t firstCnEnqueueNs = 0;
    for (std::size_t cnIndex = 0; cnIndex < job->cnFlushes.size(); ++cnIndex) {
        auto& cn = job->cnFlushes[cnIndex];
        const std::size_t total = cn.catalogEnd - cn.catalogBegin;
        while (cn.collected.load(std::memory_order_acquire) < total) {
            if (!claimOneFlushTask(*job)) {
                _mm_pause();
            }
        }
        finalizeCnFlush(*job, cnIndex, serializeEntered, firstCnEnqueueNs);
    }
    const auto enqueueFinished = std::chrono::steady_clock::now();

    job->phaseClosing.store(true, std::memory_order_release);
    flushSpinUntil(
        [&] { return job->activeHelpers.load(std::memory_order_acquire) == 0; },
        "flush helper phase barrier");

    std::uint64_t segmentAllocNs = 0;
    std::uint64_t payloadTouchedPages = 0;
    std::uint64_t reservedEntries = 0;
    std::uint64_t usedEntries = 0;
    for (auto& cn : job->cnFlushes) {
        if (cn.builder == nullptr) continue;
        const auto diagnostics = cn.builder->materializedSegmentDiagnostics();
        segmentAllocNs += diagnostics.allocationNs;
        payloadTouchedPages += diagnostics.payloadTouchedPages;
        reservedEntries += diagnostics.reservedEntries;
        usedEntries += diagnostics.usedEntries;
    }
    {
        std::lock_guard<std::mutex> lock(flushMutex_);
        flushLastGeneration_ = generation;
        flushSerializePass1Ns_ += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(pass1Finished - batchFinished).count());
        flushSerializePass2Ns_ += 0;
        flushSerializeTasks_ += job->taskRanges.size();
        for (std::size_t index = 0; index < job->taskRanges.size(); ++index) {
            flushSerializeSegments_ += job->taskSegmentCounts[index];
            flushSerializeTaskMaxNs_ = std::max(flushSerializeTaskMaxNs_, job->taskNs[index]);
        }
        const std::uint64_t firstTaskNs =
            job->firstTaskClaimNs.load(std::memory_order_acquire);
        const std::uint64_t lastTaskNs =
            job->lastTaskCompletionNs.load(std::memory_order_acquire);
        if (firstTaskNs != 0 && lastTaskNs >= firstTaskNs) {
            flushSerializeWallNs_ += lastTaskNs - firstTaskNs;
        }
        flushSegmentAllocationNs_ += segmentAllocNs;
        flushSegmentPayloadTouchedPages_ += payloadTouchedPages;
        flushSegmentReservedEntries_ += reservedEntries;
        flushSegmentUsedEntries_ += usedEntries;
        flushBatchBuildNs_ += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(batchFinished - batchStarted).count());
        if (lastTaskNs != 0) {
            const auto enqueueNsSinceEpoch = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    enqueueFinished.time_since_epoch()).count());
            if (enqueueNsSinceEpoch >= lastTaskNs) {
                flushSerializeEnqueueLagNs_ += enqueueNsSinceEpoch - lastTaskNs;
            }
        }
        if (firstCnEnqueueNs != 0) {
            const auto serializeEnteredNs = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    serializeEntered.time_since_epoch()).count());
            if (firstCnEnqueueNs >= serializeEnteredNs) {
                flushCnInstallStartDelayNs_ += firstCnEnqueueNs - serializeEnteredNs;
            }
        }
        if (flushFatal_) {
            throw std::logic_error(flushFatalError_.data());
        }
    }
    // Publish the pending generation only after every CN is opened+closed, so
    // the next owner (or finishPendingFlush) drains a fully-enqueued
    // generation.
    flushPendingGeneration_.store(generation, std::memory_order_release);
}

bool WorkingNode::claimOneFlushTask(FlushJob& job) noexcept {
    if (job.phaseClosing.load(std::memory_order_acquire)) return false;
    job.activeHelpers.fetch_add(1, std::memory_order_acq_rel);
    if (job.phaseClosing.load(std::memory_order_acquire)) {
        job.activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
        return false;
    }
    const std::size_t task = job.nextTask.fetch_add(1, std::memory_order_acq_rel);
    const std::size_t taskCount = job.taskCount.load(std::memory_order_acquire);
    if (task >= taskCount) {
        job.activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
        return false;
    }
    flushTasksClaimed_.fetch_add(1, std::memory_order_relaxed);
    const auto started = std::chrono::steady_clock::now();
    const auto startedNs = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            started.time_since_epoch()).count());
    std::uint64_t first = 0;
    job.firstTaskClaimNs.compare_exchange_strong(
        first, startedNs, std::memory_order_acq_rel, std::memory_order_acquire);
    const FlushJob::TaskRange range = job.taskRanges[task];
    std::uint32_t segmentCount = 0;
    for (std::size_t anchor = range.begin; anchor < range.end; ++anchor) {
        executeFlushTask(job, anchor);
        segmentCount += job.anchorSegmentCounts[anchor];
    }
    job.taskSegmentCounts[task] = segmentCount;
    job.taskNs[task] = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
    job.finishedTasks.fetch_add(1, std::memory_order_acq_rel);
    flushTasksCompleted_.fetch_add(1, std::memory_order_relaxed);
    const auto finished = std::chrono::steady_clock::now();
    const auto finishedNs = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            finished.time_since_epoch()).count());
    job.lastTaskCompletionNs.store(finishedNs, std::memory_order_release);
    job.activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
    return true;
}

void WorkingNode::finalizeCnFlush(FlushJob& job, std::size_t cnIndex,
                                  std::chrono::steady_clock::time_point serializeEntered,
                                  std::uint64_t& firstCnEnqueueNs) {
    FlushJob::CnFlush& cn = job.cnFlushes[cnIndex];
    std::vector<std::uint32_t> catalogOfStable;
    catalogOfStable.reserve(cn.catalogEnd - cn.catalogBegin);
    for (std::size_t index = cn.catalogBegin; index < cn.catalogEnd; ++index) {
        if (job.collectOk[index] == 0) {
            const std::string error = job.taskErrors[index];
            recordFlushFatal("collaborative flush segment collection failed: " + error);
            throw std::logic_error("collaborative flush segment collection failed: " +
                                   error);
        }
        if (job.segmentCounts[index] == 0) continue;
        catalogOfStable.push_back(static_cast<std::uint32_t>(index));
    }
    if (catalogOfStable.empty()) {
        return;  // nothing routed to this CN in this generation
    }

    cn.builder->setStableCount(catalogOfStable.size());
    const std::span<Stable> descriptors = cn.builder->descriptors();
    std::uint64_t entries = 0;
    for (std::size_t stable = 0; stable < catalogOfStable.size(); ++stable) {
        const std::size_t catalogIndex = catalogOfStable[stable];
        const FlushJob::AnchorWork& work = job.catalog[catalogIndex];
        descriptors[stable] = Stable{job.generation, work.shard, work.anchor,
                                     job.segmentCounts[catalogIndex], 0,
                                     job.segmentHeads[catalogIndex],
                                     job.anchorSegmentCounts[catalogIndex]};
        cn.builder->setMaterializedSegmentChain(
            stable, descriptors[stable].segmentHead, descriptors[stable].segmentCount);
        entries += job.segmentCounts[catalogIndex];
    }
    cn.batch = cn.builder->finalize();

    FlushTarget& target = flushTargets_[cn.node.value()];
    if (target.cooperativeNode == nullptr || target.producerEndpoints.empty()) {
        recordFlushFatal("collaborative flush routes to an unconfigured CN");
        throw std::logic_error("collaborative flush routes to an unconfigured CN");
    }
    const auto enqueueStarted = std::chrono::steady_clock::now();
    target.cooperativeNode->openGeneration(job.generation, cn.batch->stables());
    std::size_t lane = 0;
    for (std::size_t stableIndex = 0; stableIndex < cn.batch->stables().size();
         ++stableIndex) {
        InstallTask task;
        task.batch = cn.batch;
        task.stable_index = static_cast<std::uint32_t>(stableIndex);
        task.generation = job.generation;
        task.shard = cn.batch->stables()[stableIndex].shard;
        task.cooperative_node = cn.node;
        task.anchor = cn.batch->stables()[stableIndex].anchor;
        task.sequence = static_cast<std::uint32_t>(stableIndex);
        task.epoch = job.generation;
        for (;;) {
            auto* endpoint = static_cast<CooperativeNode::ProducerEndpoint*>(
                const_cast<void*>(target.producerEndpoints[lane]));
            const EnqueueResult result = endpoint->enqueueInstall(std::move(task));
            if (result == EnqueueResult::Accepted) break;
            if (result != EnqueueResult::RejectedQueueFull) {
                recordFlushFatal("collaborative flush enqueue rejected");
                throw std::logic_error("collaborative flush enqueue rejected");
            }
            _mm_pause();
        }
        lane = (lane + 1) % target.producerEndpoints.size();
    }
    target.cooperativeNode->closeGeneration(job.generation);
    const auto enqueueFinished = std::chrono::steady_clock::now();
    const auto enqueueNs = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(enqueueFinished - enqueueStarted).count());
    if (firstCnEnqueueNs == 0) {
        firstCnEnqueueNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                enqueueStarted.time_since_epoch()).count());
        (void)serializeEntered;
    }
    {
        std::lock_guard<std::mutex> lock(flushMutex_);
        flushEntries_ += entries;
        flushStables_ += catalogOfStable.size();
        flushEnqueueNs_ += enqueueNs;
        flushLanesUsed_ += target.producerEndpoints.size();
        flushOpenCNs_.push_back(cn.node);
    }
}

WorkingNode::FlushJob* WorkingNode::beginFlushJob(const CacheTable* frozen) {
    // Persistent per-cycle storage: the object is reused across generations so
    // helpers can dereference flushJobAtomic_ lock-free (no UAF possible).
    FlushJob* job = flushJobStorage_.get();
    job->tree = &frozen->tree();
    job->generation = frozen->generation();
    job->numaNode = -1;
    job->catalog.clear();
    job->taskRanges.clear();
    job->catalogOfStable.clear();
    job->stableCount = 0;
    job->builder = nullptr;
    job->segmentHeads.clear();
    job->segmentCounts.clear();
    job->collectOk.clear();
    job->anchorSegmentCounts.clear();
    job->taskNs.clear();
    job->taskSegmentCounts.clear();
    job->taskErrors.clear();
    job->activePhase.store(0, std::memory_order_relaxed);
    job->taskCount.store(0, std::memory_order_relaxed);
    job->nextTask.store(0, std::memory_order_relaxed);
    job->finishedTasks.store(0, std::memory_order_relaxed);
    job->activeHelpers.store(0, std::memory_order_relaxed);
    job->phaseClosing.store(true, std::memory_order_relaxed);
    job->firstTaskClaimNs.store(0, std::memory_order_relaxed);
    job->lastTaskCompletionNs.store(0, std::memory_order_relaxed);

    // Anchor catalog (owner only; anchors, never handles). Every owned high
    // byte contributes exactly kFlushAnchorsPerHigh anchors.
    std::size_t ownedHighCount = 0;
    for (std::uint32_t high = 0; high < kFlushMaxHighBytes; ++high) {
        if (frozen->ownsHighByte(static_cast<std::uint8_t>(high))) ++ownedHighCount;
    }
    job->catalog.reserve(ownedHighCount * kFlushAnchorsPerHigh);
    int numaNode = -1;
    for (std::uint32_t high = 0; high < kFlushMaxHighBytes; ++high) {
        if (!frozen->ownsHighByte(static_cast<std::uint8_t>(high))) continue;
        const ShardPlacement& placement =
            shardMap_.route(static_cast<std::uint64_t>(high) << 56);
        if (placement.workingNode != node()) {
            throw std::logic_error(
                "flush ShardMap disagrees with the frozen table's ownership");
        }
        if (numaNode < 0) numaNode = placement.workerNumaNode;
        for (std::uint32_t second = 0; second < kFlushAnchorsPerHigh; ++second) {
            job->catalog.push_back(FlushJob::AnchorWork{
                ArtAnchor{static_cast<std::uint8_t>(high),
                          static_cast<std::uint8_t>(second)},
                placement.shard,
                flushAnchorCapacityHints_[high * kFlushAnchorsPerHigh + second].load(
                    std::memory_order_acquire)});
        }
    }
    job->taskRanges.reserve((job->catalog.size() + kFlushAnchorsPerTask - 1) /
                            kFlushAnchorsPerTask);
    for (std::size_t begin = 0; begin < job->catalog.size();
         begin += kFlushAnchorsPerTask) {
        job->taskRanges.push_back(FlushJob::TaskRange{
            begin, std::min(begin + kFlushAnchorsPerTask, job->catalog.size())});
    }
    // Per-CN bands (contiguous by shard layout; see CnFlush comment).
    job->cnFlushes.clear();
    job->anchorCn.assign(job->catalog.size(), 0);
    for (std::size_t begin = 0; begin < job->catalog.size();) {
        std::size_t end = begin + 1;
        const CooperativeNodeId cn =
            shardMap_.placement(job->catalog[begin].shard).cooperativeNode;
        while (end < job->catalog.size() &&
               shardMap_.placement(job->catalog[end].shard).cooperativeNode == cn) {
            ++end;
        }
        const std::size_t cnIndex = job->cnFlushes.size();
        job->cnFlushes.emplace_back();
        FlushJob::CnFlush& flush = job->cnFlushes.back();
        flush.node = cn;
        flush.catalogBegin = begin;
        flush.catalogEnd = end;
        for (std::size_t index = begin; index < end; ++index) {
            job->anchorCn[index] = static_cast<std::uint32_t>(cnIndex);
        }
        begin = end;
    }
    if (numaNode < 0) {
        // Empty catalog (defense-in-depth; the CacheTable constructor enforces
        // non-empty ownership). Derive the metadata NUMA node from any shard
        // placed on this working node.
        bool placed = false;
        for (std::size_t shard = 0; shard < shardMap_.shardCount(); ++shard) {
            const ShardPlacement& placement =
                shardMap_.placement(ShardId(static_cast<std::uint16_t>(shard)));
            if (placement.workingNode == node()) {
                numaNode = placement.workerNumaNode;
                placed = true;
                break;
            }
        }
        if (!placed) {
            throw std::logic_error(
                "flush ShardMap places no shard on the frozen table's working node");
        }
    }
    job->numaNode = numaNode;
    {
        std::lock_guard<std::mutex> lock(flushMutex_);
        flushJobAtomic_.store(job, std::memory_order_release);
    }
    return job;
}

void WorkingNode::runFlushPhase(FlushJob* job, int phase, std::size_t taskCount) {
    if (taskCount > 0) {
        // Two-stage publication (see the FlushJob comment for the ordering).
        job->activePhase.store(phase, std::memory_order_relaxed);
        job->taskCount.store(taskCount, std::memory_order_relaxed);
        job->finishedTasks.store(0, std::memory_order_relaxed);
        job->nextTask.store(0, std::memory_order_release);
        // The gate is published last. A successful put can observe this
        // release and claim only after every phase field and the claim index
        // have been initialized; publishing it earlier permits a writer to
        // race the reset of nextTask and duplicate a task number.
        job->phaseClosing.store(false, std::memory_order_release);
        executeFlushPhaseTasks(*job);  // the owner works too
        flushSpinUntil(
            [&] {
                return job->finishedTasks.load(std::memory_order_acquire) >=
                       taskCount;
            },
            "flush phase barrier");
        job->phaseClosing.store(true, std::memory_order_release);
        flushSpinUntil(
            [&] { return job->activeHelpers.load(std::memory_order_acquire) == 0; },
            "flush helper phase barrier");
    }
}

void WorkingNode::executeFlushPhaseTasks(FlushJob& job) noexcept {
    // One claimed unit is exactly one anchor (see beginFlushJob for the
    // straggler rationale). Each anchor still writes its own disjoint
    // chain/metadata slot, so this changes scheduling overhead only.
    constexpr std::size_t kClaimChunk = 1;
    for (;;) {
        if (job.phaseClosing.load(std::memory_order_acquire)) {
            return;
        }
        job.activeHelpers.fetch_add(1, std::memory_order_acq_rel);
        if (job.phaseClosing.load(std::memory_order_acquire)) {
            job.activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
            return;
        }
        const std::size_t index =
            job.nextTask.fetch_add(kClaimChunk, std::memory_order_acq_rel);
        if (index >= job.taskCount.load(std::memory_order_acquire)) {
            job.activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
            break;
        }
        // Count only valid grouped task claims. The fetch_add that observes
        // the exhausted sentinel is a worker-probing operation.
        const std::size_t taskCount = job.taskCount.load(std::memory_order_acquire);
        const std::size_t end = std::min(index + kClaimChunk, taskCount);
        for (std::size_t task = index; task < end; ++task) {
            flushTasksClaimed_.fetch_add(1, std::memory_order_relaxed);
            const auto started = std::chrono::steady_clock::now();
            const auto startedNs = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    started.time_since_epoch()).count());
            std::uint64_t first = 0;
            job.firstTaskClaimNs.compare_exchange_strong(
                first, startedNs, std::memory_order_acq_rel,
                std::memory_order_acquire);
            const FlushJob::TaskRange range = job.taskRanges[task];
            std::uint32_t segmentCount = 0;
            for (std::size_t anchor = range.begin; anchor < range.end; ++anchor) {
                executeFlushTask(job, anchor);
                segmentCount += job.anchorSegmentCounts[anchor];
            }
            job.taskSegmentCounts[task] = segmentCount;
            job.taskNs[task] = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - started).count());
            const auto finished = std::chrono::steady_clock::now();
            const auto finishedNs = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    finished.time_since_epoch()).count());
            job.lastTaskCompletionNs.store(finishedNs, std::memory_order_release);
        }
        // Publish the grouped task after all of its anchor slots are complete.
        job.finishedTasks.fetch_add(end - index, std::memory_order_acq_rel);
        flushTasksCompleted_.fetch_add(end - index, std::memory_order_relaxed);
        job.activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void WorkingNode::executeFlushTask(FlushJob& job, std::size_t index) noexcept {
    try {
    if (job.activePhase.load(std::memory_order_acquire) != 3) return;
    const FlushJob::AnchorWork& work = job.catalog[index];
#if CHAT_RUNTIME_TESTING
    if (serializeTaskHook_ != nullptr) {
        serializeTaskHook_(serializeTaskHookContext_, job.generation, index);
    }
#endif
    const ARTPOOL_OLC::NodeHandle handle = job.tree->subtreeForPrefix(
        ARTPOOL_OLC::TwoBytePrefix{work.anchor.high, work.anchor.second});
    SegmentCollectContext context{
        job.cnFlushes[job.anchorCn[index]].builder.get(), Stable::kInvalidSegment,
        Stable::kInvalidSegment, Stable::kInvalidSegment,
        work.initialSegmentCapacity};
    const bool complete = job.tree->collectFrozenLeavesIntoSegments(
        handle, &provideMaterializedSegment, &commitMaterializedSegment, &context);
    // Every new segment starts with next == kInvalidSegment.  The commit
    // callback links a predecessor when a second segment is needed, so the
    // final tail is already terminated and needs no extra metadata write.
    job.segmentHeads[index] = context.head;
    job.segmentCounts[index] = static_cast<std::uint32_t>(context.entries);
    job.collectOk[index] = complete ? 1 : 0;
    job.anchorSegmentCounts[index] = context.segmentCount;
    const std::size_t hintIndex =
        static_cast<std::size_t>(work.anchor.high) * kFlushAnchorsPerHigh + work.anchor.second;
    auto previous = flushAnchorCapacityHints_[hintIndex].load(std::memory_order_relaxed);
    const auto observed = static_cast<std::uint32_t>(std::min<std::size_t>(
        context.entries, std::numeric_limits<std::uint32_t>::max()));
    for (;;) {
        const auto desired = nextAnchorCapacityHint(previous, observed);
        if (flushAnchorCapacityHints_[hintIndex].compare_exchange_weak(
                previous, desired, std::memory_order_release, std::memory_order_relaxed)) {
            break;
        }
    }
    } catch (...) {
        job.collectOk[index] = 0;
        try {
            throw;
        } catch (const std::exception& error) {
            job.taskErrors[index] = error.what();
        } catch (...) {
            job.taskErrors[index] = "unknown exception";
        }
    }
    // Counted on both success and failure: a CN's band is "fully processed"
    // when every anchor reported; finalizeCnFlush re-checks collectOk.
    job.cnFlushes[job.anchorCn[index]].collected.fetch_add(
        1, std::memory_order_release);
}

void WorkingNode::recordFlushFatal(std::string_view error) {
    flushFatal_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(flushMutex_);
    const std::size_t bounded =
        std::min(error.size(), flushFatalError_.size() - 1);
    std::copy_n(error.data(), bounded, flushFatalError_.data());
    flushFatalError_[bounded] = '\0';
}

WorkingNode::FlushStats WorkingNode::flushStats() const noexcept {
    // The owner-written fields are read under flushMutex_; the task counters
    // are atomic (written by every joining writer).
    std::lock_guard<std::mutex> lock(flushMutex_);
    FlushStats result;
    result.lastFlushedGeneration = flushLastGeneration_;
    result.entriesFlushed = flushEntries_;
    result.stablesFlushed = flushStables_;
    result.tasksClaimed = flushTasksClaimed_.load(std::memory_order_relaxed);
    result.tasksCompleted = flushTasksCompleted_.load(std::memory_order_relaxed);
    result.lanesUsed = flushLanesUsed_;
    result.flushCycles = flushCycles_;
    result.rotationNs = flushRotationNs_;
    result.replacementBuildNs = flushReplacementBuildNs_;
    result.replacementTaskCount = flushReplacementTaskCount_;
    result.replacementTasksCompleted = flushReplacementTasksCompleted_;
    result.replacementTasksFailed = flushReplacementTasksFailed_;
    result.replacementMaxTaskNs = flushReplacementMaxTaskNs_;
    result.replacementHelperThreads = flushReplacementHelperThreads_;
    result.stateCloseNs = flushStateCloseNs_;
    result.activePublishNs = flushActivePublishNs_;
    result.quiescenceNs = flushQuiescenceNs_;
    result.quiescenceSpinRounds = flushQuiescenceSpinRounds_;
    result.serializeStartDelayNs = flushSerializeStartDelayNs_;
    result.serializeEnqueueNs = flushSerializeEnqueueNs_;
    result.rotationInFlightNs = flushRotationInFlightNs_;
    result.serializeInFlightNs = flushSerializeInFlightNs_;
    result.writerReleaseNs = flushWriterReleaseNs_;
    result.inlineClaims = flushInlineClaims_.load(std::memory_order_relaxed);
    result.inlineClaimTasks =
        flushInlineClaimTasks_.load(std::memory_order_relaxed);
    result.inlineClaimNs = flushInlineClaimNs_.load(std::memory_order_relaxed);
    result.slabPoolHits = slabPool_.hits();
    result.slabPoolMisses = slabPool_.misses();
    result.serializeBackgroundNs = flushSerializeBackgroundNs_;
    result.cnInstallStartDelayNs = flushCnInstallStartDelayNs_;
    result.serializePass1Ns = flushSerializePass1Ns_;
    result.serializePass2Ns = flushSerializePass2Ns_;
    result.serializeTasks = flushSerializeTasks_;
    result.serializeSegments = flushSerializeSegments_;
    result.segmentAllocationNs = flushSegmentAllocationNs_;
    result.segmentPayloadTouchedPages = flushSegmentPayloadTouchedPages_;
    result.segmentReservedEntries = flushSegmentReservedEntries_;
    result.segmentUsedEntries = flushSegmentUsedEntries_;
    result.serializeTaskMaxNs = flushSerializeTaskMaxNs_;
    result.serializeWallNs = flushSerializeWallNs_;
    result.serializeEnqueueLagNs = flushSerializeEnqueueLagNs_;
    result.batchBuildNs = flushBatchBuildNs_;
    result.enqueueNs = flushEnqueueNs_;
    result.drainAckNs = flushDrainAckNs_;
    result.drainResolutionWaitNs = flushDrainResolutionWaitNs_;
    result.ackGraceNs = flushAckGraceNs_;
    result.drainInCycleNs = flushDrainInCycleNs_;
    result.drainFinalNs = flushDrainFinalNs_;
    result.ackGraceSpinNs = flushAckGraceSpinNs_;
    result.ackSkeletonRetireNs = flushAckSkeletonRetireNs_;
    result.ackOwnerResetNs = flushAckOwnerResetNs_;
    result.wrongGenerationWrites =
        wrongGenerationWrites_.load(std::memory_order_relaxed);
    result.arenaPoolReuse = arenaPoolReuse_.load(std::memory_order_relaxed);
    result.arenaPoolFills = arenaPoolFills_.load(std::memory_order_relaxed);
    result.arenaPoolMisses = arenaPoolMisses_.load(std::memory_order_relaxed);
    result.skelPoolHits = skelPoolHits_.load(std::memory_order_relaxed);
    result.skelPoolMisses = skelPoolMisses_.load(std::memory_order_relaxed);
    result.prewarmSkeletonSkips =
        prewarmSkeletonSkips_.load(std::memory_order_relaxed);
    const auto putSamples = gPutTimingSamples.load(std::memory_order_relaxed);
    const auto putNs = gPutTotalNs.load(std::memory_order_relaxed);
    const auto raw = CacheTable::insertTimingStats();
    if (putSamples != 0) {
        // The driver samples one operation per 1024 puts per writer. Scale the
        // sampled sums to the full operation count for a wall-clock attribution.
        result.putTotalNs = putNs * (kPutTimingSampleMask + 1);
        result.rawArtNs = raw.rawArtNs * (kPutTimingSampleMask + 1);
    }
    result.putTimingSamples = putSamples;
    return result;
}

void WorkingNode::resetPutTimingStats() noexcept {
    gPutTotalNs.store(0, std::memory_order_relaxed);
    gPutTimingSamples.store(0, std::memory_order_relaxed);
    CacheTable::resetInsertTimingStats();
}

std::optional<Value> WorkingNode::lookupDirect(Key key,
                                               WorkerContext& worker) const {
#if CHAT_DEBUG_CONTEXT_CHECKS
    checkContext(worker);
#endif
    // The readiness gate and the CN pointer resolution come before ANY
    // active/frozen probe: an unconfigured registry throws even for a key
    // that would hit the active or the frozen table.
    if (!readRegistryReady_.load(std::memory_order_acquire))
        throw std::logic_error("WorkingNode read registry is not configured");
    if (key < 0)
        throw std::invalid_argument("lookup key is outside the non-negative domain");

    const ShardPlacement& placement =
        shardMap_.route(static_cast<std::uint64_t>(key));
    if (placement.workingNode != node())
        throw std::invalid_argument("lookup key routes to a different WorkingNode");
    const std::size_t index = placement.cooperativeNode.value();
    if (index >= readRegistry_.size() || readRegistry_[index] == nullptr)
        throw std::logic_error("configured registry lacks routed CooperativeNode");
    const CooperativeNode* const cn = readRegistry_[index];

    // Fixed recency: active shadows frozen, frozen shadows Base.
    if (std::optional<Value> hit = probePublished(active_, key, worker)) return hit;
    if (std::optional<Value> hit = probeFrozenTransient(key, worker)) return hit;
    return cn->lookupBaseRouted(key);
}

void WorkingNode::lookupDirectBatch(
    std::span<const Key> keys,
    std::span<std::optional<Value>> results,
    WorkerContext& worker) const {
    if (!readRegistryReady_.load(std::memory_order_acquire))
        throw std::logic_error("WorkingNode read registry is not configured");
    if (keys.size() != results.size())
        throw std::invalid_argument("direct-read batch input/output length mismatch");
    for (std::size_t i = 0; i < keys.size(); ++i)
        results[i] = lookupDirect(keys[i], worker);
}

void WorkingNode::validateDelegatedReadAdmission() const {
    if (!readRegistryReady_.load(std::memory_order_acquire))
        throw std::logic_error("WorkingNode read registry is not configured");
}

std::optional<Value> WorkingNode::lookupDelegatedLocalReady(
    Key key, WorkerContext& worker) const {
    // DelegatedReader acquired registry readiness once before dispatch. The
    // routed CN and key ownership remain per-key checks and still precede
    // this key's first active/frozen probe.
    if (key < 0)
        throw std::invalid_argument("lookup key is outside the non-negative domain");
    const ShardPlacement& placement =
        shardMap_.route(static_cast<std::uint64_t>(key));
    if (placement.workingNode != node())
        throw std::invalid_argument("lookup key routes to a different WorkingNode");
    const std::size_t index = placement.cooperativeNode.value();
    if (index >= readRegistry_.size() || readRegistry_[index] == nullptr)
        throw std::logic_error("configured registry lacks routed CooperativeNode");

    if (std::optional<Value> hit = probePublished(active_, key, worker)) return hit;
    return probeFrozenTransient(key, worker);
}

std::optional<Value> WorkingNode::probeActiveLocalReady(
    Key key, WorkerContext& worker) const {
    if (key < 0)
        throw std::invalid_argument("lookup key is outside the non-negative domain");
    const ShardPlacement& placement =
        shardMap_.route(static_cast<std::uint64_t>(key));
    if (placement.workingNode != node())
        throw std::invalid_argument("lookup key routes to a different WorkingNode");
    return probePublished(active_, key, worker);
}

std::optional<Value> WorkingNode::probeFrozenPinned(
    const CacheTable* table, Key key) const noexcept {
    if (table == nullptr || !table->possiblyContains(key)) {
        return std::nullopt;
    }
    return probeTree(table, key);
}

RotateStatus WorkingNode::tryFreezeAndRotate(FrozenGenerationView& out) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    std::unique_ptr<CacheTable> replacement;
    try {
#ifdef CHAT_ABL_NO_FRONTIER
        // Ablation: no generational frontier reuse - always rebuild the
        // routing structure from scratch for this generation.
        chat::SkeletonPool::Copy *skel = nullptr;
#else
        chat::SkeletonPool::Copy *skel = skeletonPool_.tryAcquire();
        if (skel != nullptr) {
            skelPoolHits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            skelPoolMisses_.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        NumaArena* pooledArena =
            checkoutArena(makeTableConfig(nextGenerationId_));
        if (skel != nullptr) {
            replacement = CacheTable::makeWithPooledArena(
                makeTableConfig(nextGenerationId_), false, skel->root,
                nullptr, skel, pooledArena);
        } else {
            replacement = CacheTable::makeWithPooledArena(
                makeTableConfig(nextGenerationId_), false, nullptr, nullptr,
                nullptr, pooledArena);
        }
    } catch (const std::exception&) {
        return RotateStatus::ReplacementAllocationFailed;
    }
    return publishReplacement(active_.load(std::memory_order_acquire),
                              std::move(replacement), started, nullptr, out);
}

void WorkingNode::prewarmReplacement() noexcept {
    if (prewarmedFor_.load(std::memory_order_acquire) ==
        nextGenerationId_) {
        return;  // this next generation already has its prewarm job
    }
    bool expected = false;
    if (!replacementBuildInProgress_.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel)) {
        return;  // a build (prewarm or flush-cycle) is already in progress
    }
    struct GateGuard {
        std::atomic<bool>* flag;
        ~GateGuard() { flag->store(false, std::memory_order_release); }
    } gate{&replacementBuildInProgress_};
    ReplacementJob* job = replacementJobStorage_.get();
    job->expectedActive = active_.load(std::memory_order_acquire);
    job->nextTask.store(0, std::memory_order_relaxed);
    job->completedTasks.store(0, std::memory_order_relaxed);
    job->activeHelpers.store(0, std::memory_order_relaxed);
    job->peakHelpers.store(0, std::memory_order_relaxed);
    job->maxTaskNs.store(0, std::memory_order_relaxed);
    job->failedTasks.store(0, std::memory_order_relaxed);
    job->failed.store(false, std::memory_order_relaxed);
    try {
#ifdef CHAT_ABL_NO_FRONTIER
        chat::SkeletonPool::Copy* skel = nullptr;
#else
        chat::SkeletonPool::Copy* skel = skeletonPool_.tryAcquire();
        if (skel != nullptr) {
            skelPoolHits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            skelPoolMisses_.fetch_add(1, std::memory_order_relaxed);
            prewarmSkeletonSkips_.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        if (skel == nullptr) {
            // Skeleton-pool miss: do NOT spread the 136 MB from-scratch
            // skeleton build over the timed window via helper tasks. Skip
            // prewarming this generation; the flush cycle builds inline as
            // before. Only the first generations miss, until the pool
            // receives its first recycled copy.
            return;
        }
        NumaArena* pooledArena =
            checkoutArena(makeTableConfig(nextGenerationId_));
        {
            job->replacement = CacheTable::makeWithPooledArena(
                makeTableConfig(nextGenerationId_), false, skel->root,
                nullptr, skel, pooledArena);
            job->taskCount = 0;
        }
    } catch (...) {
        return;  // gate releases the flag; the flush cycle builds inline
    }
    job->startedAt = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(flushMutex_);
        if (replacementJobAtomic_.load(std::memory_order_acquire) == nullptr &&
            active_.load(std::memory_order_acquire) == job->expectedActive) {
            replacementJobAtomic_.store(job, std::memory_order_release);
            prewarmedFor_.store(nextGenerationId_,
                                std::memory_order_release);
        }
    }
    // Helpers (budgeted in putImpl) and the flush cycle finish the tasks.
}

RotateStatus WorkingNode::buildReplacementCollaboratively(
    FrozenGenerationView& out) {
    bool expected = false;
    if (!replacementBuildInProgress_.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel)) {
        return RotateStatus::RotationInProgress;
    }
    struct GateGuard {
        std::atomic<bool>* flag;
        ~GateGuard() { flag->store(false, std::memory_order_release); }
    } gate{&replacementBuildInProgress_};

    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    // Adopt a prewarmed job (half-full trigger) when it targets the current
    // active generation: finish whatever is left instead of rebuilding.
    if (ReplacementJob* prewarmed =
            replacementJobAtomic_.load(std::memory_order_acquire)) {
        if (prewarmed->expectedActive ==
                active_.load(std::memory_order_acquire) &&
            prewarmed->replacement != nullptr) {
            executeReplacementTasks(*prewarmed,
                                    std::numeric_limits<std::size_t>::max());
            flushSpinUntil(
                [&] {
                    return prewarmed->completedTasks.load(
                               std::memory_order_acquire) ==
                           prewarmed->taskCount;
                },
                "replacement tasks");
            flushSpinUntil(
                [&] {
                    return prewarmed->activeHelpers.load(
                               std::memory_order_acquire) == 0;
                },
                "replacement helpers");
            replacementJobAtomic_.store(nullptr, std::memory_order_release);
            if (prewarmed->failed.load(std::memory_order_acquire)) {
                return RotateStatus::ReplacementAllocationFailed;
            }
            return publishReplacement(prewarmed->expectedActive,
                                      std::move(prewarmed->replacement),
                                      prewarmed->startedAt, prewarmed, out);
        }
    }
    // Persistent per-cycle storage (see beginFlushJob for the rationale).
    ReplacementJob* job = replacementJobStorage_.get();
    job->startedAt = started;
    job->expectedActive = active_.load(std::memory_order_acquire);
    job->nextTask.store(0, std::memory_order_relaxed);
    job->completedTasks.store(0, std::memory_order_relaxed);
    job->activeHelpers.store(0, std::memory_order_relaxed);
    job->peakHelpers.store(0, std::memory_order_relaxed);
    job->maxTaskNs.store(0, std::memory_order_relaxed);
    job->failedTasks.store(0, std::memory_order_relaxed);
    job->failed.store(false, std::memory_order_relaxed);
    try {
#ifdef CHAT_ABL_NO_FRONTIER
        // Ablation: no generational frontier reuse - always rebuild.
        chat::SkeletonPool::Copy *skel = nullptr;
#else
        chat::SkeletonPool::Copy *skel = skeletonPool_.tryAcquire();
        if (skel != nullptr) {
            skelPoolHits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            skelPoolMisses_.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        NumaArena* pooledArena =
            checkoutArena(makeTableConfig(nextGenerationId_));
        if (skel != nullptr) {
            job->replacement = CacheTable::makeWithPooledArena(
                makeTableConfig(nextGenerationId_), false, skel->root,
                nullptr, skel, pooledArena);
            job->taskCount = 0;  // adopted pool skeleton: nothing to build
        } else {
            job->replacement = CacheTable::makeWithPooledArena(
                makeTableConfig(nextGenerationId_), true, nullptr, nullptr,
                nullptr, pooledArena);
#ifdef CHAT_ABL_NO_PREBUILD
            job->taskCount = 0;  // from-zero replacement: nothing to prebuild
#else
            job->taskCount = job->replacement->prebuildTaskCount();
#endif
        }
    } catch (const std::exception&) {
        return RotateStatus::ReplacementAllocationFailed;
    }
    {
        std::lock_guard<std::mutex> lock(flushMutex_);
        replacementJobAtomic_.store(job, std::memory_order_release);
    }
    executeReplacementTasks(*job, std::numeric_limits<std::size_t>::max());
    flushSpinUntil(
        [&] {
            return job->completedTasks.load(std::memory_order_acquire) ==
                   job->taskCount;
        },
        "replacement tasks");
    flushSpinUntil(
        [&] { return job->activeHelpers.load(std::memory_order_acquire) == 0; },
        "replacement helpers");
    replacementJobAtomic_.store(nullptr, std::memory_order_release);
    if (job->failed.load(std::memory_order_acquire)) {
        return RotateStatus::ReplacementAllocationFailed;
    }
    return publishReplacement(job->expectedActive, std::move(job->replacement),
                              job->startedAt, job, out);
}

void WorkingNode::executeReplacementTasks(ReplacementJob& job,
                                             std::size_t budget) noexcept {
    const std::size_t active =
        job.activeHelpers.fetch_add(1, std::memory_order_acq_rel) + 1;
    std::size_t observed = job.peakHelpers.load(std::memory_order_relaxed);
    while (active > observed &&
           !job.peakHelpers.compare_exchange_weak(
               observed, active, std::memory_order_relaxed)) {}
    std::size_t done = 0;
    for (;;) {
        if (done >= budget) break;
        const std::size_t task =
            job.nextTask.fetch_add(1, std::memory_order_acq_rel);
        if (task >= job.taskCount) break;
        const auto started = std::chrono::steady_clock::now();
        try {
#if CHAT_RUNTIME_TESTING
            if (replacementTaskHook_ != nullptr) {
                replacementTaskHook_(replacementTaskHookContext_, task);
            }
#endif
            job.replacement->buildPrebuildTask(task);
        } catch (...) {
            job.failed.store(true, std::memory_order_release);
            job.failedTasks.fetch_add(1, std::memory_order_relaxed);
        }
        const auto elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started).count());
        std::uint64_t max = job.maxTaskNs.load(std::memory_order_relaxed);
        while (elapsed > max && !job.maxTaskNs.compare_exchange_weak(
                                    max, elapsed, std::memory_order_relaxed)) {}
        ++done;
        job.completedTasks.fetch_add(1, std::memory_order_release);
    }
    job.activeHelpers.fetch_sub(1, std::memory_order_acq_rel);
}

RotateStatus WorkingNode::publishReplacement(
    CacheTable* expectedActive, std::unique_ptr<CacheTable> replacement,
    std::chrono::steady_clock::time_point started, const ReplacementJob* job,
    FrozenGenerationView& out) {
    using Clock = std::chrono::steady_clock;
    const auto nanos = [](Clock::time_point a, Clock::time_point b) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
    };
    const auto ready = Clock::now();
    std::unique_lock<std::mutex> lock(rotationMutex_, std::try_to_lock);
    if (!lock.owns_lock()) return RotateStatus::RotationInProgress;
    if (frozen_.load(std::memory_order_acquire) != nullptr)
        return RotateStatus::FrozenGenerationPending;
    CacheTable* oldActive = active_.load(std::memory_order_acquire);
    if (oldActive != expectedActive) return RotateStatus::RotationInProgress;

    const auto closeBegin = Clock::now();
    const bool won = oldActive->beginClosing();
    assert(won && "the single rotation thread must win the freeze CAS");
    (void)won;
    const auto closed = Clock::now();
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::CLOSE, oldActive->generation(), oldActive);
#endif
    // Move ownership before exposing either raw pointer. The old table stays
    // visible as the read-side frozen source while it is Closing; lease and
    // serialization entry points still require the later Frozen state.
    frozenOwner_ = std::move(activeOwner_);
    frozenForScan_.store(frozenOwner_.get(), std::memory_order_release);
    activeOwner_ = std::move(replacement);
    frozen_.store(oldActive, std::memory_order_release);
    const auto activePublishBegin = Clock::now();
    active_.store(activeOwner_.get(), std::memory_order_release);
    const auto activePublished = Clock::now();
    oldActive->waitForQuiescence();
    const auto quiescent = Clock::now();
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::QUIESCED, oldActive->generation(), oldActive);
#endif
    oldActive->markFrozen();
    const auto frozen = Clock::now();
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::FROZEN, oldActive->generation(), oldActive);
#endif
    wrongGenerationWrites_.fetch_add(oldActive->protocolViolations(),
                                     std::memory_order_relaxed);
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::PIN_FAIL, 8000 + nextGenerationId_, activeOwner_.get());
#endif
    ++nextGenerationId_;
    lastRotationTimings_ = RotationPhaseTimings{
        nanos(started, ready), nanos(started, ready),
        nanos(closeBegin, closed), nanos(activePublishBegin, activePublished),
        nanos(activePublished, quiescent), oldActive->quiescenceSpinRounds(),
        // Serialize starts immediately after publishReplacement returns. This
        // offset captures the publish-first visibility window, including the
        // quiescence scan and the Quiescent -> Frozen publication.
        nanos(activePublished, frozen),
        nanos(started, frozen),
        job == nullptr ? 0 : job->taskCount,
        job == nullptr ? 0 : job->completedTasks.load(std::memory_order_relaxed),
        job == nullptr ? 0 : job->failedTasks.load(std::memory_order_relaxed),
        job == nullptr ? 0 : job->maxTaskNs.load(std::memory_order_relaxed),
        job == nullptr ? 0 : job->peakHelpers.load(std::memory_order_relaxed)};
    out = FrozenGenerationView{oldActive->generation(), oldActive};
    return RotateStatus::Rotated;
}

std::optional<FrozenGenerationLease> WorkingNode::acquireFrozenGeneration() {
    // Fast path: no frozen generation exists, so there is nothing to lease
    // and no need to serialize with rotation/acknowledgement. The scan
    // caller separately validates the Closing window via frozenForTesting.
    if (frozenForScan_.load(std::memory_order_acquire) == nullptr) {
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lock(rotationMutex_);
    if (frozenOwner_ == nullptr ||
        frozenOwner_->state() != CacheTableState::Frozen) {
        return std::nullopt;
    }
    // The increment stays under the rotation mutex: acknowledgement holds
    // the mutex across its grace-period waits, so it can never observe a
    // stale zero between confirming the owned frozen pointer and this
    // increment. Decrements (lease destructors) are lock-free and may race
    // with it, hence an atomic counter rather than a plain one.
    frozenLeaseCount_.fetch_add(1, std::memory_order_acq_rel);
    return FrozenGenerationLease(this, frozenOwner_->generation(), frozenOwner_.get());
}

void WorkingNode::releasePin(WorkerContext& ctx) const noexcept {
    if (ctx.node_ != this || ctx.pinned_ == nullptr) {
        return;
    }
    readerSlots_[ctx.worker_].pinned.store(nullptr, std::memory_order_release);
    ctx.pinned_ = nullptr;
}



void WorkingNode::retirePooledSkeleton(const CacheTable *retired,
                                       chat::SkeletonPool::Copy *skel) noexcept {
    using namespace ARTPOOL_OLC;
    // Occupancy-driven byte-2 deepening: the hot signal is the number of
    // occupied child slots per first-byte branch, read from skeleton nodes
    // only (the retired generation's subtrees die with its arena and are
    // never walked - no traversal interference on the ack path).
    for (std::uint32_t b = 0; b < chat::SkeletonPool::kL1Count; ++b) {
        N256 *node = skel->l1 + b;
        // Occupancy signal first (read-only scan over the 256 slots),
        // then one SIMD memset to null the whole child array - the slot
        // content is dead by contract, so per-slot stores are pure waste.
        std::uint32_t occupied = 0;
        std::uint32_t deepChildIdx[256];
        std::uint32_t deepChildCount = 0;
        for (std::size_t j = 0; j < 256; ++j) {
            const InlineChildSlot slot = loadSlotRelaxed(node->children[j]);
            if (slot.kind() == SlotKind::Null) continue;
            bool counts = true;
            if (slot.kind() == SlotKind::Internal) {
                N *child = static_cast<N *>(slot.decodeInternal());
                auto *regionLo = static_cast<std::byte *>(skel->deepRegion);
                auto *regionHi = regionLo + skel->deepBytes;
                if (static_cast<std::byte *>(static_cast<void *>(child)) >=
                        regionLo &&
                    static_cast<std::byte *>(static_cast<void *>(child)) <
                        regionHi) {
                    // Always recycle the prebuilt chunk (leak contract),
                    // but only count it as occupied when it actually
                    // received content: an empty prebuilt N256 must not
                    // keep a cold branch deepened forever.
                    deepChildIdx[deepChildCount++] = static_cast<std::uint32_t>(j);
                    counts = static_cast<N256 *>(child)->exactCount.load(
                                 std::memory_order_relaxed) != 0;
                }
            }
            if (counts) ++occupied;
        }
        for (std::uint32_t d = 0; d < deepChildCount; ++d) {
            auto *deepNode = static_cast<N256 *>(
                loadSlotRelaxed(node->children[deepChildIdx[d]])
                    .decodeInternal());
            // Recycle the byte-2 chunk: deepenBranch placement-news every
            // chunk it hands out (the N256 ctor re-zeroes all 256 slots),
            // so no clearing is needed before returning it to the arena.
            skeletonPool_.deepFree(skel, deepNode);
        }
        std::memset(node->children, 0, sizeof(node->children));
        node->exactCount.store(0, std::memory_order_relaxed);
        skel->branchCounts[b] = occupied;
    }

    // Rebuild the byte-2 level for branches that stayed hot. Every deep
    // chunk was already recycled by the clearing pass above (the L1 slots
    // are all Null now), so a cooled branch needs no retire work: its
    // chunks are back in the freelist by construction.
    constexpr std::uint32_t kDeepenOccupancy = 48;
    for (std::uint32_t b = 0; b < chat::SkeletonPool::kL1Count; ++b) {
#ifdef CHAT_FRONTIER_FIXED
        // F1 ablation variant (fixed frontier reuse): rebuild the byte-2
        // level for EVERY branch unconditionally (fixed fully-deepened
        // shape) instead of the occupancy-driven adaptive decision. The
        // occupancy scan, chunk recycling and slot clearing above still
        // run unchanged (they are required maintenance).
        skeletonPool_.deepenBranch(skel, b);
#else
        if (skel->branchCounts[b] >= kDeepenOccupancy) {
            skeletonPool_.deepenBranch(skel, b);
        }
#endif
    }
}

bool WorkingNode::acknowledgeFrozen(GenerationId generation) {
    const auto ackEntered = std::chrono::steady_clock::now();
    struct AckTimerGuard {
        WorkingNode* self;
        std::chrono::steady_clock::time_point started;
        ~AckTimerGuard() {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started).count();
            std::lock_guard<std::mutex> lock(self->flushMutex_);
            self->flushAckGraceNs_ += static_cast<std::uint64_t>(ns);
        }
    } ackTimer{this, ackEntered};
    std::lock_guard<std::mutex> lock(rotationMutex_);
    CacheTable* retired = frozen_.load(std::memory_order_acquire);
    if (retired == nullptr || retired->generation() != generation) {
        return false;
    }
    frozen_.store(nullptr, std::memory_order_seq_cst);  // unpublish first
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::UNPUBLISH, generation, retired);
#endif
    // Reader grace period: no worker slot may reference the retired table
    // before it is destroyed.
    for (;;) {
        bool pinned = false;
        for (std::uint32_t worker = 0; worker < config_.workerCount; ++worker) {
            const CacheTable* observedSlot =
                readerSlots_[worker].pinned.load(std::memory_order_seq_cst);
#if defined(CHAT_WN_LIFECYCLE_TRACE)
            if (observedSlot != nullptr) {
                chat_trace::log(chat_trace::OOS_RETRY, 1000 + worker, observedSlot);
            }
#endif
            if (observedSlot == retired) {
                pinned = true;
                break;
            }
            const CacheTable* observedScanSlot =
                scanFrozenReaderSlots_[worker].pinned.load(
                    std::memory_order_seq_cst);
            if (observedScanSlot == retired) {
                pinned = true;
                break;
            }
        }
        if (!pinned) {
            break;
        }
        _mm_pause();
    }
    // Lease grace period: Task 7C serialization may still hold leases on the
    // retired table. Lease destructors never take rotationMutex_ (which this
    // thread holds across the wait) — they only decrement the counter — so
    // this spin terminates when the last lease is released.
    while (frozenLeaseCount_.load(std::memory_order_acquire) != 0) {
        _mm_pause();
    }
    {
        const auto ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - ackEntered).count());
        std::lock_guard<std::mutex> lock(flushMutex_);
        flushAckGraceSpinNs_ += ns;
    }
    // Deferred retire: the foreground path ends here. The retire pass
    // (skeleton maintenance, shell teardown, arena checkin) runs on the
    // retire worker; the arena is checked in only after that pass.
    {
        std::lock_guard<std::mutex> lock(retireMutex_);
        retireQueue_.push_back(std::move(frozenOwner_));
        frozenForScan_.store(nullptr, std::memory_order_release);
    }
    retireCv_.notify_one();
    return true;
}

void WorkingNode::retainCompletionErrorLocked(std::string_view error) noexcept {
    // completionMutex_ held by the caller; bounded copy, no allocation.
    const std::size_t bounded =
        std::min(error.size(), completion_.firstError.size() - 1);
    std::copy_n(error.data(), bounded, completion_.firstError.data());
    completion_.firstError[bounded] = '\0';
}

void WorkingNode::beginCooperativeCompletion(
    GenerationId generation, std::span<const CooperativeNodeId> required) {
    std::lock_guard<std::mutex> lock(completionMutex_);
    // A prior acknowledgement whose result was never recorded (still inside
    // acknowledgeFrozen) blocks every new tracker: the report path publishes
    // ackAttempted under this mutex before the ack call, so an in-flight ack
    // is always observed here.
    if (completion_.ackAttempted && !completion_.acknowledged && !completion_.failed) {
        throw std::logic_error(
            "cooperative completion acknowledgement still in flight");
    }
    // Driver-serialized lifecycle: no aggregate ack can start or unpublish
    // the frozen generation while this mutex is held (see above), so this
    // load cannot race the retirement it checks against.
    const CacheTable* frozen = frozen_.load(std::memory_order_acquire);
    if (frozen == nullptr || frozen->generation() != generation) {
        throw std::logic_error(
            "cooperative completion generation is not the frozen generation");
    }
    if (completion_.requiredCount != 0 && completion_.generation == generation) {
        throw std::logic_error(
            "cooperative completion tracker already begun for this generation");
    }
    if (required.empty()) {
        throw std::logic_error(
            "cooperative completion requires a non-empty required set");
    }
    if (required.size() > completionSlots_.size()) {
        throw std::logic_error(
            "cooperative completion required set exceeds the shard count");
    }
    for (std::size_t i = 0; i < required.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (required[i] == required[j]) {
                throw std::logic_error(
                    "duplicate cooperative node in the required set");
            }
        }
        bool serves = false;
        for (std::size_t shard = 0; shard < shardMap_.shardCount(); ++shard) {
            const ShardPlacement& placement =
                shardMap_.placement(ShardId(static_cast<std::uint16_t>(shard)));
            if (placement.cooperativeNode == required[i] &&
                placement.workingNode == node()) {
                serves = true;
                break;
            }
        }
        if (!serves) {
            throw std::logic_error(
                "required cooperative node serves no shard of this working node");
        }
    }
    // Publish the tracker: the required set in span order into the first
    // slots, every other slot/flag/tag reset. The vector never grows.
    for (std::size_t i = 0; i < completionSlots_.size(); ++i) {
        CooperativeReportSlot& slot = completionSlots_[i];
        slot.cn = i < required.size() ? required[i] : CooperativeNodeId{};
        slot.generation = generation;
        slot.required = i < required.size();
        slot.reported = false;
        slot.status = DrainStatus::Failed;
    }
    completion_.generation = generation;
    completion_.requiredCount = required.size();
    completion_.reportedCount = 0;
    completion_.failed = false;
    completion_.ackAttempted = false;
    completion_.acknowledged = false;
    completion_.firstError.fill('\0');
}

void WorkingNode::reportCooperativeCompletion(const DrainResult& report) {
    GenerationId ackGeneration = 0;
    {
        std::lock_guard<std::mutex> lock(completionMutex_);
        if (report.workingNode != node())
            throw std::logic_error("completion report WorkingNode mismatch");
        if (report.generation != completion_.generation)
            throw std::logic_error("completion report generation mismatch");

        CooperativeReportSlot* slot = nullptr;
        for (std::size_t i = 0; i < completion_.requiredCount; ++i) {
            if (completionSlots_[i].cn == report.cooperativeNode) {
                slot = &completionSlots_[i];
                break;
            }
        }
        if (slot == nullptr)
            throw std::logic_error("completion report CooperativeNode is not required");
        if (slot->reported)
            throw std::logic_error("duplicate completion report");
        if (report.source == nullptr || report.source->node() != report.cooperativeNode)
            throw std::logic_error("completion report source identity mismatch");
        const ShardMap& sourceMap = report.source->shardMap();
        if (sourceMap.shardCount() != shardMap_.shardCount())
            throw std::logic_error("completion report topology size mismatch");
        for (std::size_t i = 0; i < shardMap_.shardCount(); ++i) {
            const ShardId shard(static_cast<std::uint16_t>(i));
            const ShardPlacement& expected = shardMap_.placement(shard);
            const ShardPlacement& observed = sourceMap.placement(shard);
            if (expected.shard != observed.shard ||
                expected.workingNode != observed.workingNode ||
                expected.cooperativeNode != observed.cooperativeNode ||
                expected.endpoint != observed.endpoint ||
                expected.workerNumaNode != observed.workerNumaNode ||
                expected.baseNumaNode != observed.baseNumaNode ||
                expected.cooperativeThreadCount !=
                    observed.cooperativeThreadCount)
                throw std::logic_error("completion report topology identity mismatch");
        }

        slot->reported = true;
        slot->status = report.status;
        ++completion_.reportedCount;
        if (report.status != DrainStatus::Completed) {
            completion_.failed = true;
            if (completion_.firstError[0] == '\0')
                retainCompletionErrorLocked(report.firstError);
        }
        if (completion_.reportedCount != completion_.requiredCount || completion_.failed)
            return;

        completion_.ackAttempted = true; // publication prevents every retry/second ack
        ackGeneration = report.generation;
    }

    // acknowledgeFrozen can wait for reader/lease grace periods and takes
    // rotationMutex_; never hold completionMutex_ across that wait.
    bool acknowledged = false;
    try {
        acknowledged = acknowledgeFrozen(ackGeneration);
    } catch (const std::exception& error) {
        std::lock_guard<std::mutex> lock(completionMutex_);
        completion_.failed = true;
        retainCompletionErrorLocked(error.what());
        throw;
    }

    std::lock_guard<std::mutex> lock(completionMutex_);
    completion_.acknowledged = acknowledged;
    if (!acknowledged) {
        completion_.failed = true;
        retainCompletionErrorLocked("WorkingNode rejected aggregate acknowledgement");
    }
}

WorkingNodeStats WorkingNode::stats() const noexcept {
    WorkingNodeStats result;
    for (std::uint32_t worker = 0; worker < config_.workerCount; ++worker) {
        result.writerRetries += retrySlots_[worker].count.load(std::memory_order_relaxed);
    }
    return result;
}

WorkingNodePutProtocolStats WorkingNode::putProtocolStats() const noexcept {
#if !CHAT_ENABLE_PUT_DIAGNOSTICS
    return {};
#else
    WorkingNodePutProtocolStats result;
    for (std::uint32_t worker = 0; worker < config_.workerCount; ++worker) {
        const WorkingNodePutProtocolStats& current = putProtocolSlots_[worker].stats;
        result.puts += current.puts;
        result.activeLoads += current.activeLoads;
        result.pinFastPathHits += current.pinFastPathHits;
        result.pinSlowPathAttempts += current.pinSlowPathAttempts;
        result.pinRevalidationFailures += current.pinRevalidationFailures;
        result.artInserts += current.artInserts;
        result.outOfSpace += current.outOfSpace;
        result.retries += current.retries;
    }
    return result;
#endif
}

void WorkingNode::resetPutProtocolStats() noexcept {
#if CHAT_ENABLE_PUT_DIAGNOSTICS
    putProtocolCountersEnabled_ = true;
    for (std::uint32_t worker = 0; worker < config_.workerCount; ++worker) {
        putProtocolSlots_[worker].stats = {};
    }
#else
    // Deliberately a no-op in the paper performance build. Keeping the API
    // lets the paired benchmark emit an explicit diagnostics-disabled record.
#endif
}

RotationPhaseTimings WorkingNode::lastRotationTimings() const {
    std::lock_guard<std::mutex> lock(rotationMutex_);
    return lastRotationTimings_;
}

bool WorkingNode::testingPinFrozenReader(std::uint32_t worker) noexcept {
    if (worker >= config_.workerCount) {
        return false;
    }
    const CacheTable* candidate = frozen_.load(std::memory_order_seq_cst);
    if (candidate == nullptr) {
        return false;
    }
    return pinTable(worker, candidate) != nullptr;
}

}  // namespace chat
