#include "chat/cache_table.hpp"
#include "chat/skeleton_pool.hpp"
#if defined(CHAT_WN_LIFECYCLE_TRACE)
#include "chat/lifecycle_trace.hpp"
#endif


#include <cassert>
#include <bit>
#include <cerrno>
#include <cstring>
#include <numa.h>
#include <exception>
#include <linux/membarrier.h>
#include <mutex>
#include <new>
#include <stdexcept>
#include <system_error>
#include <sys/syscall.h>
#include <unistd.h>
#include <utility>

#include <atomic>
#include <chrono>

#include <immintrin.h>

namespace chat {

namespace {
#if CHAT_ENABLE_PUT_DIAGNOSTICS
std::atomic<std::uint64_t> gRawArtNs{0};
std::atomic<std::uint64_t> gRawArtSamples{0};
#endif
}
namespace {

void ensurePrivateExpeditedMembarrier() {
    static std::once_flag once;
    static int failure = 0;
    std::call_once(once, [] {
        const long supported = syscall(SYS_membarrier, MEMBARRIER_CMD_QUERY, 0);
        if (supported < 0 ||
            (supported & MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED) == 0 ||
            (supported & MEMBARRIER_CMD_PRIVATE_EXPEDITED) == 0) {
            failure = supported < 0 ? errno : ENOTSUP;
            return;
        }
        if (syscall(SYS_membarrier,
                    MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0) != 0) {
            failure = errno;
        }
    });
    if (failure != 0) {
        throw std::runtime_error(
            "CHAT thin quiescence requires Linux private expedited membarrier: " +
            std::generic_category().message(failure));
    }
}

void privateExpeditedMembarrierOrTerminate() noexcept {
    if (syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0) != 0) {
        std::terminate();
    }
}

std::atomic<std::uint64_t> g_tablesConstructed{0};
std::atomic<std::uint64_t> g_tablesDestroyed{0};
std::atomic<std::uint64_t> g_ownedAllocated{0};
std::atomic<std::uint64_t> g_ownedReleased{0};

}  // namespace

CacheTable::CacheTable(CacheTableConfig config)
    : CacheTable(std::move(config), false) {}

CacheTable::CacheTable(CacheTableConfig config, ARTPOOL_OLC::N *skeletonRoot,
                       std::atomic<ARTPOOL_OLC::N *> *skeletonTable,
                       const void *skeletonToken)
    : CacheTable(std::move(config), false, skeletonRoot, skeletonTable,
                 skeletonToken) {}

CacheTable::CacheTable(CacheTableConfig config, bool deferPrebuild)
    : CacheTable(std::move(config), deferPrebuild, nullptr, nullptr, nullptr) {}

CacheTable::CacheTable(CacheTableConfig config, bool deferPrebuild,
                       ARTPOOL_OLC::N *skeletonRoot,
                       std::atomic<ARTPOOL_OLC::N *> *skeletonTable,
                       const void *skeletonToken, NumaArena *pooledArena)
    : config_(config),
      allocator_(pooledArena != nullptr
                     ? NodeAllocator(pooledArena)
                     : NodeAllocator(validateAndMakeArenaConfig(config_))),
      tree_(ARTPOOL_OLC::TreeCallbacks{this, &CacheTable::allocateCallback,
                                       &CacheTable::allocateOwnedCallback,
                                       &CacheTable::deallocateOwnedCallback}) {
    const int filterNumaNode = computeOwnedHighBytes(config_, ownedHighBytes_);
    for (std::uint32_t highByte = 0; highByte < 128; ++highByte) {
        if ((ownedHighBytes_[highByte / 64] >> (highByte % 64)) & std::uint64_t{1}) {
            ownedHighByteOrder_[ownedHighByteCount_++] =
                static_cast<std::uint8_t>(highByte);
        }
    }

    slots_ = std::make_unique<WorkerSlot[]>(config_.workerCount);
    workerCount_ = config_.workerCount;

    // Recency existence filter: ~4 bits per capacity key on this table's own
    // NUMA node (every put performs one relaxed fetch_or on it). The bit
    // count is clamped at 2^28 (32 MiB): tests and ablations use
    // generationWriteLimit as a rotation-disable sentinel (e.g. 1<<40),
    // where an unclamped request would be hundreds of GiB.
    constexpr std::size_t kMaxExistenceFilterBits = std::size_t{1} << 28;
#ifdef CHAT_ABL_NO_FILTER
    // Ablation: no recency filter - the write path saves one relaxed
    // fetch_or per put (recordInFilter no-ops, possiblyContains returns
    // true), correctness preserved by the nullptr guards.
#else
    if (config_.generationWriteLimit > 0) {
        std::size_t bits = 1;
        const std::size_t target =
            static_cast<std::size_t>(config_.generationWriteLimit) * 4;
        while (bits < target && bits < kMaxExistenceFilterBits) bits <<= 1;
        existenceFilterBits_ = bits;
        existenceFilterBytes_ = bits / 8;
        existenceFilter_ = static_cast<std::uint8_t*>(
            numa_alloc_onnode(existenceFilterBytes_, filterNumaNode));
        if (existenceFilter_ == nullptr) {
            throw std::bad_alloc();
        }
        std::memset(existenceFilter_, 0, existenceFilterBytes_);
    }
#endif

    if (skeletonRoot != nullptr) {
        // Adopted pool skeleton: root + direct table are borrowed complete;
        // nothing is built per generation.
        tree_.adoptSkeleton(skeletonRoot, skeletonTable,
                            skeletonToken != nullptr
                                ? static_cast<const chat::SkeletonPool::Copy *>(
                                      skeletonToken)
                                      ->l1
                                : nullptr);
        skeletonToken_ = skeletonToken;
    } else {
#ifdef CHAT_ABL_NO_PREBUILD
        // Ablation from-zero active: no direct-node table, no prebuilt
        // skeleton. Anchors resolve organically at freeze (subtreeForPrefix
        // fallback) and anchors with no content install nothing.
#else
        // Direct-node table goes through the owned channel so it is released
        // individually at Tree destruction (verified by the lifetime counters).
        tree_.initDirectNodes();
        if (!deferPrebuild) {
            for (std::size_t task = 0; task < ownedHighByteCount_; ++task) {
                buildPrebuildTask(task);
            }
        }
#endif
    }
    arenaBase_ = allocator_.baseAddress();
    if (skeletonToken_ != nullptr) {
        // Legacy tables fault their arena in while building the skeleton
        // into it; an adopted pool skeleton never touches the arena, so
        // NUMA-placement queries (numa_move_pages) would see unmapped
        // pages. Fault the first page to keep the placement contract.
        *static_cast<std::byte *>(const_cast<void *>(arenaBase_)) = std::byte{0};
    }
    g_tablesConstructed.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t CacheTable::liveBytesForTesting() const {
    std::uint64_t total = 0;
    std::vector<const ARTPOOL_OLC::N *> stack{tree_.rootNode()};
    std::tuple<uint8_t, ARTPOOL_OLC::InlineChildSlot> children[256];
    while (!stack.empty()) {
        const ARTPOOL_OLC::N *node = stack.back();
        stack.pop_back();
        if (node == nullptr) continue;
        switch (node->getType()) {
            case ARTPOOL_OLC::NTypes::N4:
                total += sizeof(ARTPOOL_OLC::N4);
                break;
            case ARTPOOL_OLC::NTypes::N16:
                total += sizeof(ARTPOOL_OLC::N16);
                break;
            case ARTPOOL_OLC::NTypes::N48:
                total += sizeof(ARTPOOL_OLC::N48);
                break;
            case ARTPOOL_OLC::NTypes::N256:
                total += sizeof(ARTPOOL_OLC::N256);
                break;
        }
        uint32_t count = 0;
        ARTPOOL_OLC::N::getChildren(node, 0, 255, children, count);
        for (uint32_t i = 0; i < count; ++i) {
            const auto &slot = std::get<1>(children[i]);
            if (slot.kind() == ARTPOOL_OLC::SlotKind::Internal) {
                stack.push_back(
                    static_cast<const ARTPOOL_OLC::N *>(
                        slot.decodeInternal()));
            }
        }
    }
    return total;
}

std::unique_ptr<CacheTable> CacheTable::makeWithPooledArena(
    CacheTableConfig config, bool deferPrebuild,
    ARTPOOL_OLC::N *skeletonRoot,
    std::atomic<ARTPOOL_OLC::N *> *skeletonTable, const void *skeletonToken,
    NumaArena *pooledArena) {
    return std::unique_ptr<CacheTable>(
        new CacheTable(std::move(config), deferPrebuild, skeletonRoot,
                       skeletonTable, skeletonToken, pooledArena));
}

std::unique_ptr<CacheTable> CacheTable::makeDeferredPrebuild(CacheTableConfig config) {
    return std::unique_ptr<CacheTable>(new CacheTable(std::move(config), true));
}

std::unique_ptr<CacheTable> CacheTable::makeWithSkeleton(
    CacheTableConfig config, ARTPOOL_OLC::N *skeletonRoot,
    std::atomic<ARTPOOL_OLC::N *> *skeletonTable, const void *skeletonToken) {
    return std::unique_ptr<CacheTable>(new CacheTable(
        std::move(config), skeletonRoot, skeletonTable, skeletonToken));
}

int CacheTable::numaNodeForConfig(const CacheTableConfig &config) {
    std::uint64_t owned[2];
    return computeOwnedHighBytes(config, owned);
}

void CacheTable::detachSkeleton() noexcept {
    if (skeletonToken_ != nullptr) {
        tree_.detachSkeleton();
        skeletonToken_ = nullptr;
    }
}

void CacheTable::buildPrebuildTask(std::size_t task) {
#ifdef CHAT_ABL_NO_PREBUILD
    (void)task;
    return;  // from-zero ablation: skeleton is never prebuilt
#endif
    if (skeletonToken_ != nullptr) {
        return;  // adopted pool skeleton: nothing to build
    }
    if (task >= ownedHighByteCount_) {
        throw std::out_of_range("CacheTable prebuild task is out of range");
    }
    // A flush helper normally carries a persistent binding to the old active
    // generation. Replace it temporarily with this unpublished table's
    // independent partition, then restore the caller's binding when the
    // slow-path task is complete. This keeps a writer context valid when a
    // test or coordinator performs rotation on the same thread.
    const NodeAllocator::SavedBinding savedBinding =
        NodeAllocator::saveCurrentBinding();
    NodeAllocator::unbindCurrent();
    try {
        auto prebuildBinding = allocator_.bindPrebuild(static_cast<std::uint32_t>(task));
        tree_.buildBalancedTree(ownedHighByteOrder_[task]);
    } catch (...) {
        NodeAllocator::restoreCurrentBinding(savedBinding);
        throw;
    }
    NodeAllocator::restoreCurrentBinding(savedBinding);
}

CacheTable::~CacheTable() {
#ifdef CHAT_ABL_MALLOC_NODES
    for (void* p : mallocTracked_) {
        std::free(p);
    }
#endif
    if (existenceFilter_ != nullptr) {
        numa_free(existenceFilter_, existenceFilterBytes_);
    }
    g_tablesDestroyed.fetch_add(1, std::memory_order_relaxed);
    // tree_ (declared after allocator_) has already been destroyed by the
    // time ~NumaArena runs; the arena is reclaimed in bulk exactly once.
}

NumaArenaConfig CacheTable::validateAndMakeArenaConfig(const CacheTableConfig& config) {
    // Register the required process-private barrier before allocating the
    // generation arena. Unsupported kernels fail construction before any
    // table-owned storage can be published.
    ensurePrivateExpeditedMembarrier();
    if (config.shardMap == nullptr) {
        throw std::invalid_argument("CacheTable requires a ShardMap");
    }
    if (config.workerCount == 0) {
        throw std::invalid_argument("CacheTable requires a non-zero worker count");
    }
    if (config.rotationThreshold > config.generationWriteLimit) {
        throw std::invalid_argument("CacheTable rotation threshold exceeds the write limit");
    }
    std::uint64_t owned[2];
    const int numaNode = computeOwnedHighBytes(config, owned);
    const std::uint32_t partitions = static_cast<std::uint32_t>(
        std::popcount(owned[0]) + std::popcount(owned[1]));
    return NumaArenaConfig{numaNode, config.arenaBytes, config.prebuildBytes,
                           config.workerCount, partitions};
}

// Computes the owned high-byte bitmap via ShardMap::route() and returns the
// worker NUMA node; throws if the node owns nothing or its shards disagree.
int CacheTable::computeOwnedHighBytes(const CacheTableConfig& config,
                                      std::uint64_t owned[2]) {
    owned[0] = 0;
    owned[1] = 0;
    int numaNode = -1;
    for (std::uint32_t highByte = 0; highByte < 128; ++highByte) {
        const ShardPlacement& placement =
            config.shardMap->route(static_cast<std::uint64_t>(highByte) << 56);
        if (placement.workingNode != config.node) {
            continue;
        }
        owned[highByte / 64] |= std::uint64_t{1} << (highByte % 64);
        if (numaNode < 0) {
            numaNode = placement.workerNumaNode;
        } else if (numaNode != placement.workerNumaNode) {
            throw std::invalid_argument(
                "CacheTable shards of one working node must share a worker NUMA node");
        }
    }
    if (numaNode < 0) {
        throw std::invalid_argument("CacheTable working node owns no shards in this ShardMap");
    }
    return numaNode;
}

void* CacheTable::allocateCallback(void* context, std::size_t size, std::size_t alignment) {
    auto* self = static_cast<CacheTable*>(context);
#ifdef CHAT_ABL_MALLOC_NODES
    return self->mallocTrackNode(size, alignment);
#else
    return self->allocator_.allocateNode(size, alignment);
#endif
}

#ifdef CHAT_ABL_MALLOC_NODES
void* CacheTable::mallocTrackNode(std::size_t size, std::size_t alignment) {
    void* p = nullptr;
    const std::size_t align =
        alignment >= sizeof(void*) ? alignment : sizeof(void*);
    if (posix_memalign(&p, align, size) != 0 || p == nullptr) {
        throw std::bad_alloc();
    }
    while (mallocTrackedLock_.test_and_set(std::memory_order_acquire)) {
    }
    mallocTracked_.push_back(p);
    mallocTrackedLock_.clear(std::memory_order_release);
    return p;
}
#endif

void* CacheTable::allocateOwnedCallback(void* context, std::size_t size,
                                        std::size_t alignment) {
    auto* self = static_cast<CacheTable*>(context);
    g_ownedAllocated.fetch_add(1, std::memory_order_relaxed);
#ifdef CHAT_ABL_MALLOC_NODES
    return self->mallocTrackNode(size, alignment);
#else
    return self->allocator_.allocateOwned(size, alignment);
#endif
}

void CacheTable::deallocateOwnedCallback(void* context, void* address, std::size_t size,
                                         std::size_t alignment) {
    auto* self = static_cast<CacheTable*>(context);
    g_ownedReleased.fetch_add(1, std::memory_order_relaxed);
#ifdef CHAT_ABL_MALLOC_NODES
    (void)self;
    (void)address;
    (void)size;
    (void)alignment;
    // deferred: freed in bulk at table destruction (mallocTracked_)
#else
    self->allocator_.releaseOwned(address, size, alignment);
#endif
}

void CacheTable::bindWorkerForGeneration(std::uint32_t worker) {
    if (worker >= workerCount_) {
        throw std::out_of_range("CacheTable worker index is out of range");
    }
    NodeAllocator::unbindCurrent();
    allocator_.bindWorkerPersistent(worker);
}

bool CacheTable::beginClosing() noexcept {
    // One table-level CAS decides the single freezer.
    CacheTableState expected = CacheTableState::Mutable;
    if (!state_.compare_exchange_strong(expected, CacheTableState::Closing,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
        return false;
    }
    return true;
}

void CacheTable::waitForQuiescence() noexcept {
    assert(state() == CacheTableState::Closing &&
           "waitForQuiescence requires a successful beginClosing first");
    privateExpeditedMembarrierOrTerminate();
#if CHAT_RUNTIME_TESTING
    if (quiescenceHook_ != nullptr) {
        quiescenceHook_(quiescenceHookContext_, config_.generation);
    }
#endif
    std::uint64_t rounds = 0;
    for (;;) {
        bool active = false;
        for (std::uint32_t worker = 0; worker < workerCount_; ++worker) {
            if (slots_[worker].isActiveFor(config_.generation)) {
                active = true;
                break;
            }
        }
        if (!active) break;
        ++rounds;
        if (rounds == 500000) {
            for (std::uint32_t worker = 0; worker < workerCount_; ++worker) {
                if (slots_[worker].isActiveFor(config_.generation)) {
                    fprintf(stderr,
                            "quiescence stuck: worker %u value=%016llx expectGen=%llu\n",
                            worker,
                            (unsigned long long)slots_[worker].mutationValue.load(
                                std::memory_order_acquire),
                            (unsigned long long)config_.generation);
                }
            }
        }
        _mm_pause();
    }
    quiescenceSpinRounds_.store(rounds, std::memory_order_relaxed);
#if CHAT_RUNTIME_TESTING
    if (!tree_.verifyNoMutationLocks()) {
        protocolViolations_.fetch_add(1, std::memory_order_relaxed);
    }
#endif
    // The worker-local counters are stable at this publication boundary.
    for (std::uint32_t worker = 0; worker < workerCount_; ++worker) {
        publishWriterCount(slots_[worker]);
    }
    CacheTableState expected = CacheTableState::Closing;
    const bool transitioned = state_.compare_exchange_strong(
        expected, CacheTableState::Quiescent, std::memory_order_release,
        std::memory_order_acquire);
    assert(transitioned && "quiescence must publish Closing -> Quiescent once");
}

void CacheTable::markFrozen() noexcept {
    assert(state() == CacheTableState::Quiescent &&
           "markFrozen requires Quiescent");
    for (std::uint32_t worker = 0; worker < workerCount_; ++worker) {
        // Keep the lifecycle seam self-contained: once Frozen is published,
        // every worker-local count is visible even when a test or future
        // caller reaches markFrozen directly after its own drain.
        publishWriterCount(slots_[worker]);
    }
    CacheTableState expected = CacheTableState::Quiescent;
    const bool transitioned = state_.compare_exchange_strong(
        expected, CacheTableState::Frozen, std::memory_order_release,
        std::memory_order_acquire);
    assert(transitioned && "markFrozen must publish Quiescent -> Frozen once");
}

std::uint64_t CacheTable::filterMix(std::uint64_t x) noexcept {
    // splitmix64 finalizer: one avalanche derives both bit positions.
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void CacheTable::recordInFilter(Key key) noexcept {
    if (existenceFilter_ == nullptr) return;
    // Blocked word filter: both membership bits live in ONE 64-bit word, so a
    // put costs a single relaxed fetch_or (instead of two byte RMWs). The
    // word index and the two in-word bit positions all derive from one mix.
    const std::uint64_t h = filterMix(static_cast<std::uint64_t>(key));
    const std::uint64_t word = (h >> 12) & ((existenceFilterBits_ >> 6) - 1);
    const std::uint64_t mask =
        (std::uint64_t{1} << (h & 63)) | (std::uint64_t{1} << ((h >> 6) & 63));
    std::atomic_ref<std::uint64_t>(
        reinterpret_cast<std::uint64_t*>(existenceFilter_)[word])
        .fetch_or(mask, std::memory_order_relaxed);
}

bool CacheTable::possiblyContains(Key key) const noexcept {
    if (existenceFilter_ == nullptr) return true;
    const std::uint64_t h = filterMix(static_cast<std::uint64_t>(key));
    const std::uint64_t word = (h >> 12) & ((existenceFilterBits_ >> 6) - 1);
    const std::uint64_t mask =
        (std::uint64_t{1} << (h & 63)) | (std::uint64_t{1} << ((h >> 6) & 63));
    const std::uint64_t v = std::atomic_ref<const std::uint64_t>(
        reinterpret_cast<const std::uint64_t*>(existenceFilter_)[word])
        .load(std::memory_order_relaxed);
    return (v & mask) == mask;
}

InsertResult CacheTable::insert(Key key, Value payloadTid, std::uint32_t worker,
                                bool measureTiming) {
    assert(worker < workerCount_);
    WorkerSlot& slot = slots_[worker];
    if (slot.capacityClosed) {
        return InsertResult::OutOfSpace;
    }

    const GenerationId epoch = config_.generation;
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::INSERT_ENTER, epoch, this);
    if (chat_trace::isTrueViolation(this, epoch)) {
        chat_trace::dumpAndAbort(this, epoch, worker);
    }
#endif
    slot.beginMutation(epoch);
    struct MutationGuard {
        WorkerSlot* cell;
        GenerationId epoch;
        bool active = true;
        ~MutationGuard() {
            if (active) cell->finishMutation(epoch);
        }
        void finish() noexcept {
            if (!active) return;
            cell->finishMutation(epoch);
            active = false;
        }
    } guard{&slot, epoch};
    if (state() != CacheTableState::Mutable) {
        return InsertResult::GenerationClosed;
    }
#if CHAT_RUNTIME_TESTING
    if (mutationHook_ != nullptr) {
        mutationHook_(mutationHookContext_, epoch, worker);
    }
#endif

    // The {key, payloadTid} pair goes into the leaf slot directly; the only
    // per-key index work is the B1 ART insert itself (see the header).
    // Existence-filter bits go in BEFORE the ART insert publishes the key:
    // a committed write is then always filter-visible (no false negatives);
    // a bit set without a following commit only costs the reader one probe.
    recordInFilter(key);
#if defined(CHAT_WN_LIFECYCLE_TRACE)
    chat_trace::log(chat_trace::INSERT_DESCEND, epoch, this);
#endif
#if defined(CHAT_ACTIVE_GENERIC)
    // A0 ablation variant: active generation writes through the generic
    // OLC ART insert instead of the minimal-lock insertActive path.
    (void)measureTiming;
    tree_.insert(key, payloadTid);
#elif CHAT_ENABLE_PUT_DIAGNOSTICS
    if (measureTiming) {
        const auto started = std::chrono::steady_clock::now();
        tree_.insertActive(key, payloadTid);
        const auto finished = std::chrono::steady_clock::now();
        const std::uint64_t rawNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count());
        gRawArtNs.fetch_add(rawNs, std::memory_order_relaxed);
        gRawArtSamples.fetch_add(1, std::memory_order_relaxed);
        rawArtTimingNs_.fetch_add(rawNs, std::memory_order_relaxed);
        rawArtTimingSamples_.fetch_add(1, std::memory_order_relaxed);
    } else {
        tree_.insertActive(key, payloadTid);
    }
#else
    (void)measureTiming;
    tree_.insertActive(key, payloadTid);
#endif
    ++slot.localWritten;
    guard.finish();

    if (slot.sampleRemaining != 0) {
        --slot.sampleRemaining;
    }
    if (slot.sampleRemaining == 0) {
        publishWriterCount(slot);
        slot.globalSnapshot = writeCount();
        slot.sampleRemaining = kCapacityCheckInterval;
        slot.capacityClosed = slot.globalSnapshot >= config_.generationWriteLimit;
        if (slot.globalSnapshot >= config_.generationWriteLimit / 2) {
            suggestPrebuild();
        }
        return slot.globalSnapshot >= config_.rotationThreshold
                   ? InsertResult::StoredRotationSuggested
                   : InsertResult::Stored;
    }
    return InsertResult::Stored;
}

#if CHAT_RUNTIME_TESTING
void CacheTable::setMutationHookForTesting(MutationHook hook, void* context) const noexcept {
    mutationHook_ = hook;
    mutationHookContext_ = context;
}

void CacheTable::setQuiescenceHookForTesting(QuiescenceHook hook,
                                             void* context) const noexcept {
    quiescenceHook_ = hook;
    quiescenceHookContext_ = context;
}
#endif

void CacheTable::resetInsertTimingStats() noexcept {
#if CHAT_ENABLE_PUT_DIAGNOSTICS
    gRawArtNs.store(0, std::memory_order_relaxed);
    gRawArtSamples.store(0, std::memory_order_relaxed);
#endif
}

CacheTable::InsertTimingStats CacheTable::insertTimingStats() noexcept {
#if CHAT_ENABLE_PUT_DIAGNOSTICS
    return {gRawArtNs.load(std::memory_order_relaxed),
            gRawArtSamples.load(std::memory_order_relaxed)};
#else
    return {};
#endif
}

bool CacheTable::ownsHighByte(std::uint8_t highByte) const noexcept {
    if (highByte >= 128) {
        return false;
    }
    return (ownedHighBytes_[highByte / 64] >> (highByte % 64)) & std::uint64_t{1};
}

std::uint64_t CacheTable::writeCount() const noexcept {
    std::uint64_t total = 0;
    for (std::uint32_t worker = 0; worker < workerCount_; ++worker) {
        total += slots_[worker].publishedWritten.load(std::memory_order_acquire);
    }
    return total;
}

CacheTable::LifetimeCounts CacheTable::lifetimeCountsForTesting() noexcept {
    return LifetimeCounts{
        g_tablesConstructed.load(std::memory_order_relaxed),
        g_tablesDestroyed.load(std::memory_order_relaxed),
        g_ownedAllocated.load(std::memory_order_relaxed),
        g_ownedReleased.load(std::memory_order_relaxed),
    };
}

}  // namespace chat
