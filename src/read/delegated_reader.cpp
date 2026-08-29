#include "chat/delegated_reader.hpp"

#include "chat/cooperative_node.hpp"

#include <algorithm>
#include <immintrin.h>
#include <stdexcept>

#ifndef CHAT_COROUTINE_RUNTIME_CPP20
#define CHAT_COROUTINE_RUNTIME_CPP20 1
#endif
#ifndef CHAT_COROUTINE_RUNTIME_BOOST
#define CHAT_COROUTINE_RUNTIME_BOOST 0
#endif

#if CHAT_COROUTINE_RUNTIME_BOOST
#include <boost/coroutine2/all.hpp>
#include <boost/coroutine2/fixedsize_stack.hpp>

#include <functional>
#endif

namespace chat {

// This adapter is deliberately private to the DelegatedReader module.  The
// public mailbox/CN protocol is identical for the stackless and stackful
// implementations; only WN-side continuation storage changes.
struct DelegatedReader::BoostRuntime {
#if CHAT_COROUTINE_RUNTIME_BOOST
    using Coroutine = boost::coroutines2::coroutine<void>;
    static constexpr std::size_t kStackBytes = 64u << 10;

    enum class FiberState : std::uint8_t { Idle, Waiting };

    struct Fiber {
        std::optional<Coroutine::pull_type> continuation;
        FiberState state = FiberState::Idle;
        std::size_t first = 0;
        std::size_t end = 0;
        const Key* keys = nullptr;
        std::optional<Value>* results = nullptr;
        std::size_t resultCount = 0;
        WorkingNode::WorkerContext* worker = nullptr;
    };

    struct Worker {
        std::unique_ptr<Fiber[]> fibers;
        bool prepared = false;
        std::thread::id ownerThread{};
    };

    explicit BoostRuntime(std::size_t workerCount) : workers(new Worker[workerCount]) {}
    std::unique_ptr<Worker[]> workers;
#else
    explicit BoostRuntime(std::size_t) {}
#endif
};

DelegatedReader::DelegatedReader(WorkingNode& owner) noexcept : owner_(&owner) {}

void DelegatedReadSlot::initialize(std::size_t capacity) {
    if (capacity == 0) {
        throw std::invalid_argument("delegated read batch capacity must be non-zero");
    }
    if (capacity_ != 0) {
        throw std::logic_error("delegated read slot is already initialized");
    }
    keys_ = std::make_unique<Key[]>(capacity);
    outputIndexes_ = std::make_unique<std::size_t[]>(capacity);
    values_ = std::make_unique<Value[]>(capacity);
    present_ = std::make_unique<std::uint8_t[]>(capacity);
    capacity_ = capacity;
}

void DelegatedReader::configure(
    const DelegatedReadConfig& config,
    std::span<const CooperativeNode* const> cnRegistry) {
    if (configured_) throw std::logic_error("DelegatedReader is already configured");
    if (owner_ == nullptr) throw std::logic_error("DelegatedReader has no WorkingNode");
    if (config.coroutinesPerWorker == 0 || config.batchCapacity == 0) {
        throw std::invalid_argument(
            "delegated read coroutine and batch capacities must be non-zero");
    }
    if (!runtimeAvailable(config.runtime)) {
        throw std::invalid_argument(
            "delegated-read runtime is not linked by this build configuration");
    }
    if (cnRegistry.empty()) {
        throw std::invalid_argument("delegated read requires a non-empty CN registry");
    }
    const std::size_t workers = owner_->config().workerCount;
    if (workers > SIZE_MAX / config.coroutinesPerWorker) {
        throw std::invalid_argument("delegated read slot count overflows size_t");
    }
    slotCount_ = workers * config.coroutinesPerWorker;
    std::size_t capacity = 0;
    for (const CooperativeNode* cn : cnRegistry) {
        if (cn == nullptr) throw std::invalid_argument("delegated read registry contains null CN");
        capacity += cn->availableReadSlotBindings();
    }
    if (capacity < slotCount_) {
        throw std::invalid_argument(
            "delegated read requires at least one existing CN consumer per slot");
    }

    config_ = config;
    slots_ = std::make_unique<DelegatedReadSlot[]>(slotCount_);
    stats_ = std::make_unique<WorkerStats[]>(workers);
    if constexpr (CHAT_COROUTINE_RUNTIME_BOOST) {
        boostRuntime_ = std::make_unique<BoostRuntime>(workers);
    }
    for (std::size_t index = 0; index < slotCount_; ++index) {
        slots_[index].initialize(config_.batchCapacity);
    }

    // The directory is a configure-once CN service seam. All readers share
    // this topology, while every mailbox is bound to exactly one consumer.
    for (const CooperativeNode* cn : cnRegistry) {
        CooperativeNode* mutableCn = const_cast<CooperativeNode*>(cn);
        if (!mutableCn->baseReadDirectoryConfigured()) {
            mutableCn->configureBaseReadDirectory(cnRegistry);
        }
    }
    // Sequential per-CN fill: every CN receives up to kReadSlotsPerLane x
    // lane slots before the registry advances to the next CN. Measured on
    // the paper topology this banks each WN onto a dedicated CN read bank
    // and is ~10% faster than interleaving the two WNs' mailboxes per lane.
    std::size_t next = 0;
    for (const CooperativeNode* cn : cnRegistry) {
        CooperativeNode* mutableCn = const_cast<CooperativeNode*>(cn);
        while (next < slotCount_ && mutableCn->availableReadSlotBindings() != 0) {
            mutableCn->bindReadSlot(slots_[next++]);
        }
    }
    if (next != slotCount_) {
        throw std::logic_error("delegated read slot binding became incomplete");
    }
    // Scan mailboxes: one per worker, bound round-robin over the same CN
    // consumers (each lane caps at two, shadow-merge arbitration treats a
    // scan service exactly like one read batch service).
    static const bool kScanSlotsEnabled = [] {
        const char* env = std::getenv("CHAT_SCAN_SLOTS");
        return env == nullptr || env[0] != 0;
    }();
    if (!kScanSlotsEnabled) {
        configured_ = true;
        return;
    }
    scanSlotCount_ =
        owner_->config().workerCount * kScanSlotsPerWorker;
    scanSlots_ = std::make_unique<ScanDelegateSlot[]>(scanSlotCount_);
    for (std::size_t i = 0; i < scanSlotCount_; ++i) {
        scanSlots_[i].initialize();
    }
    std::size_t nextScan = 0;
    for (const CooperativeNode* cn : cnRegistry) {
        CooperativeNode* mutableCn = const_cast<CooperativeNode*>(cn);
        while (nextScan < scanSlotCount_ &&
               mutableCn->availableScanSlotBindings() != 0) {
            mutableCn->bindScanSlot(scanSlots_[nextScan++]);
        }
    }
    if (nextScan != scanSlotCount_) {
        throw std::logic_error("delegated scan slot binding became incomplete");
    }
    configured_ = true;
}

DelegatedReader::~DelegatedReader() = default;

bool DelegatedReader::runtimeAvailable(CoroutineRuntime runtime) const noexcept {
    switch (runtime) {
    case CoroutineRuntime::Cpp20:
        return CHAT_COROUTINE_RUNTIME_CPP20 != 0;
    case CoroutineRuntime::Boost:
        return CHAT_COROUTINE_RUNTIME_BOOST != 0;
    }
    return false;
}

const char* DelegatedReader::runtimeName() const noexcept {
    return config_.runtime == CoroutineRuntime::Boost ? "boost" : "cpp20";
}

void DelegatedReader::prepareWorker(WorkingNode::WorkerContext& worker) {
    if (!configured_) throw std::logic_error("DelegatedReader is not configured");
    const std::uint32_t workerIndex = worker.workerIndex();
    if (workerIndex >= owner_->config().workerCount)
        throw std::invalid_argument("delegated read worker is outside the owner");
    if (!runtimeAvailable(config_.runtime)) {
        throw std::logic_error("configured delegated-read runtime is unavailable in this build");
    }
    if (config_.runtime != CoroutineRuntime::Boost) return;

#if CHAT_COROUTINE_RUNTIME_BOOST
    BoostRuntime::Worker& state = boostRuntime_->workers[workerIndex];
    if (state.prepared) {
        if (state.ownerThread != std::this_thread::get_id()) {
            throw std::logic_error("delegated Boost worker was prepared on another thread");
        }
        return;
    }
    state.fibers = std::make_unique<BoostRuntime::Fiber[]>(config_.coroutinesPerWorker);
    state.ownerThread = std::this_thread::get_id();
    for (std::uint32_t index = 0; index < config_.coroutinesPerWorker; ++index) {
        BoostRuntime::Fiber& fiber = state.fibers[index];
        fiber.continuation.emplace(
            boost::coroutines2::fixedsize_stack{BoostRuntime::kStackBytes},
            [this, workerIndex, index, &fiber](BoostRuntime::Coroutine::push_type& yield) {
                // Initial handoff: all fixed stacks exist before lookupBatch
                // enters its timed operation stream.
                yield();
                for (;;) {
                    DelegatedReadSlot& slot = slotFor(workerIndex, index);
                    slot.count_ = 0;
                    std::size_t input = fiber.first;
                    for (; input < fiber.end && slot.count_ < slot.capacity_; ++input) {
                        const std::optional<Value> local =
                            owner_->lookupDelegatedLocalReady(
                                fiber.keys[input], *fiber.worker);
                        if (local) {
                            fiber.results[input] = local;
                            ++stats_[workerIndex].stats.localHits;
                        } else {
                            const std::size_t entry = slot.count_++;
                            slot.keys_[entry] = fiber.keys[input];
                            slot.outputIndexes_[entry] = input;
                        }
                    }
                    // The scheduler can pack delegated misses across more
                    // than 32 caller keys. Keep the caller result position,
                    // but hand the next unconsumed key back to the scheduler
                    // so local hits do not turn every fixed mailbox into a
                    // partial CN batch.
                    fiber.end = input;
                    // A stackful scheduler handoff is a real suspension even
                    // for a local-only batch, so no cached CacheTable pin may
                    // survive to the next runnable peer.
                    owner_->releasePin(*fiber.worker);
                    if (slot.count_ != 0) {
                        if (slot.admissionClosed_.load(std::memory_order_acquire)) {
                            throw std::logic_error("delegated read admission is closed");
                        }
                        slot.failed_ = false;
                        slot.state_.store(DelegatedReadSlotState::Ready,
                                          std::memory_order_release);
                        ++stats_[workerIndex].stats.delegatedBatches;
                        stats_[workerIndex].stats.delegatedKeys += slot.count_;
                        if (slot.count_ == slot.capacity_) {
                            ++stats_[workerIndex].stats.delegatedFullBatches;
                        } else {
                            ++stats_[workerIndex].stats.delegatedPartialBatches;
                        }
                        fiber.state = BoostRuntime::FiberState::Waiting;
                        yield();
                        // The scheduler resumes this fiber only after the
                        // Complete acquire below. There is deliberately no
                        // active/frozen retry between CN completion and copy.
                        collectSlot(slot, std::span<std::optional<Value>>{
                                              fiber.results, fiber.resultCount},
                                    workerIndex);
                    }
                    fiber.state = BoostRuntime::FiberState::Idle;
                    yield();
                }
            });
        // Construction runs the coroutine through the initial yield.  Do not
        // resume it here: its per-call pointers are intentionally populated
        // by runBoost immediately before the first real handoff.
    }
    state.prepared = true;
#else
    (void)worker;
    throw std::logic_error("Boost delegated-read runtime was not compiled");
#endif
}

DelegatedReadSlot& DelegatedReader::slotFor(
    std::uint32_t worker, std::uint32_t coroutine) noexcept {
    return slots_[static_cast<std::size_t>(worker) * config_.coroutinesPerWorker + coroutine];
}

std::uint32_t DelegatedReader::findIdleSlot(std::uint32_t worker) const noexcept {
    for (std::uint32_t index = 0; index < config_.coroutinesPerWorker; ++index) {
        if (slots_[static_cast<std::size_t>(worker) * config_.coroutinesPerWorker +
                   index]
                .state_.load(std::memory_order_relaxed) ==
            DelegatedReadSlotState::Idle) {
            return index;
        }
    }
    return config_.coroutinesPerWorker;
}

void DelegatedReader::collectSlot(
    DelegatedReadSlot& slot, std::span<std::optional<Value>> results,
    std::uint32_t workerIndex) {
    const auto collectBegin = std::chrono::steady_clock::now();
    const std::uint64_t collectNow = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    // Decomposition: producer-side completion-observe lag, all mailboxes.
    if (slot.completeNs != 0) {
        stats_[workerIndex].stats.respNs += collectNow - slot.completeNs;
        ++stats_[workerIndex].stats.collectCount;
    }
    // Time the true round trip of this mailbox at a 1/16 sampling rate.
    // mailboxRtSamples counts SAMPLED mailboxes only (the mailboxCollects
    // counter drives the 1/16 selection); earlier revisions counted every
    // collect, which deflated mailbox_rt_avg 16x.
    if (slot.submitNs != 0) {
        DelegatedReadStats& s = stats_[workerIndex].stats;
        if ((s.collectCount & 15) == 0) {
            const std::uint64_t rt = collectNow - slot.submitNs;
            s.mailboxRtNs += rt;
            if (rt > s.mailboxRtMaxNs) s.mailboxRtMaxNs = rt;
            std::uint32_t bucket = 0;
            std::uint64_t v = rt;
            while (v >>= 1 && bucket < 39) ++bucket;
            ++s.mailboxRtBuckets[bucket];
            ++s.mailboxRtSamples;
        }
    }
    if (slot.failed_) {
        stats_[workerIndex].failedClosed = true;
        slot.count_ = 0;
        slot.state_.store(DelegatedReadSlotState::Idle, std::memory_order_release);
        throw std::logic_error("delegated CN Base lookup failed");
    }
    // Streaming per-key availability latency: each key's latency is its
    // interleave group's completion time minus the mailbox submit time
    // (early groups complete early). Sampled at 1/16 per collected key.
    if (slot.submitNs != 0) {
        DelegatedReadStats& s = stats_[workerIndex].stats;
        for (std::size_t index = 0; index < slot.count_; ++index) {
            const std::uint64_t done = slot.groupCompleteNs[index / kDelegatedReadGroupKeys];
            const std::uint64_t rt =
                (done != 0 && done >= slot.submitNs)
                    ? (done - slot.submitNs)
                    : 0;
            if (rt == 0) continue;
            ++s.streamLatSamples;
            s.streamLatNs += rt;
            if (rt > s.streamLatMaxNs) s.streamLatMaxNs = rt;
            std::uint32_t bucket = 0;
            std::uint64_t v = rt;
            while (v >>= 1 && bucket < 39) ++bucket;
            ++s.streamLatBuckets[bucket];
        }
    }
    for (std::size_t index = 0; index < slot.count_; ++index) {
        results[slot.outputIndexes_[index]] =
            slot.present_[index] ? std::optional<Value>{slot.values_[index]} : std::nullopt;
    }
    slot.count_ = 0;
    slot.state_.store(DelegatedReadSlotState::Idle, std::memory_order_release);
    stats_[workerIndex].stats.collectNs += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - collectBegin)
            .count());
}

void DelegatedReader::runDirect(
    WorkingNode& wn, std::span<const Key> keys,
    std::span<std::optional<Value>> results,
    WorkingNode::WorkerContext& worker, bool relief) {
    wn.lookupDirectBatch(keys, results, worker);
    WorkerStats& stats = stats_[worker.workerIndex()];
    ++stats.stats.directBatches;
    if (relief) ++stats.stats.directReliefBatches;
}

void DelegatedReader::runCpp20(
    WorkingNode& wn, std::span<const Key> keys,
    std::span<std::optional<Value>> results,
    WorkingNode::WorkerContext& worker) {
    const std::uint32_t workerIndex = worker.workerIndex();
    // Explicit C++20 stackless scheduler: fill every runnable fixed mailbox
    // before waiting for the first completion. No heap state is created here;
    // the C slot state machines are the coroutine continuations.
    WorkerStats& stats = stats_[workerIndex];
    // Batch-scoped frozen hold: ONE FrozenGenerationLease per lookupBatch
    // call (thousands of keys) instead of per-key transient pin/unpin
    // pairs. The lease blocks only acknowledgement destruction; the
    // slot-end slow path below re-probes exactly whenever a newer frozen
    // generation appears mid-call, so hit/miss semantics stay exact.
    auto frozenLease = wn.acquireFrozenGeneration();
    const chat::CacheTable* batchFrozen =
        frozenLease.has_value() ? &frozenLease->table() : nullptr;
    if (batchFrozen != nullptr) {
        ++stats.stats.frozenPresentBatches;
    }
    std::uint32_t outstanding = 0;
    for (std::size_t first = 0; first < keys.size();) {
        // A completed peer becomes runnable again. Collecting is deliberately
        // the only consumer-side transition back to Idle.
        for (std::uint32_t index = 0; index < config_.coroutinesPerWorker; ++index) {
            DelegatedReadSlot& candidate = slotFor(workerIndex, index);
            if (candidate.state() == DelegatedReadSlotState::Complete) {
                collectSlot(candidate, results, workerIndex);
                --outstanding;
            }
        }
#if CHAT_RUNTIME_TESTING
        if (postCompletionSweepHook_ != nullptr) {
            postCompletionSweepHook_(postCompletionSweepHookContext_,
                                     slotFor(workerIndex, 0));
        }
#endif
        if (config_.mode == ReadPathMode::Auto &&
            outstanding >= config_.coroutinesPerWorker - 1) {
            const std::size_t end =
                std::min(keys.size(), first + config_.batchCapacity);
            runDirect(wn, keys.subspan(first, end - first),
                      results.subspan(first, end - first), worker, true);
            first = end;
            continue;
        }
        const std::uint32_t slotIndex = findIdleSlot(workerIndex);
        if (slotIndex == config_.coroutinesPerWorker) {
            // Forced delegation must not silently turn into direct I/O merely
            // because all continuations are suspended.  Wait for a completed
            // peer, collect its acquire-published result, then reuse it.
            // Auto already took direct-relief above whenever its C-1 policy
            // needs to retain a runnable peer.
            // A preceding local-only/direct-relief chunk may have cached the
            // active table.  The following wait is a coroutine suspension
            // boundary, so release it before polling any peer completion.
            wn.releasePin(worker);
            DelegatedReadSlot* completed = nullptr;
            const auto waitStart = std::chrono::steady_clock::now();
            while (completed == nullptr) {
                for (std::uint32_t index = 0; index < config_.coroutinesPerWorker;
                     ++index) {
                    DelegatedReadSlot& candidate = slotFor(workerIndex, index);
                    if (candidate.state() == DelegatedReadSlotState::Complete) {
                        completed = &candidate;
                        break;
                    }
                }
                if (completed == nullptr) _mm_pause();
            }
            stats.stats.waitNs += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - waitStart)
                    .count());
            collectSlot(*completed, results, workerIndex);
            --outstanding;
            continue;
        }
        DelegatedReadSlot& slot = slotFor(workerIndex, slotIndex);
        slot.count_ = 0;
        // The batch frozen hold is acquired once per call (see above).
        wn.validateDelegatedReadAdmission();
        // A/B: prefetch block disabled for attribution.
        while (first < keys.size() && slot.count_ < slot.capacity_) {
            const std::size_t index = first++;
            // Probe timing is SAMPLED (1/16): per-key vDSO clock pairs were
            // themselves ~18% of reader samples in perf (measurement
            // distortion). Sampling keeps the segment counter unbiased in
            // ratio while costing ~1 clock per 16 keys.
            const bool timeProbe = (stats.stats.probeCount & 15) == 0;
            const auto probeStart = timeProbe ? std::chrono::steady_clock::now()
                                              : std::chrono::steady_clock::time_point{};
            std::optional<Value> local = wn.probeActiveLocalReady(keys[index], worker);
            if (!local) {
                local = wn.probeFrozenPinned(batchFrozen, keys[index]);
            }
            if (timeProbe) {
                stats.stats.probeNs += static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - probeStart)
                        .count()) * 16;
            }
            ++stats.stats.probeCount;
            if (local) {
                results[index] = local;
                ++stats.stats.localHits;
            } else {
                const std::size_t entry = slot.count_++;
                slot.keys_[entry] = keys[index];
                slot.outputIndexes_[entry] = index;
            }
        }
        // Rotation slow path (one check per slot fill instead of per key):
        // when a NEW frozen generation was published mid-fill, the lease no
        // longer matches; re-probe every delegated key through the exact
        // transient path, upgrading any false miss before the mailbox is
        // published. Insert-only lineage keeps this rare path exact.
        if (slot.count_ != 0 && wn.frozenNowForBatch() != batchFrozen) {
            for (std::size_t entry = 0; entry < slot.count_; ++entry) {
                const std::optional<Value> recheck =
                    wn.probeFrozenTransient(slot.keys_[entry], worker);
                if (recheck) {
                    results[slot.outputIndexes_[entry]] = recheck;
                    ++stats.stats.localHits;
                    // Remove the key from the CN batch: it resolved locally.
                    slot.keys_[entry] = slot.keys_[slot.count_ - 1];
                    slot.outputIndexes_[entry] =
                        slot.outputIndexes_[slot.count_ - 1];
                    --slot.count_;
                    --entry;
                }
            }
        }
        if (slot.count_ == 0) {
            continue;
        }
        // The cached active pin must never cross a coroutine suspension.
        wn.releasePin(worker);
        if (slot.admissionClosed_.load(std::memory_order_acquire)) {
            throw std::logic_error("delegated read admission is closed");
        }
        slot.failed_ = false;
        slot.submitNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        slot.state_.store(DelegatedReadSlotState::Ready, std::memory_order_release);
        ++outstanding;
        ++stats.stats.delegatedBatches;
        stats.stats.delegatedKeys += slot.count_;
        if (slot.count_ == slot.capacity_) ++stats.stats.delegatedFullBatches;
        else ++stats.stats.delegatedPartialBatches;
    }

    // Final scheduler drain. A preceding local-only/direct-relief chunk may
    // have retained the active table; no WN pin may cross this wait.
    wn.releasePin(worker);
    // A complete slot's acquire makes CN-written
    // values/presence visible; collection never re-probes active/frozen.
    for (std::uint32_t index = 0; index < config_.coroutinesPerWorker; ++index) {
        DelegatedReadSlot& slot = slotFor(workerIndex, index);
        const auto drainStart = std::chrono::steady_clock::now();
        while (slot.state() == DelegatedReadSlotState::Ready) _mm_pause();
        stats.stats.waitNs += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - drainStart)
                .count());
        if (slot.state() == DelegatedReadSlotState::Complete) {
            collectSlot(slot, results, workerIndex);
            --outstanding;
        }
    }
    (void)outstanding;
}

void DelegatedReader::runBoost(
    WorkingNode& wn, std::span<const Key> keys,
    std::span<std::optional<Value>> results,
    WorkingNode::WorkerContext& worker) {
#if CHAT_COROUTINE_RUNTIME_BOOST
    (void)wn;
    const std::uint32_t workerIndex = worker.workerIndex();
    BoostRuntime::Worker& scheduler = boostRuntime_->workers[workerIndex];
    if (!scheduler.prepared || scheduler.ownerThread != std::this_thread::get_id()) {
        throw std::logic_error(
            "delegated Boost worker must be prepared on its workload core before lookup");
    }

    std::size_t first = 0;
    std::uint32_t next = 0;
    std::uint32_t waitingCount = 0;
    while (first < keys.size()) {
        // Resume every CN-complete fiber exactly once.  Its own continuation
        // performs acquire/copy/Idle, then yields back to this fixed scheduler.
        for (std::uint32_t index = 0; index < config_.coroutinesPerWorker; ++index) {
            BoostRuntime::Fiber& fiber = scheduler.fibers[index];
            if (fiber.state == BoostRuntime::FiberState::Waiting &&
                slotFor(workerIndex, index).state() == DelegatedReadSlotState::Complete) {
                (*fiber.continuation)();
                --waitingCount;
            }
        }
        if (config_.mode == ReadPathMode::Auto &&
            waitingCount >= config_.coroutinesPerWorker - 1) {
            const std::size_t end =
                std::min(keys.size(), first + config_.batchCapacity);
            runDirect(*owner_, keys.subspan(first, end - first),
                      results.subspan(first, end - first), worker, true);
            first = end;
            continue;
        }
        BoostRuntime::Fiber* target = nullptr;
        std::uint32_t targetIndex = 0;
        for (std::uint32_t offset = 0; offset < config_.coroutinesPerWorker; ++offset) {
            const std::uint32_t index =
                (next + offset) % config_.coroutinesPerWorker;
            if (scheduler.fibers[index].state == BoostRuntime::FiberState::Idle) {
                target = &scheduler.fibers[index];
                targetIndex = index;
                break;
            }
        }
        if (target == nullptr) {
            // Forced delegation waits; Auto will normally have selected
            // direct-relief before all fixed stacks become waiting.
            owner_->releasePin(worker);
            for (;;) {
                bool resumed = false;
                for (std::uint32_t index = 0; index < config_.coroutinesPerWorker;
                     ++index) {
                    BoostRuntime::Fiber& fiber = scheduler.fibers[index];
                    if (fiber.state == BoostRuntime::FiberState::Waiting &&
                        slotFor(workerIndex, index).state() == DelegatedReadSlotState::Complete) {
                        (*fiber.continuation)();
                        --waitingCount;
                        resumed = true;
                    }
                }
                if (resumed) break;
                _mm_pause();
            }
            continue;
        }
        target->first = first;
        target->end = keys.size();
        target->keys = keys.data();
        target->results = results.data();
        target->resultCount = results.size();
        target->worker = &worker;
        // Direct handoff to the selected runnable peer. The fiber publishes
        // Ready and yields immediately; this caller core never creates a
        // scheduler thread or blocks an OS thread on a condition variable.
        (*target->continuation)();
        if (target->state == BoostRuntime::FiberState::Waiting) ++waitingCount;
        next = (targetIndex + 1) % config_.coroutinesPerWorker;
        first = target->end;
    }

    // As with the stackless adapter, a direct-relief batch could leave a
    // cached active pin while a different fiber is Waiting.
    owner_->releasePin(worker);
    for (;;) {
        bool waiting = false;
        bool resumed = false;
        for (std::uint32_t index = 0; index < config_.coroutinesPerWorker; ++index) {
            BoostRuntime::Fiber& fiber = scheduler.fibers[index];
            if (fiber.state != BoostRuntime::FiberState::Waiting) continue;
            waiting = true;
            if (slotFor(workerIndex, index).state() == DelegatedReadSlotState::Complete) {
                (*fiber.continuation)();
                --waitingCount;
                resumed = true;
            }
        }
        if (!waiting) {
            (void)waitingCount;
            return;
        }
        if (!resumed) _mm_pause();
    }
#else
    (void)wn;
    (void)keys;
    (void)results;
    (void)worker;
    throw std::logic_error("Boost delegated-read runtime was not compiled");
#endif
}

void DelegatedReader::lookupBatch(
    WorkingNode& wn, std::span<const Key> keys,
    std::span<std::optional<Value>> results,
    WorkingNode::WorkerContext& worker) {
    if (!configured_) throw std::logic_error("DelegatedReader is not configured");
    if (&wn != owner_) throw std::invalid_argument("DelegatedReader belongs to another WorkingNode");
    if (keys.size() != results.size()) {
        throw std::invalid_argument("delegated-read batch input/output length mismatch");
    }
    wn.checkContext(worker);
    const std::uint32_t workerIndex = worker.workerIndex();
    if (stats_[workerIndex].failedClosed) {
        throw std::logic_error("delegated reader worker is failed closed");
    }
    if (config_.mode == ReadPathMode::Direct || keys.empty()) {
        runDirect(wn, keys, results, worker, false);
        return;
    }
    if (!runtimeAvailable(config_.runtime)) {
        throw std::logic_error("configured delegated-read runtime is unavailable in this build");
    }
    if (config_.mode == ReadPathMode::Auto && config_.coroutinesPerWorker == 1) {
        runDirect(wn, keys, results, worker, true);
        return;
    }
    wn.validateDelegatedReadAdmission();
    try {
        if (config_.runtime == CoroutineRuntime::Boost) {
            runBoost(wn, keys, results, worker);
        } else {
            runCpp20(wn, keys, results, worker);
        }
    } catch (...) {
        stats_[workerIndex].failedClosed = true;
        wn.releasePin(worker);
        throw;
    }
}

DelegatedReadStats DelegatedReader::stats() const noexcept {
    DelegatedReadStats total;
    if (!stats_ || !owner_) return total;
    for (std::uint32_t worker = 0; worker < owner_->config().workerCount; ++worker) {
        const DelegatedReadStats& source = stats_[worker].stats;
        total.localHits += source.localHits;
        total.delegatedBatches += source.delegatedBatches;
        total.delegatedKeys += source.delegatedKeys;
        total.delegatedFullBatches += source.delegatedFullBatches;
        total.delegatedPartialBatches += source.delegatedPartialBatches;
        total.directBatches += source.directBatches;
        total.directReliefBatches += source.directReliefBatches;
        total.respNs += source.respNs;
        total.collectCount += source.collectCount;
        total.probeNs += source.probeNs;
        total.probeCount += source.probeCount;
        total.frozenPresentBatches += source.frozenPresentBatches;
        total.waitNs += source.waitNs;
        total.collectNs += source.collectNs;
        total.mailboxRtNs += source.mailboxRtNs;
        total.mailboxRtSamples += source.mailboxRtSamples;
        for (std::uint32_t b = 0; b < 40; ++b) {
            total.mailboxRtBuckets[b] += source.mailboxRtBuckets[b];
        }
        if (source.mailboxRtMaxNs > total.mailboxRtMaxNs) {
            total.mailboxRtMaxNs = source.mailboxRtMaxNs;
        }
        total.streamLatNs += source.streamLatNs;
        total.streamLatSamples += source.streamLatSamples;
        for (std::uint32_t b = 0; b < 40; ++b) {
            total.streamLatBuckets[b] += source.streamLatBuckets[b];
        }
        if (source.streamLatMaxNs > total.streamLatMaxNs) {
            total.streamLatMaxNs = source.streamLatMaxNs;
        }
    }
    return total;
}

}  // namespace chat
