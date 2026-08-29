// Task 7E-2: persistent CooperativeNode lifecycle implementation. See
// include/chat/cooperative_node.hpp for the contract.
//
// Synchronization notes:
//   - openGeneration_ / generationAdmissionOpen_ / serviceState_ /
//     stopRequested_ and the per-transport-lane failed counters are atomics
//     (release/acquire publication); the SpscRing counters are cumulative
//     for the framework lifetime and follow the Task-1 ring contract.
//     Per-generation deltas are computed by unsigned subtraction between
//     the openGeneration snapshot (opening_) and the drain-resolution
//     snapshot (closing_); wraparound is benign because the deltas are
//     exact mod 2^64 and a single generation's operation count never
//     spans multiple wraps by configuration.
//   - Multiple transport consumers share one Base shard, so Stable completion
//     is an atomic generation-tag CAS. Only the driver stores expected tags
//     while no generation is in flight. Generation ids never repeat.
//   - failureSize_ is an atomic claim so transport consumers can retain
//     failure records concurrently; a consumer's record fill is
//     sequenced before its release RMW on the transport-lane failed counter, and the
//     drain-side acquire reads of those counters therefore observe every
//     retained record of the drained generation.
//   - drainGeneration()'s resolution wait pairs its acquire loads with the
//     consumers' release RMWs (ring completed_ / transport-lane failed), so every
//     install (including the lane's tree mutations) happens-before the
//     completion gate evaluation. The consumers touch no WorkingNode state.
//   - serviceState_ transitions are driver-thread only; consumers never
//     read it (their run/exit decision is stopRequested_ + resolution).

#include "chat/cooperative_node.hpp"

#include <algorithm>

#include "artpool_olc/ScanReader.h"
#include <cerrno>
#include <chrono>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <system_error>
#include <utility>

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <numa.h>

namespace chat {

namespace {

std::uint32_t stableKey(ShardId shard, ArtAnchor anchor) {
    return (static_cast<std::uint32_t>(shard.value()) << 16) |
           (static_cast<std::uint32_t>(anchor.high) << 8) | anchor.second;
}

std::uint64_t nanosBetween(std::chrono::steady_clock::time_point begin,
                           std::chrono::steady_clock::time_point end) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}

}  // namespace

CooperativeNode::CooperativeNode(const ShardMap& shardMap,
                                 CooperativeNodeConfig config,
                                 WorkingNode& ackTarget)
    : shardMap_(&shardMap), config_(config), ackTarget_(&ackTarget) {
    if (config_.ringCapacity == 0 ||
        (config_.ringCapacity & (config_.ringCapacity - 1)) != 0) {
        throw std::invalid_argument(
            "CooperativeNode ring capacity must be a non-zero power of two");
    }
    const ShardPlacement* ownedPlacement = nullptr;
    for (std::size_t shardValue = 0; shardValue < shardMap_->shardCount(); ++shardValue) {
        const ShardId shard(static_cast<std::uint16_t>(shardValue));
        const ShardPlacement& placement = shardMap_->placement(shard);
        if (placement.cooperativeNode != config_.node) {
            continue;
        }
        if (placement.workingNode != ackTarget_->node()) {
            throw std::invalid_argument(
                "CooperativeNode Base shard must belong to the ack-target working node");
        }
        if (ownedPlacement != nullptr) {
            throw std::invalid_argument(
                "CooperativeNode must own exactly one CN-NUMA Base shard");
        }
        ownedPlacement = &placement;
    }
    if (ownedPlacement == nullptr) {
        throw std::invalid_argument(
            "CooperativeNode owns no Base shard in this ShardMap");
    }
    if (!config_.consumerPhysicalCpus.empty()) {
        if (config_.consumerPhysicalCpus.size() !=
            ownedPlacement->cooperativeThreadCount) {
            throw std::invalid_argument(
                "CooperativeNode consumer CPU count must equal the CN thread count");
        }
        std::set<int> uniqueCpus;
        for (const int cpu : config_.consumerPhysicalCpus) {
            if (cpu < 0 || cpu >= CPU_SETSIZE) {
                throw std::invalid_argument(
                    "CooperativeNode consumer CPU is outside the supported CPU set");
            }
            if (!uniqueCpus.insert(cpu).second) {
                throw std::invalid_argument(
                    "CooperativeNode consumer CPUs must be distinct");
            }
            const int cpuNuma = numa_node_of_cpu(cpu);
            if (cpuNuma >= 0 && cpuNuma != ownedPlacement->baseNumaNode) {
                throw std::invalid_argument(
                    "CooperativeNode consumer CPU is not local to its Base NUMA node");
            }
        }
    }
    shard_ = ownedPlacement->shard;
    baseLane_ = std::make_unique<BaseLane>(
        shard_, config_.node, shardMap,
        BaseLaneConfig{config_.baseWorkerArenaBytes});
    transportLanes_.reserve(ownedPlacement->cooperativeThreadCount);
    for (std::uint32_t worker = 0;
         worker < ownedPlacement->cooperativeThreadCount; ++worker) {
        auto lane = std::make_unique<TransportLane>();
        lane->worker = worker;
        if (!config_.consumerPhysicalCpus.empty()) {
            lane->requestedCpu = config_.consumerPhysicalCpus[worker];
        }
        lane->ring = std::make_unique<SpscRing>(config_.ringCapacity);
        transportLanes_.push_back(std::move(lane));
    }

    // ---- Fixed generation bookkeeping, allocated exactly once. The exact
    // CN stable capacity is the sum of the owned lanes' catalog sizes (each
    // shard owns at most 32768 two-byte anchors). The dense index strategy
    // is the only one: stableKey = (shard << 16) | (high << 8) | second,
    // table size shardCount << 16, -1 for foreign/unowned keys, owned
    // catalog entries pointing at their StableSlot.
    stableCapacity_ = baseLane_->catalog().size();
    stableSlots_.resize(stableCapacity_);
    stableIndexByKey_.assign(shardMap_->shardCount() << 16, -1);
    std::size_t slot = 0;
    for (const BaseAnchorCatalogEntry& entry : baseLane_->catalog().entries()) {
        const std::uint32_t key = stableKey(entry.shard, entry.anchor);
        stableSlots_[slot].key = key;
        stableIndexByKey_[key] = static_cast<std::int32_t>(slot++);
    }
    failureSlots_.resize(64);
    opening_.resize(transportLanes_.size());
    closing_.resize(transportLanes_.size());
}

CooperativeNode::ProducerEndpoint::ProducerEndpoint(
    ProducerEndpoint&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      transportLane_(other.transportLane_) {}

CooperativeNode::ProducerEndpoint&
CooperativeNode::ProducerEndpoint::operator=(ProducerEndpoint&& other) noexcept {
    if (this != &other) {
        owner_ = std::exchange(other.owner_, nullptr);
        transportLane_ = other.transportLane_;
    }
    return *this;
}

EnqueueResult CooperativeNode::ProducerEndpoint::enqueueInstall(
    InstallTask&& task) noexcept {
    if (owner_ == nullptr) {
        return EnqueueResult::RejectedAdmissionClosed;
    }
    return owner_->enqueueInstall(transportLane_, std::move(task));
}

CooperativeNode::ProducerEndpoint CooperativeNode::bindProducer() {
    requireState(CooperativeServiceState::Constructed,
                 "bindProducer requires Constructed");
    if (boundProducerCount_ >= transportLanes_.size()) {
        throw std::logic_error(
            "CooperativeNode: every transport lane already has a producer");
    }
    return ProducerEndpoint(this, boundProducerCount_++);
}

void CooperativeNode::bindReadSlot(DelegatedReadSlot& slot) {
    requireState(CooperativeServiceState::Constructed,
                 "bindReadSlot requires Constructed");
    if (!baseReadDirectoryReady_.load(std::memory_order_acquire)) {
        throw std::logic_error(
            "CooperativeNode: bindReadSlot requires configured Base read directory");
    }
    if (boundReadSlotCount_ >=
        transportLanes_.size() * config_.maxReadSlotsPerLane) {
        throw std::logic_error(
            "CooperativeNode: every transport consumer is at its read slot cap");
    }
    if (slot.capacity() == 0 || slot.state() != DelegatedReadSlotState::Idle) {
        throw std::invalid_argument("CooperativeNode: read slot is not an idle initialized slot");
    }
    // Fill position 0 of every lane before position 1, so low-mailbox
    // configurations keep one mailbox per lane.
    TransportLane& lane =
        *transportLanes_[boundReadSlotCount_ % transportLanes_.size()];
    lane.readSlots[boundReadSlotCount_ / transportLanes_.size()] = &slot;
    ++lane.readSlotCount;
    ++boundReadSlotCount_;
    registeredReadSlots_.push_back(&slot);
    hasReadWork_ = true;
}

std::size_t CooperativeNode::availableReadSlotBindings() const noexcept {
    return transportLanes_.size() * config_.maxReadSlotsPerLane -
           boundReadSlotCount_;
}

void CooperativeNode::bindScanSlot(ScanDelegateSlot& slot) {
    requireState(CooperativeServiceState::Constructed,
                 "bindScanSlot requires Constructed");
    if (!baseReadDirectoryReady_.load(std::memory_order_acquire)) {
        throw std::logic_error(
            "CooperativeNode: bindScanSlot requires configured Base read directory");
    }
    if (boundScanSlotCount_ >=
        transportLanes_.size() * kScanSlotsPerWorker) {
        throw std::logic_error(
            "CooperativeNode: every transport consumer is at its scan slot cap");
    }
    if (slot.state() != ScanDelegateSlotState::Idle) {
        throw std::invalid_argument("CooperativeNode: scan slot is not idle");
    }
    TransportLane& lane =
        *transportLanes_[boundScanSlotCount_ % transportLanes_.size()];
    lane.scanSlots[boundScanSlotCount_ / transportLanes_.size()] = &slot;
    ++lane.scanSlotCount;
    ++boundScanSlotCount_;
}

void CooperativeNode::configureBaseReadDirectory(
    std::span<const CooperativeNode* const> cooperativeNodes) {
    requireState(CooperativeServiceState::Constructed,
                 "configureBaseReadDirectory requires Constructed");
    std::lock_guard<std::mutex> lock(readDirectoryMutex_);
    if (baseReadDirectoryReady_.load(std::memory_order_acquire)) {
        throw std::logic_error("CooperativeNode Base read directory is already configured");
    }
    if (cooperativeNodes.empty()) {
        throw std::invalid_argument("CooperativeNode Base read directory is empty");
    }
    std::size_t entries = 0;
    for (const CooperativeNode* cn : cooperativeNodes) {
        if (cn == nullptr) {
            throw std::invalid_argument("CooperativeNode Base read directory contains null");
        }
        entries = std::max(entries, static_cast<std::size_t>(cn->node().value()) + 1);
    }
    std::vector<const BaseLane*> candidate(entries, nullptr);
    for (const CooperativeNode* cn : cooperativeNodes) {
        const std::size_t index = cn->node().value();
        if (candidate[index] != nullptr) {
            throw std::invalid_argument(
                "CooperativeNode Base read directory contains duplicate cooperative id");
        }
        const ShardMap& observed = cn->shardMap();
        if (observed.shardCount() != shardMap_->shardCount()) {
            throw std::invalid_argument("CooperativeNode Base read topology size mismatch");
        }
        for (std::size_t shard = 0; shard < shardMap_->shardCount(); ++shard) {
            const ShardPlacement& expected =
                shardMap_->placement(ShardId(static_cast<std::uint16_t>(shard)));
            const ShardPlacement& actual =
                observed.placement(ShardId(static_cast<std::uint16_t>(shard)));
            if (expected.shard != actual.shard ||
                expected.workingNode != actual.workingNode ||
                expected.cooperativeNode != actual.cooperativeNode ||
                expected.endpoint != actual.endpoint ||
                expected.workerNumaNode != actual.workerNumaNode ||
                expected.baseNumaNode != actual.baseNumaNode ||
                expected.cooperativeThreadCount != actual.cooperativeThreadCount) {
                throw std::invalid_argument("CooperativeNode Base read topology mismatch");
            }
        }
        if (cn->baseLane_ == nullptr) {
            throw std::invalid_argument(
                "CooperativeNode Base read directory contains a CN without Base");
        }
        candidate[index] = cn->baseLane_.get();
    }
    for (std::size_t shard = 0; shard < shardMap_->shardCount(); ++shard) {
        const CooperativeNodeId owner =
            shardMap_->placement(ShardId(static_cast<std::uint16_t>(shard))).cooperativeNode;
        if (owner.value() >= candidate.size() || candidate[owner.value()] == nullptr) {
            throw std::invalid_argument(
                "CooperativeNode Base read directory lacks a routed cooperative node");
        }
    }
    baseReadDirectory_ = std::move(candidate);
    baseReadDirectoryReady_.store(true, std::memory_order_release);
}

CooperativeNode::~CooperativeNode() {
    // Backstop only: the contract order is stop() -> join() at framework
    // shutdown. Never throws; never leaks a joinable thread.
    stop();
    join();
}

void CooperativeNode::requireState(CooperativeServiceState expected,
                                   const char* what) const {
    if (serviceState_.load(std::memory_order_acquire) != expected) {
        throw std::logic_error(std::string("CooperativeNode: ") + what);
    }
}

void CooperativeNode::setShadowForGeneration(GenerationId generation, ShadowRef ref) {
    // Publish ordering: the previous generation merge must be complete
    // before this slot accounting is replaced.
    {
        std::unique_lock<std::mutex> lock(shadowDoneMutex_);
        shadowDoneCv_.wait(lock, [&] {
            return shadowOutstanding_.load(std::memory_order_acquire) == 0;
        });
    }
    {
        std::lock_guard<std::mutex> lock(shadowMutex_);
        shadowRef_ = ref;
        shadowMerged_.store(0, std::memory_order_relaxed);
        for (std::size_t wi = 0; wi < kShadowWorkerStats; ++wi) {
            shadowWorkerAnchors_[wi].store(0, std::memory_order_relaxed);
            shadowWorkerKeys_[wi].store(0, std::memory_order_relaxed);
            shadowWorkerNs_[wi].store(0, std::memory_order_relaxed);
        }
        // Publication discipline: the accounting state must be visible
        // BEFORE any claim can succeed. The claim-side exhausted check
        // reads shadowNextAnchor_ with acquire, so this release reset is
        // the single handshake point: a consumer that observes the reset
        // also observes shadowRef_/shadowOutstanding_ of this generation.
        // (Relaxed fetch_add RMWs continue the release sequence.)
        shadowOutstanding_.store(baseLane_->catalog().size(),
                                 std::memory_order_relaxed);
        shadowGeneration_.store(generation, std::memory_order_release);
        shadowNextAnchor_.store(0, std::memory_order_release);
    }
    shadowCv_.notify_all();
}

bool CooperativeNode::claimShadowWork(std::uint32_t worker) {
    if (shadowGeneration_.load(std::memory_order_acquire) == 0) return false;
    const auto entries = baseLane_->catalog().entries();
    // Read-only exhausted gate: consumers spin on this between generations;
    // unconditional fetch_add after exhaustion is a contended RMW storm.
    if (shadowNextAnchor_.load(std::memory_order_acquire) >= entries.size()) {
        return false;
    }
    const std::uint32_t idx = shadowNextAnchor_.fetch_add(1, std::memory_order_relaxed);
    if (idx >= entries.size()) return false;
    const ArtAnchor anchor = entries[idx].anchor;
    const std::uint64_t off = shadowRef_.anchorOffsets[
        (static_cast<std::uint64_t>(anchor.high) << 8) |
        static_cast<std::uint64_t>(anchor.second)];
    if (off != ~std::uint64_t{0}) {
        // Ablation: CHAT_ABL_NO_MERGE keeps the full lifecycle (claim,
        // accounting, outstanding drain, ack) but zeroes the merge work,
        // isolating transport vs merge cost.
        static const bool noMerge = std::getenv("CHAT_ABL_NO_MERGE") != nullptr;
        if (!noMerge) {
            const auto *shadowAnchor =
                (off & kShadowAnchorRawPointer) != 0
                    ? reinterpret_cast<const ARTPOOL_OLC::N *>(
                          off & ~kShadowAnchorRawPointer)
                    : reinterpret_cast<const ARTPOOL_OLC::N *>(
                          static_cast<const char*>(shadowRef_.shadowBase) + off);
            const std::ptrdiff_t replicaDelta =
                static_cast<const char*>(shadowRef_.shadowBase) -
                static_cast<const char*>(shadowRef_.sourceArenaBase);
            const auto mergeBegin = std::chrono::steady_clock::now();
            const std::uint64_t mergedHere =
                baseLane_->mergeShadowAnchor(shadowAnchor, replicaDelta, anchor,
                                             worker);
            const std::uint64_t mergeNs = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - mergeBegin).count());
            shadowMerged_.fetch_add(mergedHere, std::memory_order_relaxed);
            if (worker < kShadowWorkerStats) {
                shadowWorkerAnchors_[worker].fetch_add(
                    1, std::memory_order_relaxed);
                shadowWorkerKeys_[worker].fetch_add(
                    mergedHere, std::memory_order_relaxed);
                shadowWorkerNs_[worker].fetch_add(
                    mergeNs, std::memory_order_relaxed);
            }
        }
    }
    if (shadowOutstanding_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(shadowDoneMutex_);
        shadowDoneCv_.notify_all();
    }
    return true;
}

DrainResult CooperativeNode::drainShadowGeneration(GenerationId generation) {
    const auto waitBegin = std::chrono::steady_clock::now();
    // The ack gates on the MERGE completion: the WN reuses a single shadow
    // replica, so the next generation transport (which overwrites it) may
    // only start after every anchor of this generation merged.
    std::unique_lock<std::mutex> lock(shadowDoneMutex_);
    shadowDoneCv_.wait(lock, [&] {
        return shadowOutstanding_.load(std::memory_order_acquire) == 0;
    });
    const auto waitEnd = std::chrono::steady_clock::now();
    static const bool genAckLog =
        std::getenv("CHAT_ABL_GEN_RAWART_LOG") != nullptr;
    if (genAckLog) {
        const std::uint64_t nowMs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                waitEnd.time_since_epoch()).count());
        std::fprintf(stderr,
                     "GENACK cn=%u wn=%u gen=%llu nowMs=%llu\n",
                     static_cast<unsigned>(config_.node.value()),
                     static_cast<unsigned>(ackTarget_->node().value()),
                     static_cast<unsigned long long>(generation),
                     static_cast<unsigned long long>(nowMs));
        std::uint64_t keys[kShadowWorkerStats];
        std::uint64_t ns[kShadowWorkerStats];
        std::uint64_t anchors[kShadowWorkerStats];
        for (std::size_t wi = 0; wi < kShadowWorkerStats; ++wi) {
            keys[wi] = shadowWorkerKeys_[wi].load(std::memory_order_relaxed);
            ns[wi] = shadowWorkerNs_[wi].load(std::memory_order_relaxed);
            anchors[wi] =
                shadowWorkerAnchors_[wi].load(std::memory_order_relaxed);
        }
        std::fprintf(stderr, "GENWORK cn=%u wn=%u gen=%llu keys=",
                     static_cast<unsigned>(config_.node.value()),
                     static_cast<unsigned>(ackTarget_->node().value()),
                     static_cast<unsigned long long>(generation));
        for (std::size_t wi = 0; wi < kShadowWorkerStats; ++wi)
            std::fprintf(stderr, "%s%llu", wi == 0 ? "" : ",",
                         static_cast<unsigned long long>(keys[wi]));
        std::fprintf(stderr, " ns=");
        for (std::size_t wi = 0; wi < kShadowWorkerStats; ++wi)
            std::fprintf(stderr, "%s%llu", wi == 0 ? "" : ",",
                         static_cast<unsigned long long>(ns[wi] / 1000000));
        std::fprintf(stderr, " anchors=");
        for (std::size_t wi = 0; wi < kShadowWorkerStats; ++wi)
            std::fprintf(stderr, "%s%llu", wi == 0 ? "" : ",",
                         static_cast<unsigned long long>(anchors[wi]));
        std::fprintf(stderr, "\n");
        static chat::BaseLane::DbgCounters prev[kShadowWorkerStats];
        static bool prevValid[kShadowWorkerStats] = {};
        const auto totals = baseLane_->dbgTotals();
        const unsigned cnIdx = static_cast<unsigned>(config_.node.value());
        if (cnIdx < kShadowWorkerStats && prevValid[cnIdx]) {
            const auto& p = prev[cnIdx];
            std::fprintf(stderr,
                         "GENMBD cn=%u wn=%u gen=%llu runs=%lld built=%lld grafted=%lld fallback=%lld new=%lld locked=%lld walkMs=%lld graftMs=%lld runGraftMs=%lld\n",
                         cnIdx,
                         static_cast<unsigned>(ackTarget_->node().value()),
                         static_cast<unsigned long long>(generation),
                         static_cast<long long>(totals.runRuns - p.runRuns),
                         static_cast<long long>(totals.runBuiltNodes - p.runBuiltNodes),
                         static_cast<long long>(totals.runGraftedKeys - p.runGraftedKeys),
                         static_cast<long long>(totals.runFallbackKeys - p.runFallbackKeys),
                         static_cast<long long>(totals.mbdNew - p.mbdNew),
                         static_cast<long long>(totals.mbdLocked - p.mbdLocked),
                         static_cast<long long>((totals.walkNs - p.walkNs) / 1000000),
                         static_cast<long long>((totals.graftNs - p.graftNs) / 1000000),
                         static_cast<long long>((totals.runGraftNs - p.runGraftNs) / 1000000));
        }
        if (cnIdx < kShadowWorkerStats) {
            prev[cnIdx] = totals;
            prevValid[cnIdx] = true;
        }
    }
    DrainResult result;
    result.source = this;
    result.workingNode = ackTarget_->node();
    result.cooperativeNode = config_.node;
    result.generation = generation;
    result.status = DrainStatus::Completed;
    result.completed = shadowMerged_.load(std::memory_order_relaxed);
    result.stablesExpected = baseLane_->catalog().size();
    result.stablesCompleted = baseLane_->catalog().size();
    result.resolutionWaitNs = nanosBetween(waitBegin, waitEnd);
    return result;
}

void CooperativeNode::start() {
    requireState(CooperativeServiceState::Constructed,
                 "start requires Constructed (already started or stopped)");
    // Consumers first, generation admission later (openGeneration publishes
    // it): no accepted task can outrun its consumer. A spawn failure leaves
    // the state Constructed; the destructor joins whatever was spawned.
    if (boundProducerCount_ != transportLanes_.size()) {
        throw std::logic_error(
            "CooperativeNode: start requires one producer endpoint per transport lane");
    }
    // Shadow mode is unconditional (env toggle removed, see working_node).
    shadowModeActive_.store(true,
                            std::memory_order_release);
    try {
        for (const auto& lane : transportLanes_) {
            lane->consumer =
                std::thread(&CooperativeNode::consumerMain, this, std::ref(*lane));
            lane->consumerId = lane->consumer.get_id();
        }
    } catch (...) {
        stop();
        join();
        throw;
    }

    // Synchronous startup handshake: production callers never observe a
    // nominally started service whose consumer affinity failed in the
    // background. Consumers publish placement before entering their ring
    // loops; no generation admission can open until every lane is ready.
    for (;;) {
        bool allReported = true;
        for (const auto& lane : transportLanes_) {
            if (lane->startupState.load(std::memory_order_acquire) == 0) {
                allReported = false;
                break;
            }
        }
        if (allReported) {
            break;
        }
        _mm_pause();
    }
    for (const auto& lane : transportLanes_) {
        if (lane->startupState.load(std::memory_order_acquire) != 2) {
            continue;
        }
        const std::uint32_t worker = lane->worker;
        const int requestedCpu = lane->requestedCpu;
        const int error = lane->startupError.load(std::memory_order_relaxed);
        stop();
        join();
        throw std::logic_error(
            "CooperativeNode consumer worker " + std::to_string(worker) +
            " could not start on physical CPU " +
            std::to_string(requestedCpu) + ": " +
            std::system_category().message(error));
    }
    serviceState_.store(CooperativeServiceState::StartedIdle,
                        std::memory_order_release);
}

void CooperativeNode::openGeneration(GenerationId generation,
                                     std::span<const Stable> expected) {
    if (generation == 0) {
        throw std::invalid_argument(
            "CooperativeNode::openGeneration generation 0 is not a valid generation");
    }
    requireState(CooperativeServiceState::StartedIdle,
                 "openGeneration requires StartedIdle (a generation is still "
                 "in flight or the service is not running)");
    if (expected.empty()) {
        throw std::invalid_argument(
            "CooperativeNode::openGeneration requires a non-empty expected set");
    }
    if (expected.size() > stableCapacity_) {
        throw std::invalid_argument(
            "CooperativeNode::openGeneration expected set exceeds the CN stable capacity");
    }
    // Validate and tag through the dense index; a validation failure rolls
    // the partial tags back and publishes nothing (the service stays
    // StartedIdle and a corrected set may be opened afterwards).
    std::size_t tagged = 0;
    try {
        for (const Stable& descriptor : expected) {
            if (descriptor.generation != generation) {
                throw std::invalid_argument(
                    "CooperativeNode::openGeneration descriptor generation mismatch");
            }
            if (descriptor.shard.value() >= shardMap_->shardCount()) {
                throw std::invalid_argument(
                    "CooperativeNode::openGeneration descriptor shard outside the ShardMap");
            }
            const std::uint32_t key = stableKey(descriptor.shard, descriptor.anchor);
            const std::int32_t slotIndex = stableIndexByKey_[key];
            if (slotIndex < 0) {
                throw std::invalid_argument(
                    "CooperativeNode::openGeneration descriptor (shard, anchor) is not "
                    "owned by this node");
            }
            StableSlot& slot = stableSlots_[static_cast<std::size_t>(slotIndex)];
            if (slot.expectedGeneration == generation) {
                throw std::invalid_argument(
                    "CooperativeNode::openGeneration duplicate descriptor");
            }
            slot.expectedGeneration = generation;
            ++tagged;
        }
    } catch (...) {
        for (std::size_t i = 0; i < tagged; ++i) {
            const std::uint32_t key = stableKey(expected[i].shard, expected[i].anchor);
            stableSlots_[static_cast<std::size_t>(stableIndexByKey_[key])]
                .expectedGeneration = 0;
        }
        throw;
    }

    expectedSize_ = expected.size();
    failureSize_.store(0, std::memory_order_release);
    // The per-generation counter baseline: cumulative ring counters at open
    // time. Producers of this generation cannot have enqueued yet (the
    // admission gate opens below), and the previous generation fully
    // drained before this state, so the snapshots are quiescent.
    for (std::size_t i = 0; i < transportLanes_.size(); ++i) {
        opening_[i] = LaneCounterSnapshot{
            transportLanes_[i]->ring->accepted(),
            transportLanes_[i]->ring->completed(),
            transportLanes_[i]->failed.load(std::memory_order_acquire)};
    }
    openGeneration_.store(generation, std::memory_order_release);
    serviceState_.store(CooperativeServiceState::Open, std::memory_order_release);
    generationAdmissionOpen_.store(true, std::memory_order_release);
}

EnqueueResult CooperativeNode::enqueueInstall(std::size_t transportLane,
                                              InstallTask&& task) noexcept {
    if (!generationAdmissionOpen_.load(std::memory_order_acquire)) {
        return EnqueueResult::RejectedAdmissionClosed;
    }
    if (task.cooperative_node != config_.node) {
        return EnqueueResult::RejectedWrongCooperativeNode;
    }
    if (task.shard != shard_) {
        return EnqueueResult::RejectedWrongShard;
    }
    if (task.generation != openGeneration_.load(std::memory_order_acquire)) {
        return EnqueueResult::RejectedWrongGeneration;
    }
    if (transportLane >= transportLanes_.size()) {
        return EnqueueResult::RejectedAdmissionClosed;
    }
    TransportLane& lane = *transportLanes_[transportLane];
    if (!lane.ring->tryEnqueue(std::move(task))) {
        // Admission was open at the gate above: the ring is full, unless a
        // concurrent closeGeneration landed in between (either answer is
        // honest; classify by the current admission state).
        return generationAdmissionOpen_.load(std::memory_order_acquire)
                   ? EnqueueResult::RejectedQueueFull
                   : EnqueueResult::RejectedAdmissionClosed;
    }
    return EnqueueResult::Accepted;
}

void CooperativeNode::closeGeneration(GenerationId generation) {
    requireState(CooperativeServiceState::Open, "closeGeneration requires Open");
    if (openGeneration_.load(std::memory_order_acquire) != generation) {
        throw std::logic_error("CooperativeNode: closeGeneration generation mismatch");
    }
    // The CN-level admission barrier only. The rings stay open: their
    // one-way shutdown close happens in stop(), at framework shutdown.
    generationAdmissionOpen_.store(false, std::memory_order_release);
    serviceState_.store(CooperativeServiceState::Closed,
                        std::memory_order_release);
}

DrainResult CooperativeNode::drainGeneration(GenerationId generation) {
    requireState(CooperativeServiceState::Closed,
                 "drainGeneration requires Closed (open -> close first, and "
                 "each generation drains exactly once)");
    if (openGeneration_.load(std::memory_order_acquire) != generation) {
        throw std::logic_error("CooperativeNode: drainGeneration generation mismatch");
    }
    serviceState_.store(CooperativeServiceState::Draining,
                        std::memory_order_release);

    // ---- Completion wait: every ACCEPTED task of THIS generation resolved
    // (committed or failed), per transport lane, as deltas against the open
    // snapshot. Ring emptiness is never the condition: a popped task
    // mid-install keeps the accepted delta ahead of completed + failed.
    // The accepted delta is final (the admission barrier is closed and every
    // producer has passed the generation's enqueue-complete barrier by
    // contract), so this terminates exactly when the last accepted install
    // commits or fails.
    const auto waitBegin = std::chrono::steady_clock::now();
    for (;;) {
        bool resolved = true;
        for (std::size_t i = 0; i < transportLanes_.size(); ++i) {
            const std::uint64_t acceptedDelta =
                transportLanes_[i]->ring->accepted() - opening_[i].accepted;
            const std::uint64_t completedDelta =
                transportLanes_[i]->ring->completed() - opening_[i].completed;
            const std::uint64_t failedDelta =
                transportLanes_[i]->failed.load(std::memory_order_acquire) -
                opening_[i].failed;
            if (acceptedDelta != completedDelta + failedDelta) {
                resolved = false;
                break;
            }
        }
        if (resolved) {
            break;
        }
        _mm_pause();
    }
    const auto waitEnd = std::chrono::steady_clock::now();

    DrainResult result;
    result.source = this;
    result.workingNode = ackTarget_->node();
    result.cooperativeNode = config_.node;
    result.generation = generation;
    result.resolutionWaitNs = nanosBetween(waitBegin, waitEnd);
    for (std::size_t i = 0; i < transportLanes_.size(); ++i) {
        closing_[i] = LaneCounterSnapshot{
            transportLanes_[i]->ring->accepted(),
            transportLanes_[i]->ring->completed(),
            transportLanes_[i]->failed.load(std::memory_order_acquire)};
        result.accepted += closing_[i].accepted - opening_[i].accepted;
        result.completed += closing_[i].completed - opening_[i].completed;
        result.failed += closing_[i].failed - opening_[i].failed;
    }

    // ---- Completion gate: zero failures AND the completed Stable tag set
    // equal to the expected tag set. A Stable that never arrived — or
    // failed validation — keeps the sets unequal, as does an unexpected
    // extra completion. The scan runs once per drain over the fixed slots
    // (never on the enqueue/install path).
    std::uint64_t expectedMissing = 0;
    for (const StableSlot& slot : stableSlots_) {
        const GenerationId completed =
            slot.completedGeneration.load(std::memory_order_acquire);
        if (completed == generation) {
            ++result.stablesCompleted;
        }
        if (slot.expectedGeneration == generation &&
            completed != generation) {
            ++expectedMissing;
        }
    }
    result.stablesExpected = expectedSize_;

    const std::size_t retained =
        std::min(failureSize_.load(std::memory_order_acquire), failureSlots_.size());
    if (retained > 0) {
        result.firstError = failureSlots_.front().error.data();
    }
    if (result.failed == 0 && expectedMissing > 0) {
        result.firstError =
            "generation Stables incomplete: expected " +
            std::to_string(expectedSize_) + ", completed " +
            std::to_string(result.stablesCompleted);
    }

    if (result.failed == 0 && expectedMissing == 0 &&
        result.stablesCompleted == result.stablesExpected) {
        result.status = DrainStatus::Completed;
    } else {
        result.status = DrainStatus::Failed;
        if (result.firstError.empty()) {
            result.firstError = "generation incomplete";
        }
    }
    // Never an acknowledgement here: the WorkingNode-side aggregation
    // (Task 7E-3 reportCooperativeCompletion) consumes this immutable
    // report and owns the exactly-once acknowledgeFrozen.
    lastResult_ = result;
    serviceState_.store(CooperativeServiceState::StartedIdle,
                        std::memory_order_release);
    return result;
}

void CooperativeNode::stop() noexcept {
    // A framework owner may already have joined the consumers and then
    // destroyed its WN-side delegated readers. In that state this method
    // must be a true no-op: dereferencing the historical non-owning mailbox
    // bindings after they were intentionally released would be a UAF.
    if (serviceState_.load(std::memory_order_acquire) ==
        CooperativeServiceState::Joined) {
        return;
    }
    // Read admission closes before consumer exit. Framework shutdown joins
    // WN readers first, so no normal requester races this transition; a late
    // submitter fails closed instead of waiting for a retired consumer.
    for (const auto& lane : transportLanes_) {
        for (DelegatedReadSlot* slot : lane->readSlots) {
            if (slot != nullptr) {
                slot->admissionClosed_.store(true, std::memory_order_release);
            }
        }
    }
    stopRequested_.store(true, std::memory_order_release);
    // The one-way ring admission close of the framework lifetime. The rings
    // stay open across generations; this is the only close, and it is
    // idempotent like the rest of stop().
    for (const auto& lane : transportLanes_) {
        lane->ring->closeForShutdown();
    }
    if (serviceState_.load(std::memory_order_acquire) !=
        CooperativeServiceState::Joined) {
        serviceState_.store(CooperativeServiceState::Stopped,
                            std::memory_order_release);
    }
}

void CooperativeNode::join() {
    if (serviceState_.load(std::memory_order_acquire) ==
        CooperativeServiceState::Joined) {
        return;
    }
    for (const auto& lane : transportLanes_) {
        if (lane->consumer.joinable()) {
            lane->consumer.join();
        }
    }
    serviceState_.store(CooperativeServiceState::Joined,
                        std::memory_order_release);
}

std::optional<Value> CooperativeNode::lookupBase(Key key) const {
    if (key < 0)
        throw std::invalid_argument("lookup key is outside the non-negative domain");
    const ShardPlacement& placement =
        shardMap_->route(static_cast<std::uint64_t>(key));
    if (placement.cooperativeNode != node())
        throw std::invalid_argument("lookup key routes to a different CooperativeNode");
    if (placement.shard != shard_ || baseLane_ == nullptr)
        throw std::logic_error("configured CooperativeNode lacks routed BaseLane");
    return lookupBaseRouted(key);
}

std::optional<Value> CooperativeNode::lookupBaseRouted(Key key) const {
    if (baseLane_ == nullptr)
        throw std::logic_error("configured CooperativeNode lacks routed BaseLane");
    return baseLane_->lookupRouted(static_cast<std::uint64_t>(key));
}

std::uint64_t CooperativeNode::accepted() const noexcept {
    std::uint64_t total = 0;
    for (const auto& lane : transportLanes_) {
        total += lane->ring->accepted();
    }
    return total;
}

std::uint64_t CooperativeNode::completed() const noexcept {
    std::uint64_t total = 0;
    for (const auto& lane : transportLanes_) {
        total += lane->ring->completed();
    }
    return total;
}

std::uint64_t CooperativeNode::failed() const noexcept {
    std::uint64_t total = 0;
    for (const auto& lane : transportLanes_) {
        total += lane->failed.load(std::memory_order_acquire);
    }
    return total;
}

std::uint64_t CooperativeNode::consumerServiceNs() const noexcept {
    std::uint64_t total = 0;
    for (const auto& lane : transportLanes_) total += lane->serviceNs;
    return total;
}

CooperativeNode::DelegatedReadServiceStats
CooperativeNode::delegatedReadStats() const noexcept {
    DelegatedReadServiceStats total;
    for (const auto& lane : transportLanes_) {
#if CHAT_RUNTIME_TESTING
        total.batches += lane->delegatedReadBatches.load(std::memory_order_relaxed);
        total.keys += lane->delegatedReadKeys.load(std::memory_order_relaxed);
        total.installQuotaServices += lane->quotaInstallServices.load(
            std::memory_order_relaxed);
        total.qWaitNs += lane->dbgQWaitNs;
        total.svcNs += lane->dbgSvcNs;
        total.scanSvcNs += lane->dbgScanSvcNs;
        total.scanSvcCount += lane->dbgScanSvcCount;
        total.scanCompleted += lane->dbgScanCompleted;
#else
        total.batches += lane->delegatedReadBatches;
        total.keys += lane->delegatedReadKeys;
        total.installQuotaServices += lane->quotaInstallServices;
        total.qWaitNs += lane->dbgQWaitNs;
        total.svcNs += lane->dbgSvcNs;
        total.scanSvcNs += lane->dbgScanSvcNs;
        total.scanSvcCount += lane->dbgScanSvcCount;
        total.scanCompleted += lane->dbgScanCompleted;
#endif
    }
    return total;
}

std::vector<ShardId> CooperativeNode::ownedShards() const {
    return {shard_};
}

std::vector<InstallFailure> CooperativeNode::failures() const {
    std::vector<InstallFailure> out;
    const std::size_t retained =
        std::min(failureSize_.load(std::memory_order_acquire), failureSlots_.size());
    out.reserve(retained);
    for (std::size_t i = 0; i < retained; ++i) {
        const FailureSlot& slot = failureSlots_[i];
        out.push_back(InstallFailure{slot.generation, slot.shard,
                                     slot.cooperativeNode, slot.anchor,
                                     slot.stableIndex, slot.sequence,
                                     slot.epoch, slot.error.data()});
    }
    return out;
}

const BaseLane* CooperativeNode::laneForTesting(ShardId shard) const noexcept {
    return shard == shard_ ? baseLane_.get() : nullptr;
}

const SpscRing* CooperativeNode::ringStorageForTesting(
    std::size_t transportLane) const noexcept {
    return transportLane < transportLanes_.size()
               ? transportLanes_[transportLane]->ring.get()
               : nullptr;
}

std::thread::id CooperativeNode::consumerIdForTesting(
    std::size_t transportLane) const noexcept {
    return transportLane < transportLanes_.size()
               ? transportLanes_[transportLane]->consumerId
               : std::thread::id();
}

std::vector<ConsumerCpuPlacement> CooperativeNode::consumerCpuPlacement() const {
    std::vector<ConsumerCpuPlacement> placement;
    placement.reserve(transportLanes_.size());
    for (const auto& lane : transportLanes_) {
        placement.push_back(ConsumerCpuPlacement{
            lane->worker, lane->requestedCpu,
            lane->observedCpu.load(std::memory_order_acquire)});
    }
    return placement;
}

void CooperativeNode::consumerMain(TransportLane& lane) noexcept {
    int observedCpu = -1;
    int startupError = 0;
    if (lane.requestedCpu >= 0) {
        cpu_set_t requested;
        CPU_ZERO(&requested);
        CPU_SET(lane.requestedCpu, &requested);
        startupError = pthread_setaffinity_np(
            pthread_self(), sizeof(requested), &requested);
        if (startupError == 0) {
            observedCpu = sched_getcpu();
            if (observedCpu < 0) {
                startupError = errno != 0 ? errno : EIO;
            } else if (observedCpu != lane.requestedCpu) {
                startupError = EIO;
            }
        }
    } else {
        // Unpinned mode is explicit and remains usable in unit tests. The
        // best-effort observation is still useful diagnostic evidence.
        observedCpu = sched_getcpu();
    }
    lane.observedCpu.store(observedCpu, std::memory_order_relaxed);
    lane.startupError.store(startupError, std::memory_order_relaxed);
    lane.startupState.store(startupError == 0 ? 1 : 2,
                            std::memory_order_release);
    if (startupError != 0) {
        return;
    }

    InstallTask task;
    if (lane.readSlotCount == 0) {
        // Keep the original install-only loop intact for direct-read and put
        // configurations. Delegated-read arbitration must add no branch or
        // read-slot cache-line traffic to a lane that has no mailbox.
        for (;;) {
            if (lane.ring->tryDequeue(task)) {
                processInstall(lane, task);
                continue;
            }
            if (shadowModeActive_.load(std::memory_order_acquire) &&
                claimShadowWork(lane.worker)) {
                continue;
            }
            const bool stop = stopRequested_.load(std::memory_order_acquire);
            const bool unresolved =
                lane.ring->accepted() !=
                lane.ring->completed() + lane.failed.load(std::memory_order_acquire);
            if (stop && !unresolved) return;
            _mm_pause();
        }
    }

    constexpr std::uint32_t kReadBatchQuota = 8;
    std::uint32_t consecutiveReadBatches = 0;
    // One readiness scan per loop iteration (the Ready line is contested
    // cross-NUMA; every extra acquire load on it is expensive). The found
    // position is reused for service and for the stop-condition check.
    auto findReadySlot = [&]() -> int {
        for (std::uint32_t s = 0; s < kReadSlotsPerLane; ++s) {
            const std::uint32_t pos =
                (lane.readCursor + s) % kReadSlotsPerLane;
            DelegatedReadSlot* slot = lane.readSlots[pos];
            if (slot != nullptr &&
                slot->state_.load(std::memory_order_acquire) ==
                    DelegatedReadSlotState::Ready) {
                return static_cast<int>(pos);
            }
        }
        return -1;
    };
    auto findReadyScanSlot = [&]() -> int {
        for (std::uint32_t s = 0; s < lane.scanSlotCount; ++s) {
            const std::uint32_t pos =
                (lane.scanCursor + s) % kScanSlotsPerWorker;
            ScanDelegateSlot* slot = lane.scanSlots[pos];
            if (slot == nullptr) continue;
            const ScanDelegateSlotState st =
                slot->state_.load(std::memory_order_acquire);
            if (st == ScanDelegateSlotState::Ready ||
                st == ScanDelegateSlotState::Running) {
                return static_cast<int>(pos);
            }
        }
        return -1;
    };
    for (;;) {
        const int readyPos = findReadySlot();
        const int readyScanPos = findReadyScanSlot();

        // Read-first, but no more than eight batch services can pass a
        // queued install task. The attempt to dequeue is the authoritative
        // test; ring emptiness alone never becomes a completion condition.
        // A delegated scan service counts as one read batch exactly.
        if (readyPos >= 0 && consecutiveReadBatches < kReadBatchQuota) {
            lane.readCursor = (readyPos + 1) % kReadSlotsPerLane;
            processDelegatedRead(lane, *lane.readSlots[readyPos]);
            ++consecutiveReadBatches;
            continue;
        }
        if (readyScanPos >= 0 && consecutiveReadBatches < kReadBatchQuota) {
            lane.scanCursor = (readyScanPos + 1) % kScanSlotsPerWorker;
            processDelegatedScan(lane, *lane.scanSlots[readyScanPos]);
            ++consecutiveReadBatches;
            continue;
        }
        if (lane.ring->tryDequeue(task)) {
            if (consecutiveReadBatches >= kReadBatchQuota) {
#if CHAT_RUNTIME_TESTING
                lane.quotaInstallServices.fetch_add(1, std::memory_order_relaxed);
#else
                ++lane.quotaInstallServices;
#endif
            }
            processInstall(lane, task);
            consecutiveReadBatches = 0;
            continue;
        }
        // A pending shadow merge is rotation backpressure: the WN serialize
        // waits for shadowOutstanding_ to drain before the next transport
        // may publish, and the read branches above have no quota path to
        // shadow work, so a saturated read stream would starve the merge
        // and wedge the rotation protocol. Alternate one guaranteed shadow
        // claim with the read fallback service while a merge is pending.
        // claimShadowWork degrades to two read-only loads once the anchors
        // are exhausted, so the idle cost is bounded.
        if (shadowModeActive_.load(std::memory_order_acquire) &&
            shadowGeneration_.load(std::memory_order_acquire) != 0 &&
            claimShadowWork(lane.worker)) {
            continue;
        }
        if (readyPos >= 0) {
            lane.readCursor = (readyPos + 1) % kReadSlotsPerLane;
            processDelegatedRead(lane, *lane.readSlots[readyPos]);
            ++consecutiveReadBatches;
            continue;
        }
        if (readyScanPos >= 0) {
            lane.scanCursor = (readyScanPos + 1) % kScanSlotsPerWorker;
            processDelegatedScan(lane, *lane.scanSlots[readyScanPos]);
            ++consecutiveReadBatches;
            continue;
        }
        // A momentarily empty ring, a drained generation or a not-yet-opened
        // next generation are NOT exit conditions: the service is persistent
        // and only framework shutdown (stop with every accepted task
        // resolved) retires the consumer. Our shadow-work claim stays in the
        // arbitrated loop as well.
        if (shadowModeActive_.load(std::memory_order_acquire) &&
            claimShadowWork(lane.worker)) {
            continue;
        }
        const bool stop = stopRequested_.load(std::memory_order_acquire);
        const bool unresolved =
            lane.ring->accepted() !=
            lane.ring->completed() + lane.failed.load(std::memory_order_acquire) ||
            readyPos >= 0 || readyScanPos >= 0;
        if (stop && !unresolved) {
            return;
        }
        _mm_pause();
    }
}

void CooperativeNode::processInstall(TransportLane& lane, InstallTask& task) noexcept {
    const auto serviceBegin = std::chrono::steady_clock::now();
    // Test hold point (never armed in production): the task is popped but
    // neither completed nor failed while the hook holds.
    if (installHookArmed_.load(std::memory_order_acquire)) {
        installHook_(installHookContext_, task);
    }
    try {
        (void)installer_.install(*baseLane_, task, lane.worker);
        if (!recordStableCompletion(task)) {
            throw std::invalid_argument("duplicate Stable completion across transport lanes");
        }
        lane.ring->markCompleted();
    } catch (const std::exception& error) {
        // The lane's two-phase validation rejects BEFORE any tree mutation, so
        // a failed task is resolved but never marked completed.
        recordFailure(lane, task, error.what());
        lane.failed.fetch_add(1, std::memory_order_release);
    }
    lane.serviceNs += nanosBetween(serviceBegin, std::chrono::steady_clock::now());
}

void CooperativeNode::processDelegatedRead(TransportLane& lane,
                                           DelegatedReadSlot& slot) noexcept {
    const auto serviceBegin = std::chrono::steady_clock::now();
    slot.detectNs = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            serviceBegin.time_since_epoch()).count());
    lane.dbgQWaitNs += slot.submitNs != 0 ? slot.detectNs - slot.submitNs : 0;
    // Ready acquire pairs with the WN producer's publication. This consumer
    // is the mailbox's only result writer; Complete release publishes every
    // result before the WN coroutine resumes.
#if CHAT_RUNTIME_TESTING
    if (delegatedReadHookArmed_.load(std::memory_order_acquire)) {
        delegatedReadHook_(delegatedReadHookContext_);
    }
#endif
    const std::size_t count = slot.count_;
    const bool directoryReady =
        baseReadDirectoryReady_.load(std::memory_order_acquire);
    const BaseLane* const* const directory = baseReadDirectory_.data();
    if (directoryReady) {
        // Interleave small groups of keys' descents: each lookupValueStep
        // performs exactly one dependent memory action, so while one key's
        // load is in flight the other keys in the group make progress.
        // Width is the shared build-time constant kDelegatedReadGroupKeys.
        constexpr std::size_t kDelegatedReadInterleave = kDelegatedReadGroupKeys;
        constexpr std::size_t kMaxDelegatedReadInterleave = 16;
        static_assert(kDelegatedReadInterleave <= kMaxDelegatedReadInterleave);
        for (std::size_t groupBegin = 0; groupBegin < count;
             groupBegin += kDelegatedReadInterleave) {
            const std::size_t groupSize =
                (count - groupBegin < kDelegatedReadInterleave)
                    ? count - groupBegin
                    : kDelegatedReadInterleave;
            ARTPOOL_OLC::LookupStepper steppers[kMaxDelegatedReadInterleave];
            const BaseLane* lanes[kMaxDelegatedReadInterleave];
            bool finished[kMaxDelegatedReadInterleave] = {};
            for (std::size_t j = 0; j < groupSize; ++j) {
                const Key key = slot.keys_[groupBegin + j];
                const ShardPlacement& placement =
                    shardMap_->route(static_cast<std::uint64_t>(key));
                lanes[j] = directory[placement.cooperativeNode.value()];
                steppers[j].begin(static_cast<std::uint64_t>(key));
            }
            std::size_t remaining = groupSize;
            while (remaining != 0) {
                for (std::size_t j = 0; j < groupSize; ++j) {
                    if (finished[j]) continue;
                    if (lanes[j]->lookupValueStep(steppers[j])) {
                        finished[j] = true;
                        --remaining;
                        slot.present_[groupBegin + j] =
                            steppers[j].result.has_value() ? 1 : 0;
                        if (steppers[j].result) {
                            slot.values_[groupBegin + j] = *steppers[j].result;
                        }
                    }
                }
            }
            // The group is fully written: record its completion time so the
            // WN can compute streaming per-key availability latency. Plain
            // store is fine - the WN only reads these after Complete.
            slot.groupCompleteNs[groupBegin / kDelegatedReadInterleave] =
                static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
        }
    } else {
        for (std::size_t index = 0; index < count; ++index)
            slot.present_[index] = 0;
    }
#if CHAT_RUNTIME_TESTING
    lane.delegatedReadBatches.fetch_add(1, std::memory_order_relaxed);
    lane.delegatedReadKeys.fetch_add(count, std::memory_order_relaxed);
#else
    ++lane.delegatedReadBatches;
    lane.delegatedReadKeys += count;
#endif
    slot.failed_ = !directoryReady;
    slot.completeNs = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    lane.dbgSvcNs += slot.completeNs - slot.detectNs;
    slot.state_.store(DelegatedReadSlotState::Complete, std::memory_order_release);
#if CHAT_RUNTIME_TESTING
    if (delegatedReadCompletionHookArmed_.load(std::memory_order_acquire)) {
        delegatedReadCompletionHook_(delegatedReadCompletionHookContext_, slot);
    }
#endif
    lane.serviceNs += nanosBetween(serviceBegin, std::chrono::steady_clock::now());
}

void CooperativeNode::processDelegatedScan(TransportLane& lane,
                                           ScanDelegateSlot& slot) noexcept {
    // Interleaved Base scanning: attach a resumable cursor on Ready, then
    // advance it by a large work budget per service round. An E100 page
    // finishes in a single round (per-slot visits keep completions
    // staggered so the WN overlaps its local merge with the wait), while
    // genuinely long scans still yield and resume by their emitted offset.
    std::size_t index = kScanSlotsPerWorker;
    for (std::uint32_t i = 0; i < lane.scanSlotCount; ++i) {
        if (lane.scanSlots[i] == &slot) {
            index = i;
            break;
        }
    }
    if (index >= kScanSlotsPerWorker) {
        return;  // bound at configure time; unreachable by construction
    }
    ARTPOOL_OLC::ScanCursor& cursor = lane.scanSteppers[index];
    if (slot.state() == ScanDelegateSlotState::Ready) {
        ARTPOOL_OLC::beginScan(cursor, baseLane_->tree(), slot.startKey_,
                               ~std::uint64_t{0}, nullptr, 16);
        slot.state_.store(ScanDelegateSlotState::Running,
                          std::memory_order_release);
    }

    constexpr std::size_t kScanStepBudget = 4096;  // node snapshots per round
    const auto svcBegin = std::chrono::steady_clock::now();
    const ARTPOOL_OLC::ScanStepStatus status = ARTPOOL_OLC::stepScan(
        cursor, baseLane_->tree(), slot.entries_ + cursor.emitted,
        slot.requestCount_ - cursor.emitted, kScanStepBudget);
    lane.dbgScanSvcNs += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - svcBegin)
            .count());
    ++lane.dbgScanSvcCount;

    switch (status) {
        case ARTPOOL_OLC::ScanStepStatus::Yielded:
            return;  // come back next service round
        case ARTPOOL_OLC::ScanStepStatus::PageFull:
        case ARTPOOL_OLC::ScanStepStatus::RangeEnd:
        case ARTPOOL_OLC::ScanStepStatus::TreeEnd:
        case ARTPOOL_OLC::ScanStepStatus::RetryExhausted: {
            slot.resultCount_ = cursor.emitted;
            slot.resumeKey_ = cursor.resumeKey;
            slot.status_ =
                status == ARTPOOL_OLC::ScanStepStatus::TreeEnd
                    ? static_cast<std::uint8_t>(
                          ARTPOOL_OLC::ScanStatus::Complete)
                    : (status ==
                               ARTPOOL_OLC::ScanStepStatus::RetryExhausted
                           ? static_cast<std::uint8_t>(
                                 ARTPOOL_OLC::ScanStatus::RetryExhausted)
                           : static_cast<std::uint8_t>(
                                 ARTPOOL_OLC::ScanStatus::LimitReached));
            ++lane.dbgScanCompleted;
            slot.completedFlag_.store(true, std::memory_order_release);
            slot.state_.store(ScanDelegateSlotState::Complete,
                              std::memory_order_release);
            return;
        }
        case ARTPOOL_OLC::ScanStepStatus::Aborted:
            return;  // no abort flag on the CN; unreachable by contract
    }
}


bool CooperativeNode::recordStableCompletion(const InstallTask& task) noexcept {
    // The enqueue gate rejected out-of-map shards, so the dense index is
    // always in range; a lane-validated install always hits an owned slot
    // (the lane's catalog membership check precedes any mutation).
    const std::uint32_t key = stableKey(task.shard, task.anchor);
    const std::int32_t slot = stableIndexByKey_[key];
    if (slot >= 0) {
        GenerationId previous = stableSlots_[static_cast<std::size_t>(slot)]
                                    .completedGeneration.load(
                                        std::memory_order_acquire);
        while (previous != task.generation) {
            if (stableSlots_[static_cast<std::size_t>(slot)]
                    .completedGeneration.compare_exchange_weak(
                        previous, task.generation, std::memory_order_release,
                        std::memory_order_acquire)) {
                return true;
            }
        }
    }
    return false;
}

void CooperativeNode::recordFailure(TransportLane& lane,
                                    const InstallTask& task,
                                    const char* error) noexcept {
    (void)lane;
    const std::size_t claim = failureSize_.fetch_add(1, std::memory_order_relaxed);
    if (claim >= failureSlots_.size()) {
        return;  // retention bound reached; the exact failed counter still counts it
    }
    FailureSlot& slot = failureSlots_[claim];
    slot.generation = task.generation;
    slot.shard = task.shard;
    slot.cooperativeNode = task.cooperative_node;
    slot.anchor = task.anchor;
    slot.stableIndex = task.stable_index;
    slot.sequence = task.sequence;
    slot.epoch = task.epoch;
    // Bounded copy without allocation: length-capped into the fixed
    // 256-byte slot, always NUL-terminated.
    const std::size_t length = std::char_traits<char>::length(error);
    const std::size_t bounded = std::min(length, slot.error.size() - 1);
    std::copy_n(error, bounded, slot.error.data());
    slot.error[bounded] = '\0';
}

}  // namespace chat
