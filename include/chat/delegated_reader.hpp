#ifndef CHAT_DELEGATED_READER_HPP
#define CHAT_DELEGATED_READER_HPP

// Fixed-mailbox delegated Base read module.
//
// DelegatedReader is the WN-facing module. It owns local probing, fixed
// mailbox selection and result placement. Each mailbox has exactly one WN
// producer and one already-existing CooperativeNode transport consumer; it is
// deliberately distinct from the InstallTask SPSC ring.

#include "chat/working_node.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace chat {

class CooperativeNode;

enum class ReadPathMode : std::uint8_t {
    Direct,
    Delegated,
    Auto,
};

// The production build normally contains exactly one adapter.  The `auto`
// CMake build is intentionally benchmark-only and contains both adapters so
// the paired runtime harness can select one without changing the mailbox or
// CN protocol.
enum class CoroutineRuntime : std::uint8_t {
    Cpp20,
    Boost,
};

// CN-side delegated-read service interleave width: the consumer advances
// this many keys' descents together, so each dependent load of one key
// overlaps the other keys' loads in the group. The consumer stamps one
// completion time per group of this size (groupCompleteNs), and the WN
// collection side strides by the same constant.
// 16 was A/B-tested at 192+192 C4 (results/2026-08-23/itl16-ab): no
// svc or throughput gain -- per-key cost is per-core throughput bound,
// not MLP bound -- and stream latency coarsened. Kept at 8.
inline constexpr std::size_t kDelegatedReadGroupKeys = 8;

struct DelegatedReadConfig {
    std::uint32_t coroutinesPerWorker = 3;
    std::uint32_t batchCapacity = 32;
    ReadPathMode mode = ReadPathMode::Auto;
#if CHAT_COROUTINE_RUNTIME_BOOST && !CHAT_COROUTINE_RUNTIME_CPP20
    CoroutineRuntime runtime = CoroutineRuntime::Boost;
#else
    CoroutineRuntime runtime = CoroutineRuntime::Cpp20;
#endif
};

enum class DelegatedReadSlotState : std::uint8_t {
    Idle,
    Ready,
    Complete,
};

// Single-producer/single-consumer read mailbox. initialize() is called only
// during DelegatedReader::configure; lookup and CN service never allocate.
class DelegatedReadSlot {
public:
    DelegatedReadSlot() = default;
    DelegatedReadSlot(const DelegatedReadSlot&) = delete;
    DelegatedReadSlot& operator=(const DelegatedReadSlot&) = delete;

    std::size_t capacity() const noexcept { return capacity_; }
    DelegatedReadSlotState state() const noexcept {
        return state_.load(std::memory_order_acquire);
    }

private:
    friend class DelegatedReader;
    friend class CooperativeNode;

    void initialize(std::size_t capacity);

    // WN producer writes these fields before publishing Ready.
    std::size_t count_ = 0;
    std::unique_ptr<Key[]> keys_;
    std::unique_ptr<std::size_t[]> outputIndexes_;
    // CN consumer writes these fields before publishing Complete.
    std::unique_ptr<Value[]> values_;
    std::unique_ptr<std::uint8_t[]> present_;
    // Published by the Ready/Complete state handoffs; it needs no separate
    // atomic access because it is never observed outside those handoffs.
    bool failed_ = false;
    std::atomic<bool> admissionClosed_{false};
    std::size_t capacity_ = 0;
    // WN-producer-local bookkeeping (the CN never touches it): the steady-
    // clock timestamp (ns since epoch) at which this mailbox was published
    // Ready. Used to time the true per-mailbox round trip at collection.
    std::uint64_t submitNs = 0;
    // CN-consumer writes one steady-clock timestamp per completed interleave
    // group (kDelegatedReadGroupKeys keys): the moment that group's results were fully written.
    // The WN reads them at collection to compute the STREAMING per-key
    // latency (group completion minus submit), which is the honest
    // availability time of each key rather than the whole-mailbox round
    // trip (the last group pins the tail, early keys are ready earlier).
    std::uint64_t groupCompleteNs[16] = {};
    // Decomposition stamps (consumer-written; safe under the Ready/Complete
    // ownership handoff): consumer first poll of this mailbox, and just
    // before the Complete release-store.
    std::uint64_t detectNs = 0;
    std::uint64_t completeNs = 0;
    alignas(64) std::atomic<DelegatedReadSlotState> state_{
        DelegatedReadSlotState::Idle};
};

enum class ScanDelegateSlotState : std::uint8_t {
    Idle,
    Ready,
    Running,
    Complete,
};

// Single-producer/single-consumer scan mailbox: one WN worker publishes a
// [startKey, requestCount) range request, the bound CN consumer
// materializes up to requestCount entries from its LOCAL Base tree and
// publishes the page back. One mailbox round trip amortizes over the whole
// page, so a delegated Base scan avoids the per-node cross-NUMA latency a
// WN-local walk would pay. Requests longer than kCapacity stay on the
// local scan path (the adapter decides).
class ScanDelegateSlot {
public:
    static constexpr std::size_t kCapacity = 128;

    ScanDelegateSlot() = default;
    ScanDelegateSlot(const ScanDelegateSlot&) = delete;
    ScanDelegateSlot& operator=(const ScanDelegateSlot&) = delete;

    void initialize() noexcept {}
    std::size_t capacity() const noexcept { return kCapacity; }
    ScanDelegateSlotState state() const noexcept {
        return state_.load(std::memory_order_acquire);
    }

    // WN producer API (the adapter is the producer; the CN consumer uses
    // the private fields through its CooperativeNode friendship).
    void publish(std::uint64_t startKey, std::uint32_t count,
                 std::uint64_t submitStamp) noexcept {
        startKey_ = startKey;
        requestCount_ = count;
        submitNs = submitStamp;
        completedFlag_.store(false, std::memory_order_relaxed);
        state_.store(ScanDelegateSlotState::Ready,
                     std::memory_order_release);
    }
    bool completed() const noexcept {
        return state_.load(std::memory_order_acquire) ==
               ScanDelegateSlotState::Complete;
    }
    void reset() noexcept {
        state_.store(ScanDelegateSlotState::Idle,
                     std::memory_order_release);
    }
    // Cheap completion flag for the abort-flagged local scans (set by
        // the CN consumer alongside Complete, cleared by publish()).
    std::atomic<bool> completedFlag_{false};
    std::size_t resultCount() const noexcept { return resultCount_; }
    std::uint64_t resumeKey() const noexcept { return resumeKey_; }
    std::uint8_t status() const noexcept { return status_; }
    const ARTPOOL_OLC::LeafEntry* entries() const noexcept {
        return entries_;
    }

private:
    friend class DelegatedReader;
    friend class CooperativeNode;

    // WN producer writes these fields before publishing Ready.
    std::uint64_t startKey_ = 0;
    std::uint32_t requestCount_ = 0;
    std::uint64_t submitNs = 0;
    // CN consumer writes these fields before publishing Complete (the
    // Ready/Complete handoff publishes them exactly like the read mailbox).
    std::size_t resultCount_ = 0;
    std::uint64_t resumeKey_ = 0;
    std::uint8_t status_ = 0;  // ARTPOOL_OLC::ScanStatus value
    ARTPOOL_OLC::LeafEntry entries_[kCapacity];

    alignas(64) std::atomic<ScanDelegateSlotState> state_{
        ScanDelegateSlotState::Idle};
};

struct DelegatedReadStats {
    // Mailbox segment sums over ALL collected mailboxes (ns): producer-side
    // completion-observe lag (collect - complete) and collect count.
    std::uint64_t respNs = 0;
    std::uint64_t collectCount = 0;
    // Reader-side per-key cost breakdown (ns, all keys): local probe
    // (possiblyContains + active/frozen descent), scheduler wait for
    // mailbox completions, and result collection CPU time.
    std::uint64_t probeNs = 0;
    std::uint64_t probeCount = 0;
    // Presence audit: lookupBatch calls whose batch frozen hold was non-null
    // (i.e. a frozen generation existed). Tells what fraction of reads pay
    // any frozen access at all.
    std::uint64_t frozenPresentBatches = 0;
    std::uint64_t waitNs = 0;
    std::uint64_t collectNs = 0;
    std::uint64_t localHits = 0;
    std::uint64_t delegatedBatches = 0;
    std::uint64_t delegatedKeys = 0;
    std::uint64_t delegatedFullBatches = 0;
    std::uint64_t delegatedPartialBatches = 0;
    std::uint64_t directBatches = 0;
    std::uint64_t directReliefBatches = 0;
    // True per-mailbox round-trip latency (Ready -> collected Complete),
    // sampled at 1/16: the honest delegated-read latency (the per-key
    // latency of every key in a mailbox shares its round trip). The
    // dispatch-window wall time is a throughput/scheduling figure, not a
    // latency, and is no longer reported as one.
    std::uint64_t mailboxRtNs = 0;
    std::uint64_t mailboxRtSamples = 0;
    std::uint64_t mailboxRtBuckets[40] = {};
    std::uint64_t mailboxRtMaxNs = 0;
    // Streaming per-key latency (per-group completion minus submit), the
    // honest per-key availability time. Early interleave groups complete
    // early, so this is lower than the whole-mailbox round trip.
    std::uint64_t streamLatNs = 0;
    std::uint64_t streamLatSamples = 0;
    std::uint64_t streamLatBuckets[40] = {};
    std::uint64_t streamLatMaxNs = 0;
};

class DelegatedReader;
inline constexpr std::uint32_t kScanSlotsPerWorker = 8;

class DelegatedReader {
public:
    explicit DelegatedReader(WorkingNode& owner) noexcept;
    ~DelegatedReader();
    DelegatedReader(const DelegatedReader&) = delete;
    DelegatedReader& operator=(const DelegatedReader&) = delete;

    // Configure-once startup seam. The reader binds every preallocated slot
    // to an existing persistent CN consumer and configures its immutable Base
    // directory. No producer queue or execution thread is created here.
    void configure(const DelegatedReadConfig& config,
                   std::span<const CooperativeNode* const> cnRegistry);

    // Boost.Context stacks are intentionally created on their eventual WN
    // workload core, before the timed/read hot path.  This is a no-op for the
    // C++20 state-machine adapter.  It is configure-once per WorkerContext
    // identity and never creates a thread.
    void prepareWorker(WorkingNode::WorkerContext& worker);

    // Direct uses WorkingNode's existing direct path. Delegated/Auto probe
    // active -> frozen once; local misses get their Base result from the CN
    // slot and never re-probe active/frozen when the slot completes.
    void lookupBatch(WorkingNode& wn, std::span<const Key> keys,
                     std::span<std::optional<Value>> results,
                     WorkingNode::WorkerContext& worker);

    const DelegatedReadConfig& config() const noexcept { return config_; }
    // One scan mailbox per worker, bound to a CN lane at configure time.
    ScanDelegateSlot& scanSlotForWorker(std::uint32_t worker,
                                        std::uint32_t index) noexcept {
        return scanSlots_[worker * kScanSlotsPerWorker + index];
    }
    bool hasScanSlots() const noexcept { return scanSlotCount_ != 0; }
    bool configured() const noexcept { return configured_; }
    const char* runtimeName() const noexcept;
    DelegatedReadStats stats() const noexcept;
#if CHAT_RUNTIME_TESTING
    // Deterministic scheduler hold point used to publish Complete after the
    // C++20 completion sweep but before it selects an Idle slot.  This keeps
    // the Complete->Idle ownership rule testable through lookupBatch without
    // exposing producer-side slot mutation to tests.
    void setPostCompletionSweepHookForTesting(
        void (*hook)(void*, const DelegatedReadSlot&), void* context) noexcept {
        postCompletionSweepHook_ = hook;
        postCompletionSweepHookContext_ = context;
    }
#endif

private:
    struct BoostRuntime;
    struct alignas(64) WorkerStats {
        DelegatedReadStats stats{};
        bool failedClosed = false;
    };

    DelegatedReadSlot& slotFor(std::uint32_t worker, std::uint32_t coroutine) noexcept;
    std::uint32_t findIdleSlot(std::uint32_t worker) const noexcept;
    void collectSlot(DelegatedReadSlot& slot,
                     std::span<std::optional<Value>> results,
                     std::uint32_t workerIndex);
    void runDirect(WorkingNode& wn, std::span<const Key> keys,
                   std::span<std::optional<Value>> results,
                   WorkingNode::WorkerContext& worker, bool relief);
    void runCpp20(WorkingNode& wn, std::span<const Key> keys,
                  std::span<std::optional<Value>> results,
                  WorkingNode::WorkerContext& worker);
    void runBoost(WorkingNode& wn, std::span<const Key> keys,
                  std::span<std::optional<Value>> results,
                  WorkingNode::WorkerContext& worker);
    bool runtimeAvailable(CoroutineRuntime runtime) const noexcept;

    WorkingNode* owner_;
    DelegatedReadConfig config_{};
    std::unique_ptr<DelegatedReadSlot[]> slots_;
    std::unique_ptr<ScanDelegateSlot[]> scanSlots_;
    std::size_t scanSlotCount_ = 0;
    std::unique_ptr<WorkerStats[]> stats_;
    std::unique_ptr<BoostRuntime> boostRuntime_;
    std::size_t slotCount_ = 0;
    bool configured_ = false;
#if CHAT_RUNTIME_TESTING
    void (*postCompletionSweepHook_)(void*, const DelegatedReadSlot&) = nullptr;
    void* postCompletionSweepHookContext_ = nullptr;
#endif
};

}  // namespace chat

#endif  // CHAT_DELEGATED_READER_HPP
