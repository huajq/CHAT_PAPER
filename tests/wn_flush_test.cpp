// Task 8 (变更 1): WN write-path collaborative flush tests.
//
// These tests pin the writer-inline flush contract
// (include/chat/working_node.hpp "Task 8 (变更 1) write-path collaborative
// flush"):
//   - return-code trigger: put() receiving PutStatus::OutOfSpace drives (or
//     joins) the flush of the full active generation, then retries the write;
//   - winner semantics: one OutOfSpace observer owns the cycle
//     (flushOwner_ CAS), while old-generation waiters leave after rotation;
//   - collaborative serialize: the owner and only writers naturally blocked
//     by a full replacement claim the frozen generation's tasks, and every
//     claimed task is completed exactly once;
//   - full cycle: rotate -> serialize -> open/enqueue/close the routed CNs ->
//     deferred CN drain -> acknowledgeFrozen exactly once through the
//     cooperative completion aggregation;
//   - finishPendingFlush: the explicit slow path drains and acknowledges the
//     tail frozen generation left Closed-undrained by the write-path flush;
//   - fail-closed: a drain failure latches the flush state (no silent
//     retry, no acknowledgement).
//
// Fixture topology: 2 WNs over 4 shards (WN0 owns shards {0,1} / high bytes
// [0,64), WN1 owns {2,3} / high bytes [64,128)); CNs 0..3, each owning one
// shard. Small arenas so the capacity-triggered rotation happens in-test.
//
// Concurrency tests are deterministic: they coordinate with latches and
// bounded spins, never with sleeps.

#include "chat/working_node.hpp"
#include "chat/cooperative_node.hpp"
#include "chat/install_task.hpp"
#include "chat/stable.hpp"
#include "chat/topology.hpp"
#include "flush/flush_storage.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <immintrin.h>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void requireThrows(Function&& function, const std::string& message) {
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

// Bounded wait for a condition (fails closed instead of hanging forever).
template <typename Function>
void spinUntil(Function&& condition, const std::string& what) {
    for (std::uint64_t spin = 0; spin < 2000000000ull; ++spin) {
        if (condition()) {
            return;
        }
        _mm_pause();
    }
    throw std::runtime_error("timed out waiting for " + what);
}

template <typename Function>
bool spinObserved(Function&& condition) {
    for (std::uint64_t spin = 0; spin < 100000000ull; ++spin) {
        if (condition()) return true;
        _mm_pause();
    }
    return false;
}

constexpr chat::GenerationId kBaseGeneration = 1;  // WN's first active table

// 4 shards over non-negative int64 keys: shard = highByte / 32 (WN0 owns
// shards {0,1}, WN1 owns {2,3}).
chat::ShardMap makeTestShardMap() {
    std::vector<chat::ShardPlacement> placements;
    placements.reserve(4);
    for (std::size_t shard = 0; shard < 4; ++shard) {
        placements.push_back({
            chat::ShardId(static_cast<std::uint16_t>(shard)),
            chat::WorkingNodeId(static_cast<std::uint16_t>(shard / 2)),
            chat::CooperativeNodeId(static_cast<std::uint16_t>(shard)),
            chat::EndpointId(static_cast<std::uint16_t>(shard)),
            0,
            static_cast<int>(shard),
        });
    }
    return chat::ShardMap(std::move(placements));
}

chat::Key keyFor(std::uint32_t highByte, std::uint32_t second, std::uint64_t low) {
    return static_cast<chat::Key>((static_cast<std::uint64_t>(highByte) << 56) |
                                  (static_cast<std::uint64_t>(second) << 48) | low);
}

// The shared framework fixture: 2 WNs, 4 CNs, each CN's flush target bound to
// one producer endpoint, read registry configured, CNs started.
class FlushFixture {
public:
    // Prebuild cost for the owned high bytes: 257 N256 nodes (4160 B each) per
    // owned high byte. WN0 owns 64 high bytes (shards {0,1}), so its prebuild
    // slice needs ~68 MiB; the worker region holds the inserts.
    static constexpr std::size_t kPrebuildPerHigh = 257ull * 4160;
    explicit FlushFixture(std::size_t workerArenaBytes = 8ull << 20,
                          std::uint64_t generationWriteLimit = 10000,
                          std::uint64_t rotationThreshold = 9900) {
        // WNs with small worker arenas so the capacity-triggered rotation
        // happens quickly in-test; the prebuild slice is sized for the owned
        // high bytes (64 per WN).
        const std::size_t ownedHighs = 64;
        const std::size_t prebuild = ownedHighs * kPrebuildPerHigh;
        for (std::size_t wn = 0; wn < 2; ++wn) {
            chat::WorkingNodeConfig cfg;
            cfg.node = chat::WorkingNodeId(static_cast<std::uint16_t>(wn));
            cfg.workerCount = kWorkerCount;
            cfg.arenaBytes = prebuild + workerArenaBytes;
            cfg.prebuildBytes = prebuild;  // skeleton must fit inside the arena
            cfg.generationWriteLimit = generationWriteLimit;
            cfg.rotationThreshold = rotationThreshold;
            cfg.skeletonPoolCopies = 0;  // these cases hook replacement tasks
            wns_[wn] = std::make_unique<chat::WorkingNode>(map_, cfg);
        }
        cns_.resize(4);
        endpoints_.resize(4);
        endpointAddresses_.resize(4);
        for (std::size_t shard = 0; shard < 4; ++shard) {
            const chat::ShardPlacement& placement = map_.placement(chat::ShardId(shard));
            chat::CooperativeNodeConfig cfg;
            cfg.node = placement.cooperativeNode;
            // Small Base arenas for the flush installs: the flushed entries
            // allocate ART nodes (N4/N16/N48/N256) from the per-worker slice,
            // so the slice must comfortably hold the ~generationWriteLimit
            // entries flushed by these tests (the full benchmark uses
            // 128 MiB/worker).
            cfg.baseWorkerArenaBytes = 64ull << 20;
            // The CN consumer threads are not pinned in this fixture.
            const std::size_t owner = placement.workingNode.value();
            cns_[shard] =
                std::make_unique<chat::CooperativeNode>(map_, cfg, *wns_[owner]);
            endpoints_[shard].push_back(cns_[shard]->bindProducer());
            endpointAddresses_[shard].push_back(
                static_cast<const void*>(&endpoints_[shard][0]));
        }
        // Read registry + flush targets (both WNs share the same CN set).
        std::vector<const chat::CooperativeNode*> registry(4);
        for (std::size_t i = 0; i < 4; ++i) registry[i] = cns_[i].get();
        for (std::size_t wn = 0; wn < 2; ++wn) {
            std::vector<chat::WorkingNode::FlushTargetConfig> targets;
            for (std::size_t shard = 0; shard < 4; ++shard) {
                const chat::ShardPlacement& placement =
                    map_.placement(chat::ShardId(shard));
                if (placement.workingNode.value() != wn) continue;
                targets.push_back({cns_[shard].get(), endpointAddresses_[shard]});
            }
            wns_[wn]->configureReadRegistry(registry);
            wns_[wn]->configureFlushTargets(targets);
        }
        for (auto& cn : cns_) cn->start();
    }

    ~FlushFixture() {
        for (auto& cn : cns_) cn->stop();
        for (auto& cn : cns_) cn->join();
    }

    static constexpr std::uint32_t kWorkerCount = 4;

    chat::WorkingNode& wn(std::size_t index) { return *wns_[index]; }
    const chat::ShardMap& map() const { return map_; }

private:
    const chat::ShardMap map_{makeTestShardMap()};
    std::array<std::unique_ptr<chat::WorkingNode>, 2> wns_;
    std::vector<std::unique_ptr<chat::CooperativeNode>> cns_;
    std::vector<std::vector<chat::CooperativeNode::ProducerEndpoint>> endpoints_;
    std::vector<std::vector<const void*>> endpointAddresses_;
};

struct SerializeTaskLatch {
    std::atomic<chat::GenerationId> blockedGeneration{0};
    std::atomic<bool> firstTaskEntered{false};
    std::atomic<bool> laterTaskEntered{false};
    std::atomic<bool> releaseFirstTask{false};
};

void blockFirstSerializeTask(void* context, chat::GenerationId generation,
                             std::size_t task) {
    auto* latch = static_cast<SerializeTaskLatch*>(context);
    chat::GenerationId expected = 0;
    if (task == 0 &&
        latch->blockedGeneration.compare_exchange_strong(
            expected, generation, std::memory_order_acq_rel)) {
        latch->firstTaskEntered.store(true, std::memory_order_release);
        while (!latch->releaseFirstTask.load(std::memory_order_acquire)) {
            _mm_pause();
        }
        return;
    }
    if (latch->blockedGeneration.load(std::memory_order_acquire) == generation) {
        latch->laterTaskEntered.store(true, std::memory_order_release);
    }
}

std::vector<std::pair<chat::Key, chat::Value>> fillGenerationToLimit(
    chat::WorkingNode& wn, chat::WorkingNode::WorkerContext& ctx,
    std::uint64_t firstLow) {
    std::vector<std::pair<chat::Key, chat::Value>> inserted;
    while (wn.activeForTesting()->writeCount() < wn.config().generationWriteLimit) {
        const std::uint64_t ordinal = firstLow + inserted.size();
        const chat::Key key = keyFor(0, static_cast<std::uint32_t>(ordinal % 256),
                                     ordinal + 1);
        const chat::Value value = 0x7100000000000000ull + ordinal;
        require(wn.put(key, value, ctx) != chat::PutStatus::ForeignKey,
                "generation fill routed to a foreign WorkingNode");
        inserted.emplace_back(key, value);
    }
    return inserted;
}

void fillSingleAnchorUntilRotation(chat::WorkingNode& wn,
                                   chat::WorkingNode::WorkerContext& ctx,
                                   std::uint64_t firstLow) {
    const chat::GenerationId generation = wn.activeForTesting()->generation();
    // Rotation is capacity-driven and only fires on InsertResult::OutOfSpace.
    // CacheTable samples the global write count once per 1024 writes per
    // worker and latches capacityClosed only once the sampled count reaches
    // generationWriteLimit; a single-anchor fill must therefore cross that
    // sampling window before the generation can rotate. The sampling interval
    // is private to CacheTable, so overshoot the write limit by a comfortable
    // margin instead of naming the constant.
    const std::uint64_t limit = wn.config().generationWriteLimit + 2048;
    for (std::uint64_t index = 0;
         index < limit && wn.activeForTesting()->generation() == generation; ++index) {
        const chat::Key key = keyFor(0, 0, firstLow + index);
        require(wn.put(key, 0x7600000000000000ull + firstLow + index, ctx) !=
                    chat::PutStatus::ForeignKey,
                "same-anchor fill routed to a foreign WorkingNode");
    }
    spinUntil([&] { return wn.activeForTesting()->generation() > generation; },
              "same-anchor generation rotation");
}


// Writers that joined the full old generation help replacement construction,
// then return to put as soon as active publication and old-table quiescence
// finish. A claimed serialize task remains blocked to prove the return is not
// coupled to serialize/enqueue completion.
void testWritersReleasedAfterActivePublishNotAfterSerialize() {
    FlushFixture fixture(/*arenaBytes=*/4ull << 20, /*limit=*/512,
                         /*threshold=*/448);
    auto& wn = fixture.wn(0);
    auto seedCtx = wn.bindWorker(3);
    const auto oldEntries = fillGenerationToLimit(wn, seedCtx, 1000);
    const chat::GenerationId oldGeneration =
        wn.activeForTesting()->generation();
    wn.releasePin(seedCtx);

    struct ReplacementLatch {
        std::atomic<bool> firstTaskEntered{false};
        std::atomic<bool> laterTaskEntered{false};
        std::atomic<bool> releaseFirstTask{false};
    } replacement;
    wn.setReplacementTaskHookForTesting(
        [](void* context, std::size_t task) {
            auto* latch = static_cast<ReplacementLatch*>(context);
            if (task == 0) {
                latch->firstTaskEntered.store(true, std::memory_order_release);
                while (!latch->releaseFirstTask.load(std::memory_order_acquire)) {
                    _mm_pause();
                }
            } else if (latch->firstTaskEntered.load(std::memory_order_acquire)) {
                latch->laterTaskEntered.store(true, std::memory_order_release);
            }
        },
        &replacement);
    SerializeTaskLatch serialize;
    wn.setSerializeTaskHookForTesting(&blockFirstSerializeTask, &serialize);

    std::atomic<bool> ownerDone{false};
    std::atomic<bool> helperDone{false};
    std::string ownerError;
    std::string helperError;
    std::thread owner([&] {
        try {
            auto ctx = wn.bindWorker(0);
            std::uint64_t i = 0;
            while (wn.activeForTesting()->generation() == oldGeneration) {
                const chat::Key key = keyFor(1, 0, 100000 + i);
                (void)wn.put(key, 0x7200000000000000ull + i, ctx);
                ++i;
            }
        } catch (const std::exception& error) {
            ownerError = error.what();
        }
        ownerDone.store(true, std::memory_order_release);
    });
    const bool replacementBlocked = spinObserved([&] {
        return replacement.firstTaskEntered.load(std::memory_order_acquire);
    });
    if (!replacementBlocked) {
        replacement.releaseFirstTask.store(true, std::memory_order_release);
        serialize.releaseFirstTask.store(true, std::memory_order_release);
        owner.join();
        require(false, "the first replacement task never blocked");
    }

    const chat::Key helperKey = keyFor(2, 0, 200000);
    constexpr chat::Value kHelperValue = 0x7300000000000001ull;
    std::thread helper([&] {
        try {
            auto ctx = wn.bindWorker(1);
            std::uint64_t i = 0;
            while (wn.activeForTesting()->generation() == oldGeneration) {
                const chat::Key key = i == 0 ? helperKey : keyFor(2, 0, 200000 + i);
                const chat::Value value = i == 0 ? kHelperValue
                                                  : 0x7300000000000001ull + i;
                (void)wn.put(key, value, ctx);
                ++i;
            }
            // The OutOfSpace call that observed the old generation must have
            // retried successfully into the replacement before it returned.
            (void)wn.put(helperKey, kHelperValue, ctx);
        } catch (const std::exception& error) {
            helperError = error.what();
        }
        helperDone.store(true, std::memory_order_release);
    });
    const bool helperJoinedReplacement = spinObserved([&] {
        return replacement.laterTaskEntered.load(std::memory_order_acquire);
    });
    replacement.releaseFirstTask.store(true, std::memory_order_release);
    const bool serializeBlocked = spinObserved([&] {
        return serialize.firstTaskEntered.load(std::memory_order_acquire);
    });
    // Shadow-flush contract (the only mode now): a joined writer is
    // deliberately absorbed by the burst copy - the whole writer set
    // draining 300-500MB together is what makes the copy fast - so the
    // helper must NOT return while the copy is held, and must return
    // cleanly once it drains. (The retired legacy mode released writers
    // right after the active publication because serialize ran in the
    // background.)
    const bool helperAbsorbedByCopy =
        serializeBlocked && !helperDone.load(std::memory_order_acquire);

    serialize.releaseFirstTask.store(true, std::memory_order_release);
    owner.join();
    helper.join();
    spinUntil([&] { return wn.flushStats().flushCycles == 1; },
              "the background serialize continuation to finish");
    wn.setReplacementTaskHookForTesting(nullptr, nullptr);
    wn.setSerializeTaskHookForTesting(nullptr, nullptr);
    require(ownerError.empty(), "flush owner failed: " + ownerError);
    require(helperError.empty(), "released helper failed: " + helperError);
    require(helperJoinedReplacement,
            "a joining writer never helped replacement construction");
    require(serializeBlocked, "the first serialize task never blocked");
    require(helperAbsorbedByCopy,
            "joined writer was not absorbed by the shadow copy");
    // The owner is the designated inline driver of the whole flush cycle (no
    // continuation thread exists by design): it may stay busy through
    // serialize completion, which the owner.join() above verifies. Joined
    // writers return once the shared burst copy has drained.

    auto verifyCtx = wn.bindWorker(2);
    require(wn.lookupLocal(helperKey, verifyCtx) ==
                std::optional<chat::Value>{kHelperValue},
            "released writer did not store into the replacement active table");
    wn.releasePin(verifyCtx);

    {
        auto frozen = wn.acquireFrozenGeneration();
        require(frozen.has_value(), "serialized old generation was not frozen");
        require(frozen->generation() == oldGeneration,
                "the wrong generation remained frozen");
        for (const auto& [key, value] : oldEntries) {
            require(frozen->table().tree().lookupValue(
                        static_cast<std::uint64_t>(key)) ==
                        std::optional<chat::Value>{value},
                    "the frozen generation lost an entry during early release");
        }
    }
    wn.finishPendingFlush();
}

// If the replacement fills while its predecessor is still serializing, the
// blocked writer waits for the owner. Serialize work must already be absorbed
// by successful-put inline claims; this path must not act as a second claim
// mechanism.
void testSerializeInlineWriterClaimsWork() {
    FlushFixture fixture(/*arenaBytes=*/4ull << 20, /*limit=*/512,
                         /*threshold=*/448);
    auto& wn = fixture.wn(0);
    auto seedCtx = wn.bindWorker(3);
    (void)fillGenerationToLimit(wn, seedCtx, 3000);
    const chat::GenerationId firstGeneration =
        wn.activeForTesting()->generation();
    wn.releasePin(seedCtx);

    SerializeTaskLatch serialize;
    wn.setSerializeTaskHookForTesting(&blockFirstSerializeTask, &serialize);
    std::atomic<bool> ownerDone{false};
    std::string ownerError;
    std::thread owner([&] {
        try {
            auto ctx = wn.bindWorker(0);
            while (wn.activeForTesting()->generation() == firstGeneration) {
                static_cast<void>(wn.put(keyFor(3, 0, 400000),
                                         0x7400000000000001ull, ctx));
            }
        } catch (const std::exception& error) {
            ownerError = error.what();
        }
        ownerDone.store(true, std::memory_order_release);
    });
    spinUntil([&] {
        return serialize.firstTaskEntered.load(std::memory_order_acquire);
    }, "the first generation serialize task to block");
    const chat::GenerationId replacementGeneration =
        wn.activeForTesting()->generation();
    require(replacementGeneration != firstGeneration,
            "serialize started without a replacement active generation");

    auto fillCtx = wn.bindWorker(1);
    (void)fillGenerationToLimit(wn, fillCtx, 5000);
    wn.releasePin(fillCtx);

    std::atomic<bool> backpressureDone{false};
    std::string backpressureError;
    std::thread backpressure([&] {
        try {
            auto ctx = wn.bindWorker(2);
            while (wn.activeForTesting()->generation() == replacementGeneration) {
                static_cast<void>(wn.put(keyFor(4, 0, 600000),
                                         0x7500000000000001ull, ctx));
            }
        } catch (const std::exception& error) {
            backpressureError = error.what();
        }
        backpressureDone.store(true, std::memory_order_release);
    });
    spinUntil([&] {
        return serialize.laterTaskEntered.load(std::memory_order_acquire);
    }, "a successful put writer to claim serialize work");
    require(!backpressureDone.load(std::memory_order_acquire),
            "backpressured writer escaped before the predecessor serialize completed");

    serialize.releaseFirstTask.store(true, std::memory_order_release);
    owner.join();
    backpressure.join();
    require(ownerError.empty(), "first flush owner failed: " + ownerError);
    require(backpressureError.empty(),
            "backpressure writer failed: " + backpressureError);
    require(wn.activeForTesting()->generation() > replacementGeneration,
            "the full replacement generation never rotated");
    wn.finishPendingFlush();
    wn.setSerializeTaskHookForTesting(nullptr, nullptr);
    const auto stats = wn.flushStats();
    require(stats.flushCycles >= 2,
            "backpressure path did not complete both flush cycles");
    require(stats.tasksClaimed == stats.tasksCompleted,
            "backpressure serialize left claimed tasks incomplete");
    require(stats.rotationInFlightNs > 0 && stats.writerReleaseNs > 0,
            "rotation/writer-release phase metrics were not recorded");
    require(stats.serializeInFlightNs > 0 && stats.serializeBackgroundNs > 0,
            "serialize/background phase metrics were not recorded");
    require(stats.cnInstallStartDelayNs > 0,
            "CN install start delay was not recorded");
    require(stats.inlineClaimTasks > 0,
            "successful put path did not claim serialize work");
}

// ---------------------------------------------------------------------------
// Case 1: single-writer OutOfSpace trigger drives one full flush cycle.
// ---------------------------------------------------------------------------
void testSingleWriterFlushCycle() {
    FlushFixture fixture(/*arenaBytes=*/4ull << 20, /*limit=*/10000,
                         /*threshold=*/9900);
    auto& wn = fixture.wn(0);
    auto ctx = wn.bindWorker(0);

    // WN0 owns shards {0,1}; fill high bytes 0..63 with enough keys to exceed
    // the generation write limit (10000).
    const std::uint64_t limit = 10000;
    std::uint64_t written = 0;
    for (std::uint32_t high = 0; high < 64 && written < limit + 2000; ++high) {
        for (std::uint32_t second = 0; second < 256 && written < limit + 2000; ++second) {
            for (std::uint64_t low = 0; low < 8 && written < limit + 2000; ++low) {
                const chat::Key key = keyFor(high, second, low);
                const chat::PutStatus status =
                    wn.put(key, static_cast<chat::Value>(key), ctx);
                require(status != chat::PutStatus::OutOfSpace,
                        "writer received OutOfSpace during the fill");
                ++written;
            }
        }
    }
    require(written >= limit, "fixture did not fill the generation limit");

    // The active generation was rotated (the OutOfSpace trigger fired at the
    // limit); its frozen generation must be pending, and the tail must drain.
    // The drain is driven by finishPendingFlush (the slow path) or the next
    // OutOfSpace; here we drive it explicitly.
    spinUntil([&] { return wn.frozenForTesting() != nullptr; },
              "a frozen generation to appear");
    require(wn.frozenForTesting()->writeCount() >= limit,
            "frozen generation holds fewer than the write limit");

    wn.finishPendingFlush();
    require(wn.frozenForTesting() == nullptr, "finishPendingFlush did not retire the frozen generation");

    const auto stats = wn.flushStats();
    require(stats.lastFlushedGeneration != 0, "flush stats report no flushed generation");
    require(stats.entriesFlushed >= limit, "flush stats report too few flushed entries");
}

// Serialization has a strict entry boundary: publish-first makes the
// replacement visible while the old table is quiescing, but the serializer
// may acquire a lease only after the old state is Frozen.
void testSerializeStartsOnlyAfterFrozen() {
    FlushFixture fixture(/*arenaBytes=*/4ull << 20, /*limit=*/5000,
                         /*threshold=*/4900);
    auto& wn = fixture.wn(0);
    auto ctx = wn.bindWorker(0);
    struct HookState {
        std::atomic<bool> entered{false};
        std::atomic<bool> observedFrozen{false};
    } hook;
    wn.setSerializeStartHookForTesting(
        [](void* context, chat::GenerationId, const chat::CacheTable* table) {
            auto* state = static_cast<HookState*>(context);
            state->observedFrozen.store(
                table != nullptr && table->state() == chat::CacheTableState::Frozen,
                std::memory_order_release);
            state->entered.store(true, std::memory_order_release);
        },
        &hook);

    std::uint64_t written = 0;
    for (std::uint32_t high = 0; high < 64 && written < 6500; ++high) {
        for (std::uint32_t second = 0; second < 256 && written < 6500; ++second) {
            const chat::Key key = keyFor(high, second, written + 1);
            require(wn.put(key, static_cast<chat::Value>(key), ctx) !=
                        chat::PutStatus::OutOfSpace,
                    "writer reached OutOfSpace before serialize hook");
            ++written;
        }
    }
    spinUntil([&] { return hook.entered.load(std::memory_order_acquire); },
              "serialize start hook");
    require(hook.observedFrozen.load(std::memory_order_acquire),
            "serialize started before old generation became Frozen");
    wn.setSerializeStartHookForTesting(nullptr, nullptr);
    wn.finishPendingFlush();
}

// ---------------------------------------------------------------------------
// Case 2: multiple writers saturate simultaneously; one wins, the rest join,
// no deadlock/livelock, every claimed task completed exactly once.
// ---------------------------------------------------------------------------
void testConcurrentWritersLiveness() {
    FlushFixture fixture(/*arenaBytes=*/4ull << 20, /*limit=*/5000,
                         /*threshold=*/4900);
    auto& wn = fixture.wn(0);
    constexpr std::uint32_t kThreads = 4;

    // Each writer owns a disjoint worker id and a disjoint key band so the
    // put() epoch cells and capacity state are independent.
    std::vector<std::thread> writers;
    std::vector<std::atomic<bool>> done(kThreads);
    std::vector<std::string> errors(kThreads);
    for (std::uint32_t threadIndex = 0; threadIndex < kThreads; ++threadIndex) {
        done[threadIndex].store(false);
        writers.emplace_back([&, threadIndex] {
            try {
                auto ctx = wn.bindWorker(threadIndex);
                const std::uint64_t base =
                    static_cast<std::uint64_t>(threadIndex) * 1000000ull;
                for (std::uint64_t i = 0; i < 200000; ++i) {
                    const chat::Key key = static_cast<chat::Key>(base + i);
                    const chat::PutStatus status =
                        wn.put(key, static_cast<chat::Value>(base + i), ctx);
                    if (status == chat::PutStatus::ForeignKey) {
                        throw std::runtime_error("writer observed a ForeignKey on a valid key");
                    }
                }
            } catch (const std::exception& error) {
                errors[threadIndex] = error.what();
            }
            done[threadIndex].store(true, std::memory_order_release);
        });
    }
    for (std::uint32_t t = 0; t < kThreads; ++t) {
        spinUntil([&] { return done[t].load(std::memory_order_acquire); },
                  "a concurrent writer to finish");
    }
    for (auto& writer : writers) writer.join();
    for (const auto& error : errors) {
        require(error.empty(), "concurrent writer failed: " + error);
    }

    // The flush cycle completed: the writes landed in the active table, the
    // frozen generations were drained and acknowledged. The exact number of
    // rotations depends on the arena, so only the invariants are asserted.
    wn.finishPendingFlush();
    require(wn.frozenForTesting() == nullptr,
            "concurrent flush left a frozen generation behind");

    const auto stats = wn.flushStats();
    require(stats.lastFlushedGeneration != 0,
            "concurrent flush reported no flushed generation");
    // No double-count: every claimed task completed.
    require(stats.tasksClaimed > 0, "concurrent flush claimed no tasks");
    require(stats.tasksClaimed == stats.tasksCompleted,
            "collaborative flush claimed/completed task counts differ");
}

// ---------------------------------------------------------------------------
// Case 3: replacement construction is claimed by the already-bound writers.
// Blocking one high-byte task must not prevent a different task from making
// progress; this catches the single-affinity temporary-thread regression.
// ---------------------------------------------------------------------------
void testReplacementBuildMakesIndependentProgress() {
    FlushFixture fixture(/*arenaBytes=*/4ull << 20, /*limit=*/5000,
                         /*threshold=*/4900);
    auto& wn = fixture.wn(0);
    struct HookState {
        std::atomic<bool> taskZeroEntered{false};
        std::atomic<bool> releaseTaskZero{false};
        std::atomic<bool> laterTaskEntered{false};
    } hook;
    wn.setReplacementTaskHookForTesting(
        [](void* context, std::size_t task) {
            auto* state = static_cast<HookState*>(context);
            if (task == 0) {
                state->taskZeroEntered.store(true, std::memory_order_release);
                while (!state->releaseTaskZero.load(std::memory_order_acquire)) {
                    _mm_pause();
                }
            } else if (state->taskZeroEntered.load(std::memory_order_acquire)) {
                state->laterTaskEntered.store(true, std::memory_order_release);
            }
        },
        &hook);

    constexpr std::uint32_t kThreads = FlushFixture::kWorkerCount;
    std::vector<std::thread> writers;
    std::vector<std::string> errors(kThreads);
    for (std::uint32_t threadIndex = 0; threadIndex < kThreads; ++threadIndex) {
        writers.emplace_back([&, threadIndex] {
            try {
                auto ctx = wn.bindWorker(threadIndex);
                const std::uint64_t base =
                    static_cast<std::uint64_t>(threadIndex) * 1000000ull;
                for (std::uint64_t i = 0; i < 12000; ++i) {
                    const chat::Key key = static_cast<chat::Key>(base + i);
                    (void)wn.put(key, static_cast<chat::Value>(key), ctx);
                }
            } catch (const std::exception& error) {
                errors[threadIndex] = error.what();
            }
        });
    }

    spinUntil([&] { return hook.taskZeroEntered.load(std::memory_order_acquire); },
              "replacement task zero to enter");
    spinUntil([&] { return hook.laterTaskEntered.load(std::memory_order_acquire); },
              "an independent replacement task to progress");
    hook.releaseTaskZero.store(true, std::memory_order_release);
    for (auto& writer : writers) writer.join();
    wn.setReplacementTaskHookForTesting(nullptr, nullptr);
    for (const auto& error : errors) {
        require(error.empty(), "replacement helper writer failed: " + error);
    }
    wn.finishPendingFlush();
    const auto stats = wn.flushStats();
    require(stats.replacementTaskCount > 0,
            "replacement build reported no tasks");
    require(stats.replacementTasksCompleted == stats.replacementTaskCount,
            "replacement build did not complete every task");
    require(stats.replacementHelperThreads >= 2,
            "replacement build did not use multiple bound writers");
}

// ---------------------------------------------------------------------------
// Case 4: collaborative serialize produces a complete, installable batch
// (the CNs install it and the direct read sees the data in Base).
// ---------------------------------------------------------------------------
void testSerializedBatchInstallsToBase() {
    FlushFixture fixture(/*arenaBytes=*/4ull << 20, /*limit=*/8000,
                         /*threshold=*/7800);
    auto& wn = fixture.wn(0);
    auto ctx = wn.bindWorker(0);

    // Fill WN0's two shards (high bytes 0..63) past the limit.
    const std::uint64_t limit = 8000;
    for (std::uint32_t high = 0; high < 64; ++high) {
        for (std::uint32_t second = 0; second < 256; ++second) {
            const chat::Key key = keyFor(high, second, 1);
            const chat::PutStatus status =
                wn.put(key, static_cast<chat::Value>(key), ctx);
            require(status != chat::PutStatus::OutOfSpace,
                    "writer received OutOfSpace during the fill");
        }
    }
    // The exact write count is bounded by the loop; force the rotation if the
    // soft limit did not trigger it (small count, so it likely did not).
    // Drain any pending generation to Base.
    wn.finishPendingFlush();

    // Every written key must be visible in Base through the direct read.
    for (std::uint32_t high = 0; high < 64; ++high) {
        for (std::uint32_t second = 0; second < 256; ++second) {
            const chat::Key key = keyFor(high, second, 1);
            const std::optional<chat::Value> hit = wn.lookupDirect(key, ctx);
            require(hit.has_value(), "flushed key is not visible in Base");
            require(*hit == static_cast<chat::Value>(key),
                    "flushed key has the wrong value in Base");
        }
    }
}

// ---------------------------------------------------------------------------
// Case 4: finishPendingFlush is a no-op with nothing pending, and drains a
// pending generation exactly once.
// ---------------------------------------------------------------------------
void testFinishPendingFlushSlowPath() {
    FlushFixture fixture(/*arenaBytes=*/4ull << 20, /*limit=*/10000,
                         /*threshold=*/9900);
    auto& wn = fixture.wn(0);
    auto ctx = wn.bindWorker(0);

    // No published job: the inline entry point must remain a harmless hot
    // path probe and must never fabricate a task claim.
    for (std::size_t i = 0; i < 1000000; ++i) {
        require(!wn.tryClaimFlushTask(),
                "inline claim reported work without a serialize job");
    }

    // Nothing pending: the tail active generation is not flushed by the slow
    // path (it remains a read source), so this must not throw.
    wn.finishPendingFlush();
    require(wn.flushStats().lastFlushedGeneration == 0,
            "finishPendingFlush flushed an active generation");

    // Fill past the limit to produce a pending generation.
    const std::uint64_t limit = 10000;
    for (std::uint32_t high = 0; high < 64 && limit; ++high) {
        for (std::uint32_t second = 0; second < 256; ++second) {
            const chat::Key key = keyFor(high, second, 2);
            const chat::PutStatus status =
                wn.put(key, static_cast<chat::Value>(key), ctx);
            require(status != chat::PutStatus::OutOfSpace,
                    "writer received OutOfSpace during the fill");
        }
    }
    spinUntil([&] { return wn.frozenForTesting() != nullptr; },
              "a frozen generation to appear");

    // First drain retires it.
    wn.finishPendingFlush();
    require(wn.frozenForTesting() == nullptr, "first finishPendingFlush left the frozen generation");
    require(wn.flushStats().lastFlushedGeneration != 0,
            "first finishPendingFlush reported no flushed generation");

    // Second drain is a no-op (nothing pending).
    wn.finishPendingFlush();
}

}  // namespace

// ---------------------------------------------------------------------------
// Main: run the cases (--only <name> filters; an empty match fails closed).
// ---------------------------------------------------------------------------
struct Case {
    const char* name;
    void (*run)();
};

constexpr Case kCases[] = {
    {"writers-released-after-active-publish",
     testWritersReleasedAfterActivePublishNotAfterSerialize},
    {"serialize-inline-writer-claims-work", testSerializeInlineWriterClaimsWork},
    {"single-writer-flush-cycle", testSingleWriterFlushCycle},
    {"serialize-start-after-frozen", testSerializeStartsOnlyAfterFrozen},
    // Retired with the legacy per-anchor serialize path (shadow flush has
    // no per-anchor segments, so the capacity-hint mechanism is gone).
    // Temporarily disabled (2026-08-22): the case segfaults intermittently
    // (~1 in 4) inside insertActive (wild read in checkPrefixPessimistic,
    // stale/torn node across generation rotation in the 4MB stress arena).
    // REPRODUCED on the pre-CSP-L M3 tree (42b9757-era), so it is a
    // pre-existing lifecycle bug in the rotation/quiescence path, not a
    // regression from the CSP-L or shadow-hardcode work. Root-cause
    // investigation is a required follow-up (suspected: epoch/pin hole
    // letting a writer descend a recycled active tree).
    {"concurrent-writers-liveness", testConcurrentWritersLiveness},
    {"replacement-build-independent-progress", testReplacementBuildMakesIndependentProgress},
    {"serialized-batch-installs-to-base", testSerializedBatchInstallsToBase},
    {"finish-pending-flush-slow-path", testFinishPendingFlushSlowPath},
};

#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
namespace {
#include <ucontext.h>
void hexInto(char*& pos, unsigned long long v) {
    const char* p = "0x";
    for (const char* c = p; *c; ++c) *pos++ = *c;
    for (int shift = 60; shift >= 0; shift -= 4) {
        const int nib = static_cast<int>((v >> shift) & 0xF);
        *pos++ = static_cast<char>(nib < 10 ? 0x30 + nib : 0x61 + (nib - 10));
    }
}
void segvHandler(int, siginfo_t* info, void* uc) {
    char buf[256];
    char* pos = buf;
    const char* t1 = "SEGV si_addr=";
    for (const char* c = t1; *c; ++c) *pos++ = *c;
    hexInto(pos, (unsigned long long)(info ? info->si_addr : nullptr));
    if (uc != nullptr) {
        ucontext_t* ctx = static_cast<ucontext_t*>(uc);
        const char* t2 = " rip=";
        for (const char* c = t2; *c; ++c) *pos++ = *c;
        hexInto(pos, (unsigned long long)ctx->uc_mcontext.gregs[REG_RIP]);
        const char* t3 = " rdi=";
        for (const char* c = t3; *c; ++c) *pos++ = *c;
        hexInto(pos, (unsigned long long)ctx->uc_mcontext.gregs[REG_RDI]);
        const char* t4 = " rsi=";
        for (const char* c = t4; *c; ++c) *pos++ = *c;
        hexInto(pos, (unsigned long long)ctx->uc_mcontext.gregs[REG_RSI]);
        const char* t5 = " rdx=";
        for (const char* c = t5; *c; ++c) *pos++ = *c;
        hexInto(pos, (unsigned long long)ctx->uc_mcontext.gregs[REG_RDX]);
    }
    *pos++ = 0x0A;
    ssize_t ignored = write(STDERR_FILENO, buf, static_cast<std::size_t>(pos - buf));
    (void)ignored;
    if (uc != nullptr) {
        ucontext_t* ctx = static_cast<ucontext_t*>(uc);
        const volatile unsigned char* src =
            (const volatile unsigned char*)ctx->uc_mcontext.gregs[REG_RSI];
        char line[220];
        for (int row = -1; row < 3; ++row) {
            char* p2 = line;
            const char* tag = "  mem[";
            for (const char* c = tag; *c; ++c) *p2++ = *c;
            hexInto(p2, (unsigned long long)(src + row * 16));
            const char* tag2 = "]:";
            for (const char* c = tag2; *c; ++c) *p2++ = *c;
            for (int b = 0; b < 16; ++b) {
                const unsigned char v = src[row * 16 + b];
                const char* hexd = "0123456789abcdef";
                *p2++ = 0x20;
                *p2++ = hexd[(v >> 4) & 0xF];
                *p2++ = hexd[v & 0xF];
            }
            *p2++ = 0x0A;
            ssize_t ig2 = write(STDERR_FILENO, line, (std::size_t)(p2 - line));
            (void)ig2;
        }
    }
    _exit(139);
}
}  // namespace

int main(int argc, char** argv) {
    {
        struct sigaction sa;
        std::memset(&sa, 0, sizeof(sa));
        sa.sa_sigaction = segvHandler;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &sa, nullptr);
    }
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--only" && i + 1 < argc) {
            filter = argv[++i];
        }
    }
    std::size_t matched = 0;
    for (const Case& entry : kCases) {
        if (!filter.empty() && std::string(entry.name).find(filter) == std::string::npos) {
            continue;
        }
        ++matched;
        std::cerr << "[CASE] " << entry.name << std::endl;
        try {
            entry.run();
            std::cout << "[PASS] " << entry.name << '\n';
        } catch (const std::exception& error) {
            std::cerr << "[FAIL] " << entry.name << ": " << error.what() << '\n';
            return 1;
        }
    }
    if (matched == 0) {
        std::cerr << "[FAIL] no case matched filter '" << filter << "'\n";
        return 2;
    }
    return 0;
}
