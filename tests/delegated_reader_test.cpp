// Task 1.8: coroutine/delegated read seam.
//
// The tests deliberately cross only DelegatedReader's public interface.  A
// setup contains one WN owning two Base shards and two persistent CN services;
// this makes a single delegated batch prove both WN-local recency and CN-side
// cross-shard Base routing without observing mailbox internals.

#include "chat/cooperative_node.hpp"
#include "chat/delegated_reader.hpp"
#include "chat/install_task.hpp"
#include "chat/stable.hpp"
#include "chat/topology.hpp"
#include "chat/working_node.hpp"

#include "flush/flush_storage.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <limits>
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

constexpr chat::CooperativeNodeId kCnA{0};
constexpr chat::CooperativeNodeId kCnB{1};
constexpr chat::Value kActive = 0xA100000000000001ull;
constexpr chat::Value kFrozen = 0xF200000000000002ull;
constexpr chat::Value kBaseA = 0xB300000000000003ull;
constexpr chat::Value kBaseB = 0xB400000000000004ull;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Fn>
void requireLogicError(Fn&& fn, const std::string& message) {
    try {
        fn();
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error(message);
}

template <typename Fn>
void requireInvalidArgument(Fn&& fn, const std::string& message) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

chat::ShardMap map() {
    return chat::ShardMap({
        {chat::ShardId(0), chat::WorkingNodeId(0), kCnA,
         chat::EndpointId(0), 0, 0, 3},
        {chat::ShardId(1), chat::WorkingNodeId(0), kCnB,
         chat::EndpointId(1), 0, 1, 3},
    });
}

chat::ShardMap incompatibleMap() {
    // The ids still form a valid two-CN topology, but CN B's Base NUMA
    // placement differs.  A directory must reject this instead of accepting
    // a numerically convenient, semantically different topology.
    return chat::ShardMap({
        {chat::ShardId(0), chat::WorkingNodeId(0), kCnA,
         chat::EndpointId(0), 0, 0, 3},
        {chat::ShardId(1), chat::WorkingNodeId(0), kCnB,
         chat::EndpointId(1), 0, 2, 3},
    });
}

chat::WorkingNodeConfig wnConfig() {
    chat::WorkingNodeConfig config;
    config.node = chat::WorkingNodeId(0);
    config.workerCount = 2;
    // This fixture gives WN 0 both shards (all 128 high-byte skeleton
    // prefixes), so it needs the full two-level prebuild budget rather than
    // the 64-high-byte budget used by the direct-read fixture.
    config.arenaBytes = 256ull << 20;
    config.prebuildBytes = 140ull << 20;
    config.generationWriteLimit = 100000;
    config.rotationThreshold = 95000;
    return config;
}

chat::CooperativeNodeConfig cnConfig(chat::CooperativeNodeId node) {
    chat::CooperativeNodeConfig config;
    config.node = node;
    config.ringCapacity = 8;
    return config;
}

chat::Key keyFor(std::uint32_t highByte, std::uint64_t low) {
    return static_cast<chat::Key>((static_cast<std::uint64_t>(highByte) << 56) | low);
}

std::shared_ptr<const chat::FlushBatch> oneEntryBatch(
    chat::GenerationId generation, chat::ShardId shard, chat::ArtAnchor anchor,
    chat::Key key, chat::Value value) {
    chat::FlushBatchBuilder builder(chat::StablePayloadFormat::MaterializedKeyTid,
                                    generation, 1,
                                    sizeof(chat::MaterializedEntry), 0);
    auto* entries = reinterpret_cast<chat::MaterializedEntry*>(builder.payload().data());
    entries[0] = chat::MaterializedEntry{static_cast<std::uint64_t>(key), value};
    builder.descriptors()[0] = chat::Stable{
        generation, shard, anchor, 1, 0};
    return builder.finalize();
}

void installOne(chat::CooperativeNode& cn,
                chat::CooperativeNode::ProducerEndpoint& endpoint,
                chat::GenerationId generation, chat::ShardId shard,
                chat::Key key, chat::Value value) {
    const chat::ArtAnchor anchor{
        static_cast<std::uint8_t>(static_cast<std::uint64_t>(key) >> 56),
        static_cast<std::uint8_t>(static_cast<std::uint64_t>(key) >> 48)};
    const auto batch = oneEntryBatch(generation, shard, anchor, key, value);
    cn.openGeneration(generation, batch->stables());
    chat::InstallTask task;
    task.batch = batch;
    task.stable_index = 0;
    task.generation = generation;
    task.shard = shard;
    task.cooperative_node = cn.node();
    task.anchor = anchor;
    task.sequence = 0;
    task.epoch = generation;
    require(endpoint.enqueueInstall(std::move(task)) == chat::EnqueueResult::Accepted,
            "delegated-read fixture install was rejected");
    cn.closeGeneration(generation);
    const chat::DrainResult result = cn.drainGeneration(generation);
    require(result.status == chat::DrainStatus::Completed,
            "delegated-read fixture install failed: " + result.firstError);
}

struct Fixture {
    const chat::ShardMap topology;
    chat::WorkingNode wn{topology, wnConfig()};
    chat::CooperativeNode cnA{topology, cnConfig(kCnA), wn};
    chat::CooperativeNode cnB{topology, cnConfig(kCnB), wn};
    chat::CooperativeNode::ProducerEndpoint endpointA{cnA.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointB{cnB.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointAExtra{cnA.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointBExtra{cnB.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointAExtra2{cnA.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointBExtra2{cnB.bindProducer()};
    chat::DelegatedReader reader{wn};

    explicit Fixture(chat::DelegatedReadConfig config = delegatedConfig())
        : topology(map()),
          wn(topology, wnConfig()),
          cnA(topology, cnConfig(kCnA), wn),
          cnB(topology, cnConfig(kCnB), wn),
          endpointA(cnA.bindProducer()),
          endpointB(cnB.bindProducer()),
          endpointAExtra(cnA.bindProducer()),
          endpointBExtra(cnB.bindProducer()),
          endpointAExtra2(cnA.bindProducer()),
          endpointBExtra2(cnB.bindProducer()),
          reader(wn) {
        const std::array<const chat::CooperativeNode*, 2> registry{&cnA, &cnB};
        wn.configureReadRegistry(registry);
        reader.configure(config, registry);
        cnA.start();
        cnB.start();
    }

    static chat::DelegatedReadConfig delegatedConfig() {
        chat::DelegatedReadConfig config;
        config.coroutinesPerWorker = 1;
        config.batchCapacity = 8;
        config.mode = chat::ReadPathMode::Delegated;
        return config;
    }

    ~Fixture() {
        cnA.stop();
        cnA.join();
        cnB.stop();
        cnB.join();
    }

    chat::WorkingNode::WorkerContext bindWorker(std::uint32_t worker) {
        auto context = wn.bindWorker(worker);
        // This is a C++20 no-op. In a Boost build it allocates each fixed
        // stack before the timed/read seam, on the eventual WN core.
        reader.prepareWorker(context);
        return context;
    }
};

// Startup configuration fixture.  Its explicit teardown preserves the
// production lifetime order even though no consumer is started: close CN read
// admission while the reader still owns its non-owning slots, then destroy the
// reader before the CN/Base objects.
struct UnstartedFixture {
    const chat::ShardMap topology{map()};
    chat::WorkingNode wn{topology, wnConfig()};
    chat::CooperativeNode cnA{topology, cnConfig(kCnA), wn};
    chat::CooperativeNode cnB{topology, cnConfig(kCnB), wn};
    chat::DelegatedReader reader{wn};

    UnstartedFixture() {
        const std::array<const chat::CooperativeNode*, 2> registry{&cnA, &cnB};
        wn.configureReadRegistry(registry);
    }

    ~UnstartedFixture() {
        cnA.stop(); cnA.join();
        cnB.stop(); cnB.join();
    }

    std::array<const chat::CooperativeNode*, 2> registry() const {
        return {&cnA, &cnB};
    }
};

void testDirectoryConfigurationFailsClosedBeforeConsumersStart() {
    {
        UnstartedFixture fixture;
        const std::array<const chat::CooperativeNode*, 2> registry{&fixture.cnA, nullptr};
        requireInvalidArgument([&] {
            fixture.reader.configure(Fixture::delegatedConfig(), registry);
        }, "delegated directory accepted a null CN entry");
    }
    {
        UnstartedFixture fixture;
        const std::array<const chat::CooperativeNode*, 2> registry{&fixture.cnA, &fixture.cnA};
        requireInvalidArgument([&] {
            fixture.reader.configure(Fixture::delegatedConfig(), registry);
        }, "delegated directory accepted duplicate cooperative ids");
    }
    {
        UnstartedFixture fixture;
        const std::array<const chat::CooperativeNode*, 1> registry{&fixture.cnA};
        requireInvalidArgument([&] {
            fixture.reader.configure(Fixture::delegatedConfig(), registry);
        }, "delegated directory accepted a registry without a routed CN");
    }
    {
        UnstartedFixture fixture;
        const chat::ShardMap foreignTopology = incompatibleMap();
        chat::WorkingNode foreignWn(foreignTopology, wnConfig());
        chat::CooperativeNode foreignCn(foreignTopology, cnConfig(kCnB), foreignWn);
        const std::array<const chat::CooperativeNode*, 2> registry{
            &fixture.cnA, &foreignCn};
        requireInvalidArgument([&] {
            fixture.reader.configure(Fixture::delegatedConfig(), registry);
        }, "delegated directory accepted a mismatched topology");
    }
    {
        UnstartedFixture fixture;
        const auto registry = fixture.registry();
        chat::DelegatedReadConfig tooMany = Fixture::delegatedConfig();
        // 2 workers x 13 slots > 24 lane slots (4 readSlots/lane on 6 lanes)
        tooMany.coroutinesPerWorker = 13;
        requireInvalidArgument([&] {
            fixture.reader.configure(tooMany, registry);
        }, "delegated reader accepted more slots than existing CN consumers");
    }
    {
        UnstartedFixture fixture;
        const auto registry = fixture.registry();
        fixture.reader.configure(Fixture::delegatedConfig(), registry);
        requireLogicError([&] {
            fixture.reader.configure(Fixture::delegatedConfig(), registry);
        }, "delegated reader allowed a second configuration");
        requireLogicError([&] {
            fixture.cnA.configureBaseReadDirectory(registry);
        }, "CN allowed a second immutable Base directory configuration");
    }
}

void testReadSlotBindingFailsAfterConsumerStartup() {
    Fixture fixture;
    // State validation precedes the argument validation: a caller cannot
    // mutate the static lane binding after start even with an otherwise bad
    // mailbox object.
    chat::DelegatedReadSlot uninitialized;
    requireLogicError([&] { fixture.cnA.bindReadSlot(uninitialized); },
                      "CN allowed a delegated slot binding after start");
}

void testDelegatedBatchKeepsLocalRecencyAndCrossShardBaseResults() {
    Fixture fixture;
    const chat::Key baseA = keyFor(1, 11);
    const chat::Key baseB = keyFor(96, 22);
    const chat::Key frozen = keyFor(2, 33);
    const chat::Key active = keyFor(3, 44);
    const chat::Key miss = keyFor(4, 55);

    installOne(fixture.cnA, fixture.endpointA, 100, chat::ShardId(0), baseA, kBaseA);
    installOne(fixture.cnB, fixture.endpointB, 101, chat::ShardId(1), baseB, kBaseB);

    auto worker = fixture.bindWorker(0);
    require(fixture.wn.put(frozen, kFrozen, worker) != chat::PutStatus::ForeignKey,
            "fixture frozen write was rejected");
    chat::FrozenGenerationView view;
    require(fixture.wn.tryFreezeAndRotate(view) == chat::RotateStatus::Rotated,
            "fixture could not freeze a local value");
    require(fixture.wn.put(active, kActive, worker) != chat::PutStatus::ForeignKey,
            "fixture active write was rejected");

    const std::array<chat::Key, 5> keys{active, frozen, baseA, baseB, miss};
    std::array<std::optional<chat::Value>, 5> results{};
    fixture.reader.lookupBatch(fixture.wn, keys, results, worker);

    require(results[0] == std::optional<chat::Value>{kActive},
            "delegated batch lost active CacheTable hit");
    require(results[1] == std::optional<chat::Value>{kFrozen},
            "delegated batch lost frozen CacheTable hit");
    require(results[2] == std::optional<chat::Value>{kBaseA},
            "delegated batch lost first Base shard hit");
    require(results[3] == std::optional<chat::Value>{kBaseB},
            "delegated batch did not route through the second Base shard");
    require(results[4] == std::nullopt,
            "delegated batch turned a Base miss into a hit");

    fixture.wn.releasePin(worker);
    require(fixture.wn.acknowledgeFrozen(view.generation),
            "fixture did not retire the frozen generation");
}

void testLocalHitsDoNotDelegate() {
    Fixture fixture;
    const chat::Key frozen = keyFor(2, 333);
    const chat::Key active = keyFor(3, 444);
    auto worker = fixture.bindWorker(0);
    require(fixture.wn.put(frozen, kFrozen, worker) != chat::PutStatus::ForeignKey,
            "local-only fixture frozen write was rejected");
    chat::FrozenGenerationView view;
    require(fixture.wn.tryFreezeAndRotate(view) == chat::RotateStatus::Rotated,
            "local-only fixture could not freeze");
    require(fixture.wn.put(active, kActive, worker) != chat::PutStatus::ForeignKey,
            "local-only fixture active write was rejected");

    const std::array<chat::Key, 2> keys{active, frozen};
    std::array<std::optional<chat::Value>, 2> results{};
    fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
    require(results[0] == std::optional<chat::Value>{kActive} &&
                results[1] == std::optional<chat::Value>{kFrozen},
            "local-only delegated batch returned an incorrect local result");
    const chat::DelegatedReadStats readerStats = fixture.reader.stats();
    require(readerStats.localHits == 2 && readerStats.delegatedBatches == 0 &&
                readerStats.delegatedKeys == 0,
            "active/frozen hits published a delegated mailbox");
    require(fixture.cnA.delegatedReadStats().batches == 0 &&
                fixture.cnB.delegatedReadStats().batches == 0,
            "CN observed a delegated batch for a local hit");
    fixture.wn.releasePin(worker);
    require(fixture.wn.acknowledgeFrozen(view.generation),
            "local-only fixture did not retire frozen generation");
}

void testDelegatedSlotsPackMissesAcrossLocalHits() {
    chat::DelegatedReadConfig config = Fixture::delegatedConfig();
    config.batchCapacity = 2;
    Fixture fixture(config);
    const chat::Key baseA = keyFor(1, 701);
    const chat::Key active = keyFor(2, 702);
    const chat::Key baseB = keyFor(3, 703);
    const chat::Key frozen = keyFor(4, 704);
    const chat::Key baseC = keyFor(5, 705);
    const chat::Key baseD = keyFor(6, 706);
    installOne(fixture.cnA, fixture.endpointA, 123, chat::ShardId(0), baseA, kBaseA);
    installOne(fixture.cnA, fixture.endpointA, 124, chat::ShardId(0), baseB, kBaseB);
    installOne(fixture.cnA, fixture.endpointA, 125, chat::ShardId(0), baseC, 0);
    installOne(fixture.cnA, fixture.endpointA, 126, chat::ShardId(0), baseD,
               std::numeric_limits<chat::Value>::max());
    auto worker = fixture.bindWorker(0);
    require(fixture.wn.put(frozen, kFrozen, worker) != chat::PutStatus::ForeignKey,
            "packing fixture frozen write was rejected");
    chat::FrozenGenerationView view;
    require(fixture.wn.tryFreezeAndRotate(view) == chat::RotateStatus::Rotated,
            "packing fixture could not freeze");
    require(fixture.wn.put(active, kActive, worker) != chat::PutStatus::ForeignKey,
            "packing fixture active write was rejected");

    const std::array<chat::Key, 6> keys{baseA, frozen, baseB, active, baseC, baseD};
    std::array<std::optional<chat::Value>, 6> results{};
    fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
    const chat::DelegatedReadStats stats = fixture.reader.stats();
    require(stats.localHits == 2 && stats.delegatedBatches == 2 &&
                stats.delegatedKeys == 4 && stats.delegatedFullBatches == 2 &&
                stats.delegatedPartialBatches == 0,
            "local hits fragmented fixed delegated mailbox capacity");
    require(results[0] == std::optional<chat::Value>{kBaseA} &&
                results[1] == std::optional<chat::Value>{kFrozen} &&
                results[2] == std::optional<chat::Value>{kBaseB} &&
                results[3] == std::optional<chat::Value>{kActive} &&
                results[4] == std::optional<chat::Value>{0} &&
                results[5] == std::optional<chat::Value>{
                                  std::numeric_limits<chat::Value>::max()},
            "packed delegated slots misplaced local or presence-aware Base results");
    fixture.wn.releasePin(worker);
    require(fixture.wn.acknowledgeFrozen(view.generation),
            "packing fixture did not retire frozen generation");
}

struct ReadHold {
    std::atomic<std::uint32_t> entries{0};
    std::atomic<bool> release{false};
};

void holdRead(void* opaque) {
    auto& hold = *static_cast<ReadHold*>(opaque);
    hold.entries.fetch_add(1, std::memory_order_release);
    while (!hold.release.load(std::memory_order_acquire)) _mm_pause();
}

void spinUntil(const std::atomic<bool>& flag, const char* what) {
    for (std::uint64_t spin = 0; spin < 100000000ull; ++spin) {
        if (flag.load(std::memory_order_acquire)) return;
        _mm_pause();
    }
    throw std::runtime_error(std::string("timed out waiting for ") + what);
}

void testDelegatedFailurePermanentlyClosesWorkerAdmission() {
    chat::DelegatedReadConfig config = Fixture::delegatedConfig();
    config.coroutinesPerWorker = 2;
    config.batchCapacity = 1;
    Fixture fixture(config);
    const chat::Key valid = keyFor(1, 777);
    installOne(fixture.cnA, fixture.endpointA, 122, chat::ShardId(0), valid, kBaseA);
    ReadHold hold;
    fixture.cnA.setDelegatedReadHookForTesting(&holdRead, &hold);
    auto worker = fixture.bindWorker(0);

    const std::array<chat::Key, 2> invalidStream{valid, chat::Key{-1}};
    std::array<std::optional<chat::Value>, 2> firstResults{};
    requireInvalidArgument([&] {
        fixture.reader.lookupBatch(fixture.wn, invalidStream, firstResults, worker);
    }, "delegated scheduler accepted an invalid key after publishing a peer slot");

    const std::array<chat::Key, 1> retry{valid};
    std::array<std::optional<chat::Value>, 1> retryResults{};
    requireLogicError([&] {
        fixture.reader.lookupBatch(fixture.wn, retry, retryResults, worker);
    }, "delegated scheduler reused residual slots after a failed call");
    hold.release.store(true, std::memory_order_release);
}

void testDelegatedCompletionDoesNotReprobeLocalTables() {
    Fixture fixture;
    const chat::Key key = keyFor(1, 888);
    installOne(fixture.cnA, fixture.endpointA, 102, chat::ShardId(0), key, kBaseA);
    ReadHold hold;
    // The fixture consumers are idle. The release/acquire arm lets this
    // deterministic test install the hook before submitting the mailbox.
    fixture.cnA.setDelegatedReadHookForTesting(&holdRead, &hold);

    std::array<std::optional<chat::Value>, 1> results{};
    std::string readerError;
    std::thread readerThread([&] {
        try {
            // Worker 0's first fixed mailbox is bound to CN A, where the
            // deterministic hook is armed. The concurrent writer uses the
            // other WN worker identity below.
            auto readerWorker = fixture.bindWorker(0);
            const std::array<chat::Key, 1> keys{key};
            fixture.reader.lookupBatch(fixture.wn, keys, results, readerWorker);
        } catch (const std::exception& error) {
            readerError = error.what();
        }
    });
    bool entered = false;
    for (std::uint64_t spin = 0; spin < 100000000ull; ++spin) {
        if (hold.entries.load(std::memory_order_acquire) != 0) {
            entered = true;
            break;
        }
        if (!readerError.empty()) break;
        _mm_pause();
    }
    if (!entered) {
        hold.release.store(true, std::memory_order_release);
        readerThread.join();
        throw std::runtime_error("CN read hook was not reached: " + readerError);
    }

    auto writerWorker = fixture.bindWorker(1);
    require(fixture.wn.put(key, kActive, writerWorker) != chat::PutStatus::ForeignKey,
            "post-delegation active write was rejected");
    hold.release.store(true, std::memory_order_release);
    readerThread.join();
    require(readerError.empty(), "delegated reader threw: " + readerError);
    require(results[0] == std::optional<chat::Value>{kBaseA},
            "delegated completion re-probed active/frozen instead of consuming CN result");
}

void testAutoWithOneCoroutineUsesDirectPath() {
    chat::DelegatedReadConfig config = Fixture::delegatedConfig();
    config.mode = chat::ReadPathMode::Auto;
    Fixture fixture(config);
    const chat::Key key = keyFor(1, 999);
    installOne(fixture.cnA, fixture.endpointA, 103, chat::ShardId(0), key, kBaseA);
    auto worker = fixture.bindWorker(0);
    const std::array<chat::Key, 1> keys{key};
    std::array<std::optional<chat::Value>, 1> results{};
    fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
    const chat::DelegatedReadStats stats = fixture.reader.stats();
    require(results[0] == std::optional<chat::Value>{kBaseA},
            "auto one-coroutine direct fallback returned wrong Base value");
    require(stats.delegatedBatches == 0 && stats.directBatches == 1 &&
                stats.directReliefBatches == 1,
            "auto one-coroutine mode did not use direct-relief");
    require(fixture.cnA.delegatedReadStats().batches == 0,
            "auto one-coroutine mode still delegated a mailbox");
}

void testAutoPressureKeepsOneRunnableBatchDirect() {
    chat::DelegatedReadConfig config = Fixture::delegatedConfig();
    config.coroutinesPerWorker = 3;
    config.batchCapacity = 1;
    config.mode = chat::ReadPathMode::Auto;
    Fixture fixture(config);
    const chat::Key keyA = keyFor(1, 1001);
    const chat::Key keyB = keyFor(2, 1002);
    const chat::Key keyC = keyFor(96, 1003);
    installOne(fixture.cnA, fixture.endpointA, 104, chat::ShardId(0), keyA, kBaseA);
    installOne(fixture.cnA, fixture.endpointA, 105, chat::ShardId(0), keyB, kBaseB);
    installOne(fixture.cnB, fixture.endpointB, 106, chat::ShardId(1), keyC, kActive);

    ReadHold holdA;
    fixture.cnA.setDelegatedReadHookForTesting(&holdRead, &holdA);
    std::array<std::optional<chat::Value>, 3> results{};
    std::string error;
    std::thread caller([&] {
        try {
            auto worker = fixture.bindWorker(0);
            const std::array<chat::Key, 3> keys{keyA, keyB, keyC};
            fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
        } catch (const std::exception& exception) {
            error = exception.what();
        }
    });

    bool bothHeld = false;
    for (std::uint64_t spin = 0; spin < 100000000ull; ++spin) {
        if (holdA.entries.load(std::memory_order_acquire) == 2) {
            bothHeld = true;
            break;
        }
        if (!error.empty()) break;
        _mm_pause();
    }
    holdA.release.store(true, std::memory_order_release);
    caller.join();
    require(bothHeld && error.empty(), "auto pressure did not publish two delegated slots");
    const chat::DelegatedReadStats stats = fixture.reader.stats();
    require(stats.delegatedBatches == 2 && stats.delegatedKeys == 2 &&
                stats.directBatches == 1 && stats.directReliefBatches == 1,
            "auto pressure failed to retain one runnable direct batch");
    require(results[0] == std::optional<chat::Value>{kBaseA} &&
                results[1] == std::optional<chat::Value>{kBaseB} &&
                results[2] == std::optional<chat::Value>{kActive},
            "auto pressure path returned a result from the wrong source");
}

void testDelegatedSlotReusesPartialAndFullBatchesWithoutLosingPresence() {
    chat::DelegatedReadConfig config = Fixture::delegatedConfig();
    config.batchCapacity = 3;
    Fixture fixture(config);
    const chat::Key zero = keyFor(1, 2101);
    const chat::Key high = keyFor(2, 2102);
    const chat::Key maximum = keyFor(3, 2103);
    const chat::Key miss = keyFor(4, 2104);
    installOne(fixture.cnA, fixture.endpointA, 109, chat::ShardId(0), zero, 0);
    installOne(fixture.cnA, fixture.endpointA, 110, chat::ShardId(0), high,
               1ull << 63);
    installOne(fixture.cnA, fixture.endpointA, 111, chat::ShardId(0), maximum,
               std::numeric_limits<chat::Value>::max());
    auto worker = fixture.bindWorker(0);

    const std::array<chat::Key, 4> first{zero, high, maximum, miss};
    std::array<std::optional<chat::Value>, 4> firstResults{};
    fixture.reader.lookupBatch(fixture.wn, first, firstResults, worker);
    require(firstResults[0] == std::optional<chat::Value>{0} &&
                firstResults[1] == std::optional<chat::Value>{1ull << 63} &&
                firstResults[2] == std::optional<chat::Value>{
                                       std::numeric_limits<chat::Value>::max()} &&
                firstResults[3] == std::nullopt,
            "delegated full/partial batch did not preserve presence-aware values");

    const std::array<chat::Key, 2> second{maximum, zero};
    std::array<std::optional<chat::Value>, 2> secondResults{};
    fixture.reader.lookupBatch(fixture.wn, second, secondResults, worker);
    require(secondResults[0] == std::optional<chat::Value>{
                                       std::numeric_limits<chat::Value>::max()} &&
                secondResults[1] == std::optional<chat::Value>{0},
            "completed delegated slot was not reusable for a later batch");
    const auto stats = fixture.reader.stats();
    require(stats.delegatedBatches == 3 && stats.delegatedKeys == 6,
            "partial/full delegated batches did not account for slot reuse");
}

struct CompleteAfterSweep {
    ReadHold* cnHold = nullptr;
    std::atomic<bool> injected{false};
};

void completeAfterSchedulerSweep(void* opaque,
                                 const chat::DelegatedReadSlot& slot) {
    auto& state = *static_cast<CompleteAfterSweep*>(opaque);
    if (state.injected.load(std::memory_order_relaxed) ||
        slot.state() != chat::DelegatedReadSlotState::Ready) {
        return;
    }
    while (state.cnHold->entries.load(std::memory_order_acquire) == 0) _mm_pause();
    state.cnHold->release.store(true, std::memory_order_release);
    while (slot.state() == chat::DelegatedReadSlotState::Ready) _mm_pause();
    state.injected.store(true, std::memory_order_release);
}

void testCompletePublishedAfterSweepIsCollectedBeforeSlotReuse() {
    chat::DelegatedReadConfig config = Fixture::delegatedConfig();
    config.coroutinesPerWorker = 1;
    config.batchCapacity = 1;
    Fixture fixture(config);
    const chat::Key first = keyFor(1, 2201);
    const chat::Key second = keyFor(2, 2202);
    installOne(fixture.cnA, fixture.endpointA, 120, chat::ShardId(0), first, kBaseA);
    installOne(fixture.cnA, fixture.endpointA, 121, chat::ShardId(0), second, kBaseB);

    ReadHold hold;
    fixture.cnA.setDelegatedReadHookForTesting(&holdRead, &hold);
    CompleteAfterSweep interleave{&hold};
    fixture.reader.setPostCompletionSweepHookForTesting(
        &completeAfterSchedulerSweep, &interleave);

    auto worker = fixture.bindWorker(0);
    const std::array<chat::Key, 2> keys{first, second};
    std::array<std::optional<chat::Value>, 2> results{};
    fixture.reader.lookupBatch(fixture.wn, keys, results, worker);

    require(interleave.injected.load(std::memory_order_acquire),
            "test did not publish Complete after the scheduler sweep");
    require(results[0] == std::optional<chat::Value>{kBaseA} &&
                results[1] == std::optional<chat::Value>{kBaseB},
            "scheduler reused Complete before collecting the prior result");
}

void testDelegatedAdmissionClosesAfterCnStop() {
    Fixture fixture;
    const chat::Key key = keyFor(1, 2201);
    installOne(fixture.cnA, fixture.endpointA, 112, chat::ShardId(0), key, kBaseA);
    auto worker = fixture.bindWorker(0);
    fixture.cnA.stop(); fixture.cnA.join();
    fixture.cnB.stop(); fixture.cnB.join();
    const std::array<chat::Key, 1> keys{key};
    std::array<std::optional<chat::Value>, 1> results{};
    requireLogicError([&] {
        fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
    }, "delegated reader admitted a slot after CN shutdown");
}

void testReadyDelegatedReadCompletesDuringShutdown() {
    Fixture fixture;
    const chat::Key key = keyFor(1, 2251);
    installOne(fixture.cnA, fixture.endpointA, 115, chat::ShardId(0), key, kBaseA);
    ReadHold hold;
    fixture.cnA.setDelegatedReadHookForTesting(&holdRead, &hold);
    std::array<std::optional<chat::Value>, 1> results{};
    std::string readerError;
    std::thread reader([&] {
        try {
            auto worker = fixture.bindWorker(0);
            const std::array<chat::Key, 1> keys{key};
            fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
        } catch (const std::exception& error) {
            readerError = error.what();
        }
    });
    bool entered = false;
    for (std::uint64_t spin = 0; spin < 100000000ull; ++spin) {
        if (hold.entries.load(std::memory_order_acquire) != 0) {
            entered = true;
            break;
        }
        _mm_pause();
    }
    require(entered, "ready delegated mailbox was not acquired before shutdown");

    // stop() closes future admission but must let the already-Ready mailbox
    // transition to Complete before its persistent consumer exits.
    fixture.cnA.stop();
    hold.release.store(true, std::memory_order_release);
    reader.join();
    fixture.cnA.join();
    require(readerError.empty() &&
                results[0] == std::optional<chat::Value>{kBaseA},
            "shutdown dropped an already-Ready delegated read");
}

chat::WorkingNodeConfig oneWorkerWnConfig() {
    chat::WorkingNodeConfig config = wnConfig();
    config.workerCount = 1;
    return config;
}

struct OutOfOrderFixture {
    const chat::ShardMap topology{map()};
    chat::WorkingNode wn{topology, oneWorkerWnConfig()};
    chat::CooperativeNode cnA{topology, cnConfig(kCnA), wn};
    chat::CooperativeNode cnB{topology, cnConfig(kCnB), wn};
    chat::CooperativeNode::ProducerEndpoint endpointA{cnA.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointB{cnB.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointAExtra{cnA.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointBExtra{cnB.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointAExtra2{cnA.bindProducer()};
    chat::CooperativeNode::ProducerEndpoint endpointBExtra2{cnB.bindProducer()};
    chat::DelegatedReader reader{wn};

    OutOfOrderFixture() {
        chat::DelegatedReadConfig config;
        config.coroutinesPerWorker = 7;
        config.batchCapacity = 1;
        config.mode = chat::ReadPathMode::Delegated;
        const std::array<const chat::CooperativeNode*, 2> registry{&cnA, &cnB};
        wn.configureReadRegistry(registry);
        reader.configure(config, registry);
        cnA.start();
        cnB.start();
    }

    ~OutOfOrderFixture() {
        cnA.stop(); cnA.join();
        cnB.stop(); cnB.join();
    }

    chat::WorkingNode::WorkerContext bindWorker() {
        auto context = wn.bindWorker(0);
        reader.prepareWorker(context);
        return context;
    }
};

void testOutOfOrderSlotCompletionsKeepInputResultPositions() {
    OutOfOrderFixture fixture;
    const chat::Key first = keyFor(1, 2261);
    const chat::Key second = keyFor(2, 2262);
    const chat::Key third = keyFor(3, 2263);
    const chat::Key fourth = keyFor(4, 2265);
    const chat::Key fifth = keyFor(5, 2266);
    const chat::Key sixth = keyFor(6, 2267);
    const chat::Key seventh = keyFor(96, 2264);
    installOne(fixture.cnA, fixture.endpointA, 116, chat::ShardId(0), first, kBaseA);
    installOne(fixture.cnA, fixture.endpointA, 117, chat::ShardId(0), second, kBaseB);
    installOne(fixture.cnA, fixture.endpointA, 118, chat::ShardId(0), third, kActive);
    installOne(fixture.cnA, fixture.endpointA, 120, chat::ShardId(0), fourth, kBaseA);
    installOne(fixture.cnA, fixture.endpointA, 121, chat::ShardId(0), fifth, kBaseB);
    installOne(fixture.cnA, fixture.endpointA, 122, chat::ShardId(0), sixth, kActive);
    installOne(fixture.cnB, fixture.endpointB, 119, chat::ShardId(1), seventh, kFrozen);

    // Seven slots bind as CN-A x6 (both lane positions), CN-B x1 under the
    // sequential per-CN fill. CN-A's three lanes take the first three
    // mailboxes into the hold hook (the remaining three queue behind the
    // lanes), so the CN-B seventh slot completes before ALL of its older
    // peers; results still have to return in original input position rather
    // than completion order.
    ReadHold hold;
    fixture.cnA.setDelegatedReadHookForTesting(&holdRead, &hold);
    std::array<std::optional<chat::Value>, 7> results{};
    std::string readerError;
    std::thread reader([&] {
        try {
            auto worker = fixture.bindWorker();
            const std::array<chat::Key, 7> keys{first, second, third, fourth,
                                                fifth, sixth, seventh};
            fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
        } catch (const std::exception& error) {
            readerError = error.what();
        }
    });
    bool laterCompletedFirst = false;
    for (std::uint64_t spin = 0; spin < 100000000ull; ++spin) {
        if (hold.entries.load(std::memory_order_acquire) == 3 &&
            fixture.cnB.delegatedReadStats().batches == 1) {
            laterCompletedFirst = true;
            break;
        }
        _mm_pause();
    }
    hold.release.store(true, std::memory_order_release);
    reader.join();
    require(laterCompletedFirst && readerError.empty(),
            "test did not observe the later CN slot completing first");
    require(results[0] == std::optional<chat::Value>{kBaseA} &&
            results[1] == std::optional<chat::Value>{kBaseB} &&
            results[2] == std::optional<chat::Value>{kActive} &&
            results[3] == std::optional<chat::Value>{kBaseA} &&
            results[4] == std::optional<chat::Value>{kBaseB} &&
            results[5] == std::optional<chat::Value>{kActive} &&
            results[6] == std::optional<chat::Value>{kFrozen},
            "out-of-order delegated slot completions changed input result placement");
}

void testReadAndInstallCoexistWithoutInstallStarvation() {
    Fixture fixture;
    const chat::Key readKey = keyFor(1, 2301);
    const chat::Key installKey = keyFor(2, 2302);
    installOne(fixture.cnA, fixture.endpointA, 113, chat::ShardId(0), readKey, kBaseA);
    ReadHold hold;
    fixture.cnA.setDelegatedReadHookForTesting(&holdRead, &hold);
    std::array<std::optional<chat::Value>, 1> results{};
    std::string readerError;
    std::thread reader([&] {
        try {
            auto worker = fixture.bindWorker(0);
            const std::array<chat::Key, 1> keys{readKey};
            fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
        } catch (const std::exception& error) {
            readerError = error.what();
        }
    });
    bool entered = false;
    for (std::uint64_t spin = 0; spin < 100000000ull; ++spin) {
        if (hold.entries.load(std::memory_order_acquire) != 0) {
            entered = true;
            break;
        }
        _mm_pause();
    }
    require(entered, "timed out waiting for held delegated read");

    // Real install transport remains independent from the read slot.  It is
    // queued while the CN read is held, then must make progress after release.
    std::string installError;
    std::thread installer([&] {
        try {
            installOne(fixture.cnA, fixture.endpointAExtra, 114, chat::ShardId(0),
                       installKey, kBaseB);
        } catch (const std::exception& error) {
            installError = error.what();
        }
    });
    hold.release.store(true, std::memory_order_release);
    reader.join(); installer.join();
    require(readerError.empty() && installError.empty(),
            "delegated read and queued install did not both complete");
    // This is a direct verification after the worker-0 Boost stacks belonged
    // to the finished reader thread. Bind an unused worker directly: direct
    // lookup needs no coroutine stack preparation.
    auto worker = fixture.wn.bindWorker(1);
    require(fixture.wn.lookupDirect(installKey, worker) ==
                std::optional<chat::Value>{kBaseB},
            "install queued behind delegated read did not become visible");
    const auto cnStats = fixture.cnA.delegatedReadStats();
    require(cnStats.batches >= 1 && cnStats.installQuotaServices <= cnStats.batches,
            "CN delegated-read/install servicing counters are inconsistent");
}

struct QuotaRepublish {
    std::atomic<std::uint32_t> completions{0};
};

void waitForSameSlotToRepublish(void* opaque, const chat::DelegatedReadSlot& slot) {
    auto& state = *static_cast<QuotaRepublish*>(opaque);
    // After each of the first eight completions, keep the consumer at the
    // scheduling boundary until the WN owner has collected Complete and
    // reused exactly this fixed slot for its next Ready batch. At that ninth
    // Ready, consumerMain must service the queued install before the read.
    const std::uint32_t completed = state.completions.fetch_add(
        1, std::memory_order_relaxed);
    if (completed >= 8) return;
    while (slot.state() != chat::DelegatedReadSlotState::Ready) _mm_pause();
}

void queueInstall(chat::CooperativeNode& cn,
                  chat::CooperativeNode::ProducerEndpoint& endpoint,
                  chat::GenerationId generation, chat::ShardId shard,
                  chat::Key key, chat::Value value) {
    const chat::ArtAnchor anchor{
        static_cast<std::uint8_t>(static_cast<std::uint64_t>(key) >> 56),
        static_cast<std::uint8_t>(static_cast<std::uint64_t>(key) >> 48)};
    const auto batch = oneEntryBatch(generation, shard, anchor, key, value);
    cn.openGeneration(generation, batch->stables());
    chat::InstallTask task;
    task.batch = batch;
    task.stable_index = 0;
    task.generation = generation;
    task.shard = shard;
    task.cooperative_node = cn.node();
    task.anchor = anchor;
    task.sequence = 0;
    task.epoch = generation;
    require(endpoint.enqueueInstall(std::move(task)) == chat::EnqueueResult::Accepted,
            "quota fixture install enqueue was rejected");
    cn.closeGeneration(generation);
}

void testCnServicesQueuedInstallAfterExactlyEightReadyReadBatches() {
    Fixture fixture;
    const chat::Key readKey = keyFor(1, 2351);
    const chat::Key installKey = keyFor(2, 2352);
    installOne(fixture.cnA, fixture.endpointA, 120, chat::ShardId(0), readKey, kBaseA);
    ReadHold firstRead;
    QuotaRepublish republish;
    fixture.cnA.setDelegatedReadHookForTesting(&holdRead, &firstRead);
    fixture.cnA.setDelegatedReadCompletionHookForTesting(
        &waitForSameSlotToRepublish, &republish);

    std::string readerError;
    std::thread reader([&] {
        try {
            auto worker = fixture.bindWorker(0);
            for (std::size_t batch = 0; batch < 9; ++batch) {
                const std::array<chat::Key, 1> keys{readKey};
                std::array<std::optional<chat::Value>, 1> results{};
                fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
                require(results[0] == std::optional<chat::Value>{kBaseA},
                        "quota fixture delegated read lost its Base result");
            }
        } catch (const std::exception& error) {
            readerError = error.what();
        }
    });
    bool firstReadEntered = false;
    for (std::uint64_t spin = 0; spin < 100000000ull; ++spin) {
        if (firstRead.entries.load(std::memory_order_acquire) != 0) {
            firstReadEntered = true;
            break;
        }
        _mm_pause();
    }
    require(firstReadEntered, "quota fixture did not acquire its first delegated read");

    // This producer endpoint and Worker 0's first fixed read slot both bind
    // to CN-A lane 0. The install is therefore queued in the exact consumer
    // whose consecutive-read counter the test drives.
    queueInstall(fixture.cnA, fixture.endpointA, 121, chat::ShardId(0),
                 installKey, kBaseB);
    firstRead.release.store(true, std::memory_order_release);
    reader.join();
    require(readerError.empty(), "quota fixture delegated reader threw: " + readerError);
    const chat::DrainResult drain = fixture.cnA.drainGeneration(121);
    require(drain.status == chat::DrainStatus::Completed,
            "quota fixture install did not complete after read quota");
    const auto stats = fixture.cnA.delegatedReadStats();
    require(republish.completions.load(std::memory_order_acquire) == 9 &&
                stats.batches == 9 && stats.installQuotaServices == 1,
            "CN did not service exactly one queued install after eight read batches");
    auto worker = fixture.bindWorker(1);
    require(fixture.wn.lookupDirect(installKey, worker) ==
                std::optional<chat::Value>{kBaseB},
            "quota-induced install did not commit its Base value");
}

void testRuntimeNameMatchesConfiguredAdapter() {
    chat::DelegatedReadConfig config = Fixture::delegatedConfig();
#if CHAT_COROUTINE_RUNTIME_BOOST && !CHAT_COROUTINE_RUNTIME_CPP20
    config.runtime = chat::CoroutineRuntime::Boost;
#endif
    Fixture fixture(config);
    auto worker = fixture.bindWorker(0);
    require(std::string(fixture.reader.runtimeName()) ==
                (config.runtime == chat::CoroutineRuntime::Boost ? "boost" : "cpp20"),
            "delegated reader reported the wrong configured runtime");
}

void testBoostAdapterUsesTheSharedMailboxProtocol() {
#if CHAT_COROUTINE_RUNTIME_BOOST
    chat::DelegatedReadConfig config = Fixture::delegatedConfig();
    config.runtime = chat::CoroutineRuntime::Boost;
    config.coroutinesPerWorker = 3;
    config.batchCapacity = 1;
    Fixture fixture(config);
    const chat::Key first = keyFor(1, 1777);
    const chat::Key second = keyFor(96, 1888);
    installOne(fixture.cnA, fixture.endpointA, 107, chat::ShardId(0), first, kBaseA);
    installOne(fixture.cnB, fixture.endpointB, 108, chat::ShardId(1), second, kBaseB);
    auto worker = fixture.bindWorker(0);
    const std::array<chat::Key, 2> keys{first, second};
    std::array<std::optional<chat::Value>, 2> results{};
    fixture.reader.lookupBatch(fixture.wn, keys, results, worker);
    require(results[0] == std::optional<chat::Value>{kBaseA} &&
                results[1] == std::optional<chat::Value>{kBaseB},
            "Boost adapter did not consume the CN Base mailbox results");
    const chat::DelegatedReadStats stats = fixture.reader.stats();
    require(stats.delegatedBatches == 2 && stats.delegatedKeys == 2,
            "Boost adapter bypassed the shared delegated slot protocol");
#endif
}

void testUnavailableRuntimeFailsDuringStartupConfiguration() {
#if !CHAT_COROUTINE_RUNTIME_BOOST
    const chat::ShardMap topology = map();
    chat::WorkingNode wn(topology, wnConfig());
    chat::CooperativeNode cnA(topology, cnConfig(kCnA), wn);
    chat::CooperativeNode cnB(topology, cnConfig(kCnB), wn);
    const std::array<const chat::CooperativeNode*, 2> registry{&cnA, &cnB};
    wn.configureReadRegistry(registry);
    chat::DelegatedReader reader(wn);
    auto config = Fixture::delegatedConfig();
    config.runtime = chat::CoroutineRuntime::Boost;
    try {
        reader.configure(config, registry);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("unlinked Boost runtime was accepted at configure time");
#endif
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 1) {
            std::cerr << "usage: delegated_reader_test\n";
            return 2;
        }
        testDirectoryConfigurationFailsClosedBeforeConsumersStart();
        std::cout << "[PASS] Base directory configuration fails closed\n";
        testReadSlotBindingFailsAfterConsumerStartup();
        std::cout << "[PASS] read slot binding closes after consumer startup\n";
        testDelegatedBatchKeepsLocalRecencyAndCrossShardBaseResults();
        std::cout << "[PASS] delegated batch keeps local recency and cross-shard Base results\n";
        testLocalHitsDoNotDelegate();
        std::cout << "[PASS] local hits do not delegate\n";
        testDelegatedSlotsPackMissesAcrossLocalHits();
        std::cout << "[PASS] delegated slots pack misses across local hits\n";
        testDelegatedFailurePermanentlyClosesWorkerAdmission();
        std::cout << "[PASS] failed delegated call permanently closes worker admission\n";
        testDelegatedCompletionDoesNotReprobeLocalTables();
        std::cout << "[PASS] delegated completion does not re-probe local tables\n";
        testAutoWithOneCoroutineUsesDirectPath();
        std::cout << "[PASS] auto one-coroutine uses direct path\n";
        testAutoPressureKeepsOneRunnableBatchDirect();
        std::cout << "[PASS] auto pressure keeps one runnable batch direct\n";
        testDelegatedSlotReusesPartialAndFullBatchesWithoutLosingPresence();
        std::cout << "[PASS] delegated slots reuse partial/full presence-aware batches\n";
        testCompletePublishedAfterSweepIsCollectedBeforeSlotReuse();
        std::cout << "[PASS] Complete after sweep is collected before slot reuse\n";
        testDelegatedAdmissionClosesAfterCnStop();
        std::cout << "[PASS] delegated admission closes after CN shutdown\n";
        testReadyDelegatedReadCompletesDuringShutdown();
        std::cout << "[PASS] ready delegated read completes during CN shutdown\n";
        testOutOfOrderSlotCompletionsKeepInputResultPositions();
        std::cout << "[PASS] out-of-order slots preserve input result positions\n";
        testReadAndInstallCoexistWithoutInstallStarvation();
        std::cout << "[PASS] delegated reads coexist with install progress\n";
        testCnServicesQueuedInstallAfterExactlyEightReadyReadBatches();
        std::cout << "[PASS] CN services queued install after eight read batches\n";
        testRuntimeNameMatchesConfiguredAdapter();
        std::cout << "[PASS] configured runtime is reported by the reader\n";
        testBoostAdapterUsesTheSharedMailboxProtocol();
        std::cout << "[PASS] Boost adapter shares the delegated mailbox protocol\n";
        testUnavailableRuntimeFailsDuringStartupConfiguration();
        std::cout << "[PASS] unavailable runtime fails during startup configuration\n";
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
    return 0;
}
