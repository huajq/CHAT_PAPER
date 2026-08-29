// Task 7E-4: configure-once CooperativeNode read registry and the production
// direct/batch read path (WorkingNode::lookupDirect / lookupDirectBatch).
//
// What these tests pin:
//   - readiness gate BEFORE any probe: with an unconfigured registry, a key
//     that would hit the active table, the frozen table, the Base lane, or
//     nothing at all (complete miss) ALL throw std::logic_error. The proof
//     is behavioral plus counters: each scenario plants a value a probe
//     WOULD return (so a probe-first implementation would produce that value
//     instead of the throw), and the CooperativeNode cumulative service
//     counters are asserted unchanged across every rejected call (no CN
//     interaction at all). The read path has no production probe
//     hooks/counters and none were added; the planted-value shape is the
//     probe-ordering evidence.
//   - registry validation fails closed: a null pointer, a duplicate typed id
//     (the same object twice AND two objects carrying the same id), a
//     missing routed CN and a topology-inconsistent CN are all
//     std::invalid_argument; a second configuration is std::logic_error.
//     Every rejected attempt publishes nothing (the WorkingNode stays
//     unconfigured) and a later valid configuration succeeds.
//   - release/acquire publication: reader threads started BEFORE configure
//     reach the registry only through the readiness gate (a logic_error
//     retry loop — no other synchronization with the configuring thread), so
//     a successful first read proves the complete registry was visible the
//     moment readiness was observed; afterwards every reader verifies the
//     full key matrix across BOTH CN slots and all three sources.
//   - fixed recency active -> frozen -> Base with full 64-bit values: the
//     same key in all three sources returns the active value, frozen
//     shadows Base, stored 0 / bit-63 / UINT64_MAX round-trip verbatim from
//     every source, a stored 0 in a newer source still shadows older
//     sources, and a valid miss is std::nullopt (never an exception).
//   - batch: a plain ordered loop over caller-owned spans; a length mismatch
//     is std::invalid_argument and writes nothing; the readiness gate
//     precedes the length check.
//
// Task 7E-5 adds the integrated lifecycle/concurrency gate on one persistent
// framework fixture (see the IntegratedFramework comment below): a
// two-generation multi-CN handoff with stable CN/Base/ring/thread identities
// and first-report/last-report ack gating, late/duplicate report isolation,
// Base retention across generations, the deterministic concurrency races
// (continuous readers across generations, Base install vs lookupBase/
// lookupDirect old-or-new, the active -> frozen -> Base handoff serving only
// the recency value, lifecycle steps racing reader pins, idle rings keeping
// consumers alive, post-close enqueue rejection keeping the task, a failed
// generation never acknowledged) and the exact framework shutdown order.
// All coordination uses atomic latches and bounded _mm_pause spins (with
// wall-clock deadlines where a broken implementation could otherwise stall);
// no sleeps, no observed-counters-as-read-proof anywhere.
//
// Fixture topology: 4 shards with NON-CONTIGUOUS cooperative node ids; the
// two CNs serving WN 0 are constructed id-DESCENDING (5 before 2) and the
// registry span is passed in construction order, so neither construction nor
// registration order matches the typed id order:
//   shard 0 (high bytes [0,32))   -> WN 0 / CN 5
//   shard 1 (high bytes [32,64))  -> WN 0 / CN 2
//   shard 2 (high bytes [64,96))  -> WN 1 / CN 7
//   shard 3 (high bytes [96,128)) -> WN 1 / CN 9

#include "chat/cooperative_node.hpp"
#include "chat/working_node.hpp"

#include "chat/install_task.hpp"
#include "chat/stable.hpp"
#include "chat/topology.hpp"

#include "flush/flush_storage.hpp"  // internal builder: a real published batch handle

#include <array>
#include <atomic>
#include <chrono>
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

// The brief's recency constants: the same key carries a unique value per
// source, so a wrong-source hit is always observable.
constexpr chat::Value kActive = 0xA100000000000001ull;
constexpr chat::Value kFrozen = 0xF200000000000002ull;
constexpr chat::Value kBase   = 0xB300000000000003ull;

constexpr chat::CooperativeNodeId kCnA{5};  // serves shard 0
constexpr chat::CooperativeNodeId kCnB{2};  // serves shard 1

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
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

chat::ShardMap directMap() {
    std::vector<chat::ShardPlacement> placements;
    placements.push_back({chat::ShardId(0), chat::WorkingNodeId(0),
                          chat::CooperativeNodeId(5), chat::EndpointId(0), 0, 0});
    placements.push_back({chat::ShardId(1), chat::WorkingNodeId(0),
                          chat::CooperativeNodeId(2), chat::EndpointId(0), 0, 1});
    placements.push_back({chat::ShardId(2), chat::WorkingNodeId(1),
                          chat::CooperativeNodeId(7), chat::EndpointId(1), 0, 2});
    placements.push_back({chat::ShardId(3), chat::WorkingNodeId(1),
                          chat::CooperativeNodeId(9), chat::EndpointId(1), 0, 3});
    return chat::ShardMap(std::move(placements));
}

chat::WorkingNodeConfig wnConfig(std::uint32_t workers) {
    chat::WorkingNodeConfig config;
    config.node = chat::WorkingNodeId(0);
    config.workerCount = workers;
    // WN 0 owns high bytes [0,64): the 64-high-byte skeleton needs
    // 64 x 257 x 4160 B ~= 65.3 MiB of prebuild.
    config.arenaBytes = 128ull << 20;
    config.prebuildBytes = 72ull << 20;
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

std::uint64_t keyBits(std::uint32_t highByte, std::uint64_t low) {
    return (static_cast<std::uint64_t>(highByte) << 56) | low;
}

chat::Key keyFor(std::uint32_t highByte, std::uint64_t low) {
    return static_cast<chat::Key>(keyBits(highByte, low));
}

struct StableSpec {
    chat::ShardId shard;
    chat::ArtAnchor anchor;
    std::vector<chat::MaterializedEntry> entries;  // explicit, strictly ascending
};

// A real published format-A FlushBatch (same internal-builder pattern as the
// cooperative node tests).
std::shared_ptr<const chat::FlushBatch> buildBatch(chat::GenerationId generation,
                                                   const std::vector<StableSpec>& specs) {
    std::uint64_t totalEntries = 0;
    for (const StableSpec& spec : specs) {
        totalEntries += spec.entries.size();
    }
    chat::FlushBatchBuilder builder(chat::StablePayloadFormat::MaterializedKeyTid,
                                    generation, specs.size(),
                                    totalEntries * sizeof(chat::MaterializedEntry), 0);
    auto* payload =
        reinterpret_cast<chat::MaterializedEntry*>(builder.payload().data());
    std::uint64_t cursor = 0;
    for (std::size_t index = 0; index < specs.size(); ++index) {
        for (const chat::MaterializedEntry& entry : specs[index].entries) {
            payload[cursor++] = entry;
        }
        builder.descriptors()[index] = chat::Stable{
            generation, specs[index].shard, specs[index].anchor,
            static_cast<std::uint32_t>(specs[index].entries.size()),
            (cursor - specs[index].entries.size()) *
                sizeof(chat::MaterializedEntry)};
    }
    return builder.finalize();
}

chat::InstallTask makeTask(const std::shared_ptr<const chat::FlushBatch>& batch,
                           std::uint32_t stableIndex,
                           chat::CooperativeNodeId cn) {
    const chat::Stable& stable = batch->stables()[stableIndex];
    chat::InstallTask task;
    task.batch = batch;
    task.stable_index = stableIndex;
    task.generation = stable.generation;
    task.shard = stable.shard;
    task.cooperative_node = cn;
    task.anchor = stable.anchor;
    task.sequence = stableIndex;
    task.epoch = 0;
    return task;
}

// Runs one complete CN generation (open -> enqueue -> close -> drain) that
// installs the given stables into the CN's persistent BaseLanes. The CN must
// be started. The WorkingNode completion protocol is not involved: the CN
// generation ids are independent of the WN generations.
void installBase(chat::CooperativeNode& cn,
                 chat::CooperativeNode::ProducerEndpoint& endpoint,
                 chat::GenerationId generation,
                 const std::vector<StableSpec>& specs) {
    const std::shared_ptr<const chat::FlushBatch> batch = buildBatch(generation, specs);
    cn.openGeneration(generation, batch->stables());
    for (std::uint32_t index = 0; index < batch->stables().size(); ++index) {
        require(endpoint.enqueueInstall(makeTask(batch, index, cn.node())) ==
                    chat::EnqueueResult::Accepted,
                "base install enqueue was rejected");
    }
    cn.closeGeneration(generation);
    const chat::DrainResult result = cn.drainGeneration(generation);
    require(result.status == chat::DrainStatus::Completed,
            "base install drain failed: " + result.firstError);
}

struct DirectFixture {
    const chat::ShardMap map;
    chat::WorkingNode wn;
    // Shuffled constructor order: the id-5 CN exists before the id-2 CN.
    chat::CooperativeNode cnA;
    chat::CooperativeNode cnB;
    chat::CooperativeNode::ProducerEndpoint endpointA;
    chat::CooperativeNode::ProducerEndpoint endpointB;

    explicit DirectFixture(std::uint32_t workers = 1)
        : map(directMap()),
          wn(map, wnConfig(workers)),
          cnA(map, cnConfig(kCnA), wn),
          cnB(map, cnConfig(kCnB), wn),
          endpointA(cnA.bindProducer()),
          endpointB(cnB.bindProducer()) {}

    // The registry span in construction (id-descending) order.
    std::array<const chat::CooperativeNode*, 2> registrySpan() const {
        return {&cnA, &cnB};
    }
    void configure() { wn.configureReadRegistry(registrySpan()); }
    void shutdown() {
        cnA.stop();
        cnA.join();
        cnB.stop();
        cnB.join();
    }
};

// The four unconfigured scenarios, each with a planted value a probe WOULD
// return: the std::logic_error can only come from a gate evaluated BEFORE
// any probe. The CN cumulative service counters are asserted unchanged
// across every rejected call (the read never touches a CN).
void testUnconfiguredRegistryRejectsBeforeAnyProbe() {
    DirectFixture fixture;
    auto ctx = fixture.wn.bindWorker(0);
    const chat::Key key = keyFor(1, 100);   // shard 0 -> CN 5
    const chat::Key miss = keyFor(3, 999);  // no source ever holds this key

    const auto cnCounters = [&] {
        return std::array<std::uint64_t, 6>{fixture.cnA.accepted(),
                                            fixture.cnA.completed(),
                                            fixture.cnA.failed(),
                                            fixture.cnB.accepted(),
                                            fixture.cnB.completed(),
                                            fixture.cnB.failed()};
    };
    const std::array<std::uint64_t, 6> zeros{};
    require(cnCounters() == zeros, "CN counters were dirty before the test");

    // (1) active hit: the value sits in the published ACTIVE table.
    require(fixture.wn.put(key, kActive, ctx) == chat::PutStatus::Stored,
            "setup put failed");
    requireLogicError([&] { fixture.wn.lookupDirect(key, ctx); },
                      "unconfigured registry did not throw before the active probe");
    require(cnCounters() == zeros, "an unconfigured active-hit read touched a CN");

    // (2) frozen hit: the same value now sits ONLY in the FROZEN generation
    // (the new active table is empty).
    chat::FrozenGenerationView view;
    require(fixture.wn.tryFreezeAndRotate(view) == chat::RotateStatus::Rotated,
            "setup rotation failed");
    requireLogicError([&] { fixture.wn.lookupDirect(key, ctx); },
                      "unconfigured registry did not throw before the frozen probe");
    require(cnCounters() == zeros, "an unconfigured frozen-hit read touched a CN");

    // (3) Base hit: the frozen generation is retired; only the Base lane
    // holds the key now.
    fixture.wn.releasePin(ctx);  // ack contract: the caller must hold no reader pin
    require(fixture.wn.acknowledgeFrozen(view.generation), "setup ack failed");
    fixture.cnA.start();
    installBase(fixture.cnA, fixture.endpointA, 41,
                {{chat::ShardId(0), chat::ArtAnchor{1, 0},
                  {{keyBits(1, 100), kBase}}}});
    const std::array<std::uint64_t, 6> installed = cnCounters();
    requireLogicError([&] { fixture.wn.lookupDirect(key, ctx); },
                      "unconfigured registry did not throw before the Base probe");
    require(cnCounters() == installed, "an unconfigured Base-hit read touched a CN");

    // (4) complete miss: no source holds the key at all.
    requireLogicError([&] { fixture.wn.lookupDirect(miss, ctx); },
                      "unconfigured registry did not throw on a complete miss");
    require(cnCounters() == installed, "an unconfigured miss touched a CN");

    // The batch readiness gate comes first too: it throws even with
    // mismatched lengths (the gate precedes the length check).
    const std::array<chat::Key, 2> keys{key, miss};
    std::array<std::optional<chat::Value>, 1> shortResults;
    requireLogicError(
        [&] { fixture.wn.lookupDirectBatch(keys, shortResults, ctx); },
        "the unconfigured batch did not throw before the length check");
    std::array<std::optional<chat::Value>, 2> results;
    requireLogicError([&] { fixture.wn.lookupDirectBatch(keys, results, ctx); },
                      "the unconfigured batch did not throw");

    // Configuration unlocks exactly the planted values: the data was there
    // all along — the gate alone rejected every read above.
    fixture.configure();
    require(fixture.wn.lookupDirect(key, ctx) == std::optional<chat::Value>{kBase},
            "the configured Base read lost the planted value");
    require(fixture.wn.lookupDirect(miss, ctx) == std::nullopt,
            "the configured miss read returned a value");
    fixture.shutdown();
}

// Every invalid configuration is rejected and publishes nothing; the valid
// configuration afterwards succeeds exactly once.
void testRegistryValidationFailsClosed() {
    DirectFixture fixture;
    auto ctx = fixture.wn.bindWorker(0);
    const chat::Key key = keyFor(1, 7);
    require(fixture.wn.put(key, kActive, ctx) == chat::PutStatus::Stored,
            "setup put failed");

    const auto requireStillUnconfigured = [&] {
        requireLogicError([&] { fixture.wn.lookupDirect(key, ctx); },
                          "a rejected configuration published the registry");
    };

    // Null registry entry.
    {
        const std::array<const chat::CooperativeNode*, 2> span{&fixture.cnA, nullptr};
        requireInvalidArgument([&] { fixture.wn.configureReadRegistry(span); },
                               "a null CooperativeNode was accepted");
    }
    requireStillUnconfigured();

    // Duplicate typed id: the same object twice ...
    {
        const std::array<const chat::CooperativeNode*, 2> span{&fixture.cnA,
                                                               &fixture.cnA};
        requireInvalidArgument([&] { fixture.wn.configureReadRegistry(span); },
                               "a duplicate CooperativeNode id was accepted");
    }
    // ... and two different objects carrying the same typed id.
    {
        chat::CooperativeNode again(fixture.map, cnConfig(kCnA), fixture.wn);
        const std::array<const chat::CooperativeNode*, 2> span{&fixture.cnA, &again};
        requireInvalidArgument([&] { fixture.wn.configureReadRegistry(span); },
                               "two CooperativeNodes with the same id were accepted");
    }
    requireStillUnconfigured();

    // Missing: shard 1 of WN 0 routes to CN 2, which is not registered.
    {
        const std::array<const chat::CooperativeNode*, 1> span{&fixture.cnA};
        requireInvalidArgument(
            [&] { fixture.wn.configureReadRegistry(span); },
            "a registry missing a routed CooperativeNode was accepted");
    }
    requireStillUnconfigured();

    // Wrong topology: the right typed ids over an altered ShardMap (the
    // endpoint of shard 1 differs).
    {
        std::vector<chat::ShardPlacement> placements;
        placements.push_back({chat::ShardId(0), chat::WorkingNodeId(0),
                              chat::CooperativeNodeId(5), chat::EndpointId(0), 0, 0});
        placements.push_back({chat::ShardId(1), chat::WorkingNodeId(0),
                              chat::CooperativeNodeId(2), chat::EndpointId(3), 0, 1});
        placements.push_back({chat::ShardId(2), chat::WorkingNodeId(1),
                              chat::CooperativeNodeId(7), chat::EndpointId(1), 0, 2});
        placements.push_back({chat::ShardId(3), chat::WorkingNodeId(1),
                              chat::CooperativeNodeId(9), chat::EndpointId(1), 0, 3});
        const chat::ShardMap alteredMap(std::move(placements));
        chat::CooperativeNode foreign(alteredMap, cnConfig(kCnB), fixture.wn);
        const std::array<const chat::CooperativeNode*, 2> span{&fixture.cnA, &foreign};
        requireInvalidArgument([&] { fixture.wn.configureReadRegistry(span); },
                               "a topology-inconsistent CooperativeNode was accepted");
    }
    requireStillUnconfigured();

    // Wrong topology with an especially easy-to-miss identity difference:
    // every placement field is identical except shard 1's CN thread weight.
    // The weight changes both its routed key band and its transport-worker
    // topology, so it is part of the immutable ShardMap identity.
    {
        std::vector<chat::ShardPlacement> placements;
        placements.push_back({chat::ShardId(0), chat::WorkingNodeId(0),
                              chat::CooperativeNodeId(5), chat::EndpointId(0), 0, 0,
                              1});
        placements.push_back({chat::ShardId(1), chat::WorkingNodeId(0),
                              chat::CooperativeNodeId(2), chat::EndpointId(0), 0, 1,
                              2});
        placements.push_back({chat::ShardId(2), chat::WorkingNodeId(1),
                              chat::CooperativeNodeId(7), chat::EndpointId(1), 0, 2,
                              1});
        placements.push_back({chat::ShardId(3), chat::WorkingNodeId(1),
                              chat::CooperativeNodeId(9), chat::EndpointId(1), 0, 3,
                              1});
        const chat::ShardMap weightedMap(std::move(placements));
        chat::CooperativeNode foreign(weightedMap, cnConfig(kCnB), fixture.wn);
        const std::array<const chat::CooperativeNode*, 2> span{&fixture.cnA, &foreign};
        requireInvalidArgument(
            [&] { fixture.wn.configureReadRegistry(span); },
            "a CooperativeNode with a different CN thread weight was accepted");
    }
    requireStillUnconfigured();

    // A valid configuration still succeeds after every rejected attempt ...
    fixture.configure();
    require(fixture.wn.lookupDirect(key, ctx) == std::optional<chat::Value>{kActive},
            "the configured registry lost the active value");

    // ... and exactly once: a second configuration is std::logic_error, with
    // an identical or a different span alike, and disturbs nothing.
    requireLogicError([&] { fixture.configure(); },
                      "a second identical configuration was accepted");
    const std::array<const chat::CooperativeNode*, 1> partial{&fixture.cnA};
    requireLogicError([&] { fixture.wn.configureReadRegistry(partial); },
                      "a second different configuration was accepted");
    require(fixture.wn.lookupDirect(key, ctx) == std::optional<chat::Value>{kActive},
            "a rejected second configuration disturbed the registry");
    fixture.shutdown();
}

// Release/acquire publication: the readers start BEFORE configure and reach
// the registry only through the readiness gate (a std::logic_error retry
// loop — no other synchronization with the configuring thread). A successful
// first read therefore proves the complete immutable registry was visible
// the moment readiness was observed; afterwards every reader verifies the
// full key matrix across BOTH CN slots and all three sources.
void testRegistryPublicationConcurrentReaders() {
    DirectFixture fixture(4);
    fixture.cnA.start();
    fixture.cnB.start();
    installBase(fixture.cnA, fixture.endpointA, 42,
                {{chat::ShardId(0), chat::ArtAnchor{1, 0},
                  {{keyBits(1, 11), kBase},
                   {keyBits(1, 12), kBase},
                   {keyBits(1, 13), kBase},
                   {keyBits(1, 14), 0}}}});
    installBase(fixture.cnB, fixture.endpointB, 43,
                {{chat::ShardId(1), chat::ArtAnchor{33, 0},
                  {{keyBits(33, 11), kBase},
                   {keyBits(33, 12), kBase}}}});
    {
        auto setup = fixture.wn.bindWorker(0);
        require(fixture.wn.put(keyFor(1, 11), kFrozen, setup) == chat::PutStatus::Stored,
                "frozen setup put failed");
        require(fixture.wn.put(keyFor(1, 12), kFrozen, setup) == chat::PutStatus::Stored,
                "frozen setup put failed");
        chat::FrozenGenerationView view;
        require(fixture.wn.tryFreezeAndRotate(view) == chat::RotateStatus::Rotated,
                "setup rotation failed");
        require(fixture.wn.put(keyFor(1, 11), kActive, setup) == chat::PutStatus::Stored,
                "active setup put failed");
        require(fixture.wn.put(keyFor(33, 11), kActive, setup) == chat::PutStatus::Stored,
                "active setup put failed");
    }  // the setup context releases worker 0 and its pin

    using Expectation = std::pair<chat::Key, std::optional<chat::Value>>;
    const std::array<Expectation, 8> matrix{{
        {keyFor(1, 11), kActive},
        {keyFor(1, 12), kFrozen},
        {keyFor(1, 13), kBase},
        {keyFor(1, 14), chat::Value{0}},
        {keyFor(1, 15), std::nullopt},
        {keyFor(33, 11), kActive},
        {keyFor(33, 12), kBase},
        {keyFor(33, 13), std::nullopt},
    }};

    std::atomic<std::uint64_t> failures{0};
    std::vector<std::thread> readers;
    readers.reserve(4);
    for (std::uint32_t worker = 0; worker < 4; ++worker) {
        readers.emplace_back([&, worker] {
            try {
                auto ctx = fixture.wn.bindWorker(worker);
                // Phase 1 (bounded): spin on the readiness gate only.
                bool published = false;
                for (std::uint64_t spin = 0; spin < 5000000ull && !published; ++spin) {
                    try {
                        if (fixture.wn.lookupDirect(keyFor(1, 13), ctx) ==
                            std::optional<chat::Value>{kBase}) {
                            published = true;
                        } else {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;  // a successful read with a wrong value
                        }
                    } catch (const std::logic_error&) {
                        _mm_pause();  // not configured yet: expected
                    }
                }
                if (!published) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    return;  // timed out waiting for the registry publication
                }
                // Phase 2: the complete registry serves the full matrix.
                for (int round = 0; round < 1000; ++round) {
                    for (const Expectation& expectation : matrix) {
                        if (fixture.wn.lookupDirect(expectation.first, ctx) !=
                            expectation.second) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            } catch (...) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    fixture.configure();
    for (std::thread& reader : readers) {
        reader.join();
    }
    require(failures.load(std::memory_order_relaxed) == 0,
            "concurrent readers observed an incomplete registry or wrong values");
    fixture.shutdown();
}

// Fixed recency with full 64-bit values from every source, including a
// stored 0 shadowing older sources, and recency across the frozen
// retirement.
void testDirectReadRecencyAndFullValues() {
    DirectFixture fixture;
    fixture.cnA.start();
    fixture.cnB.start();
    const chat::Value kBit63 = chat::Value{1} << 63;
    const chat::Value kMax = std::numeric_limits<chat::Value>::max();
    installBase(fixture.cnA, fixture.endpointA, 44,
                {{chat::ShardId(0), chat::ArtAnchor{1, 0},
                  {{keyBits(1, 1), kBase},     // recency key: all three sources
                   {keyBits(1, 2), kBase},     // frozen-over-Base
                   {keyBits(1, 3), kBase},     // Base-only
                   {keyBits(1, 4), 0},         // Base stored 0
                   {keyBits(1, 5), kBit63},    // Base stored bit-63
                   {keyBits(1, 6), kMax},      // Base stored UINT64_MAX
                   {keyBits(1, 7), kBase}}}}); // an active stored 0 shadows this
    installBase(fixture.cnB, fixture.endpointB, 45,
                {{chat::ShardId(1), chat::ArtAnchor{33, 0},
                  {{keyBits(33, 1), kBase},    // second registry slot, Base-only
                   {keyBits(33, 2), kBase}}}});// second slot, active-over-Base

    auto ctx = fixture.wn.bindWorker(0);
    // Frozen generation content (written pre-rotation).
    require(fixture.wn.put(keyFor(1, 1), kFrozen, ctx) == chat::PutStatus::Stored,
            "frozen put failed");
    require(fixture.wn.put(keyFor(1, 2), kFrozen, ctx) == chat::PutStatus::Stored,
            "frozen put failed");
    require(fixture.wn.put(keyFor(1, 10), 0, ctx) == chat::PutStatus::Stored,
            "frozen stored-0 put failed");
    require(fixture.wn.put(keyFor(1, 11), kBit63, ctx) == chat::PutStatus::Stored,
            "frozen bit-63 put failed");
    require(fixture.wn.put(keyFor(1, 12), kMax, ctx) == chat::PutStatus::Stored,
            "frozen UINT64_MAX put failed");
    chat::FrozenGenerationView view;
    require(fixture.wn.tryFreezeAndRotate(view) == chat::RotateStatus::Rotated,
            "rotation failed");
    // Active generation content (written post-rotation).
    require(fixture.wn.put(keyFor(1, 1), kActive, ctx) == chat::PutStatus::Stored,
            "active put failed");
    require(fixture.wn.put(keyFor(1, 7), 0, ctx) == chat::PutStatus::Stored,
            "active stored-0 put failed");
    require(fixture.wn.put(keyFor(1, 13), kBit63, ctx) == chat::PutStatus::Stored,
            "active bit-63 put failed");
    require(fixture.wn.put(keyFor(1, 14), kMax, ctx) == chat::PutStatus::Stored,
            "active UINT64_MAX put failed");
    require(fixture.wn.put(keyFor(33, 2), kActive, ctx) == chat::PutStatus::Stored,
            "second-slot active put failed");

    fixture.configure();

    // Fixed recency, the brief's shape.
    const chat::Key key = keyFor(1, 1);
    require(fixture.wn.lookupDirect(key, ctx) == std::optional<chat::Value>{kActive},
            "active did not shadow frozen/Base");
    require(fixture.wn.lookupDirect(keyFor(1, 2), ctx) ==
                std::optional<chat::Value>{kFrozen},
            "frozen did not shadow Base");
    require(fixture.wn.lookupDirect(keyFor(1, 3), ctx) ==
                std::optional<chat::Value>{kBase},
            "Base-only key was not served from Base");

    // Full 64-bit values round-trip verbatim from every source.
    require(fixture.wn.lookupDirect(keyFor(1, 4), ctx) == std::optional<chat::Value>{0},
            "Base stored 0 was not returned verbatim");
    require(fixture.wn.lookupDirect(keyFor(1, 5), ctx) ==
                std::optional<chat::Value>{kBit63},
            "Base stored bit-63 was not returned verbatim");
    require(fixture.wn.lookupDirect(keyFor(1, 6), ctx) ==
                std::optional<chat::Value>{kMax},
            "Base stored UINT64_MAX was not returned verbatim");
    require(fixture.wn.lookupDirect(keyFor(1, 10), ctx) ==
                std::optional<chat::Value>{0},
            "frozen stored 0 was not returned verbatim");
    require(fixture.wn.lookupDirect(keyFor(1, 11), ctx) ==
                std::optional<chat::Value>{kBit63},
            "frozen stored bit-63 was not returned verbatim");
    require(fixture.wn.lookupDirect(keyFor(1, 12), ctx) ==
                std::optional<chat::Value>{kMax},
            "frozen stored UINT64_MAX was not returned verbatim");
    // A stored 0 in a NEWER source still shadows older sources (no
    // zero fall-through).
    require(fixture.wn.lookupDirect(keyFor(1, 7), ctx) == std::optional<chat::Value>{0},
            "active stored 0 did not shadow Base");
    require(fixture.wn.lookupDirect(keyFor(1, 13), ctx) ==
                std::optional<chat::Value>{kBit63},
            "active stored bit-63 was not returned verbatim");
    require(fixture.wn.lookupDirect(keyFor(1, 14), ctx) ==
                std::optional<chat::Value>{kMax},
            "active stored UINT64_MAX was not returned verbatim");

    // The second registry slot.
    require(fixture.wn.lookupDirect(keyFor(33, 1), ctx) ==
                std::optional<chat::Value>{kBase},
            "the second registry slot lost the Base value");
    require(fixture.wn.lookupDirect(keyFor(33, 2), ctx) ==
                std::optional<chat::Value>{kActive},
            "the second registry slot lost the active value");

    // Valid misses are std::nullopt, never an exception.
    require(fixture.wn.lookupDirect(keyFor(1, 200), ctx) == std::nullopt,
            "a gap key hit in shard 0");
    require(fixture.wn.lookupDirect(keyFor(33, 200), ctx) == std::nullopt,
            "a gap key hit in shard 1");

    // Foreign keys fail closed.
    requireInvalidArgument([&] { fixture.wn.lookupDirect(keyFor(64, 1), ctx); },
                           "a key routing to a different WorkingNode was accepted");
    requireInvalidArgument([&] { fixture.wn.lookupDirect(-1, ctx); },
                           "a negative key was accepted");
    requireInvalidArgument([&] { fixture.cnB.lookupBase(keyFor(1, 1)); },
                           "lookupBase accepted a key routing to a different CooperativeNode");
    requireInvalidArgument([&] { fixture.cnB.lookupBase(-1); },
                           "lookupBase accepted a negative key");

    // Recency survives the frozen retirement: the active value is unchanged,
    // the frozen-over-Base key falls back to Base, and frozen-only content
    // is gone.
    fixture.wn.releasePin(ctx);  // ack contract: the caller must hold no reader pin
    require(fixture.wn.acknowledgeFrozen(view.generation), "acknowledgement failed");
    require(fixture.wn.lookupDirect(key, ctx) == std::optional<chat::Value>{kActive},
            "active value changed across the acknowledgement");
    require(fixture.wn.lookupDirect(keyFor(1, 2), ctx) ==
                std::optional<chat::Value>{kBase},
            "frozen-over-Base did not fall back to Base after the retirement");
    require(fixture.wn.lookupDirect(keyFor(1, 10), ctx) == std::nullopt,
            "retired frozen content stayed visible");
    require(fixture.wn.lookupDirect(keyFor(1, 7), ctx) == std::optional<chat::Value>{0},
            "active stored 0 changed across the acknowledgement");
    fixture.shutdown();
}

// The batch is a plain ordered loop over caller-owned spans; a length
// mismatch is std::invalid_argument and writes nothing.
void testDirectReadBatch() {
    DirectFixture fixture;
    fixture.cnA.start();
    fixture.cnB.start();
    installBase(fixture.cnA, fixture.endpointA, 46,
                {{chat::ShardId(0), chat::ArtAnchor{1, 0},
                  {{keyBits(1, 1), kBase},
                   {keyBits(1, 2), 0}}}});
    installBase(fixture.cnB, fixture.endpointB, 47,
                {{chat::ShardId(1), chat::ArtAnchor{33, 0},
                  {{keyBits(33, 1), kBase}}}});
    auto ctx = fixture.wn.bindWorker(0);
    require(fixture.wn.put(keyFor(1, 5), kFrozen, ctx) == chat::PutStatus::Stored,
            "frozen put failed");
    chat::FrozenGenerationView view;
    require(fixture.wn.tryFreezeAndRotate(view) == chat::RotateStatus::Rotated,
            "rotation failed");
    require(fixture.wn.put(keyFor(1, 9), kActive, ctx) == chat::PutStatus::Stored,
            "active put failed");
    fixture.configure();

    // Caller-owned storage only; mixed sources in mixed ordering.
    const std::array<chat::Key, 6> keys{
        keyFor(1, 9),    // active hit
        keyFor(1, 200),  // miss
        keyFor(1, 1),    // Base hit
        keyFor(1, 5),    // frozen hit
        keyFor(1, 2),    // Base stored 0
        keyFor(33, 1),   // second registry slot
    };
    const std::array<std::optional<chat::Value>, 6> expected{
        kActive, std::nullopt, kBase, kFrozen, chat::Value{0}, kBase};
    std::array<std::optional<chat::Value>, 6> results;
    // The sentinel proves every slot was written by the batch.
    results.fill(std::optional<chat::Value>{0xEE});
    fixture.wn.lookupDirectBatch(keys, results, ctx);
    require(results == expected, "batch results are not the ordered per-key direct reads");

    // Length mismatch: std::invalid_argument, and nothing is written.
    std::array<std::optional<chat::Value>, 5> shortResults;
    shortResults.fill(std::optional<chat::Value>{0xEE});
    requireInvalidArgument(
        [&] {
            fixture.wn.lookupDirectBatch(
                keys, std::span<std::optional<chat::Value>>(shortResults), ctx);
        },
        "a length-mismatched batch was accepted");
    for (const std::optional<chat::Value>& slot : shortResults) {
        require(slot == std::optional<chat::Value>{0xEE},
                "a length-mismatched batch wrote output slots");
    }

    // An empty batch is a no-op.
    fixture.wn.lookupDirectBatch(std::span<const chat::Key>{},
                                 std::span<std::optional<chat::Value>>{}, ctx);
    fixture.shutdown();
}

}  // namespace

// ---------------------------------------------------------------------------
// Task 7E-5: integrated lifecycle/concurrency gate.
//
// IntegratedFramework wires the full framework data path on ONE persistent
// service set (one WorkingNode, two CooperativeNodes with their BaseLanes,
// rings and consumer threads): WN writes -> rotation -> required-set freeze
// -> CN generation open -> handoff producers -> close -> drain -> per-CN
// report -> WorkingNode aggregate ack -> production direct reads, repeated
// over multiple generations. The fixture startup order is fixed (the brief's
// chain): construct map -> WorkingNode -> CooperativeNodes (BaseLanes/rings)
// -> configure the WorkingNode read registry -> start each CooperativeNode
// once -> open the first generation -> open producer/read admission. The
// fixture enforces the order with fail-closed requires, tracks the per-CN
// identity evidence (addresses, lane/ring storage, consumer thread ids) and
// records the shutdown event log.
//
// Concurrency is coordinated with atomic latches and bounded _mm_pause spins
// (wall-clock deadlines where a broken implementation could stall a wait);
// there are no sleeps and no read-side counters standing in for probes.
// ---------------------------------------------------------------------------

namespace {

chat::Key keyForAnchor(std::uint32_t high, std::uint32_t second, std::uint64_t low) {
    return static_cast<chat::Key>((static_cast<std::uint64_t>(high) << 56) |
                                  (static_cast<std::uint64_t>(second) << 48) | low);
}

// The uint64 key-bits form of keyForAnchor, for MaterializedEntry specs.
std::uint64_t keyBitsAnchor(std::uint32_t high, std::uint32_t second, std::uint64_t low) {
    return static_cast<std::uint64_t>(keyForAnchor(high, second, low));
}

// Bounded wait with a wall-clock deadline: the predicate is re-evaluated
// after every _mm_pause, and a broken implementation fails closed instead of
// hanging the suite.
template <typename Fn>
void spinUntil(Fn&& condition, const std::string& what) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!condition()) {
        require(std::chrono::steady_clock::now() < deadline,
                "timed out waiting for " + what);
        _mm_pause();
    }
}

void spinBriefly() {
    for (int i = 0; i < 200000; ++i) {
        _mm_pause();
    }
}

// An idle gap of pure bounded spins (no sleep), used to prove that idle rings
// and inter-generation idle never retire the persistent consumers.
void spinIdleGap() {
    for (int i = 0; i < 20; ++i) {
        spinBriefly();
    }
}

// Deterministic hold point inside the CN consumer: the generation-matching
// task is already popped off the ring but neither installed nor completed
// while the latch holds. Armed once before start(); holdGeneration is written
// before arming and never changed while consumers run (the hook contract).
struct HoldLatch {
    std::atomic<std::uint64_t> entered{0};
    std::atomic<bool> released{false};
    chat::GenerationId holdGeneration = 0;
};

void holdHook(void* context, const chat::InstallTask& task) {
    auto* latch = static_cast<HoldLatch*>(context);
    if (task.generation != latch->holdGeneration) {
        return;  // only the marked generation parks
    }
    latch->entered.fetch_add(1, std::memory_order_acq_rel);
    while (!latch->released.load(std::memory_order_acquire)) {
        _mm_pause();
    }
}

// Unwind safety: a failing assertion must never leave a consumer parked.
struct LatchRelease {
    HoldLatch& latch;
    ~LatchRelease() { latch.released.store(true, std::memory_order_release); }
};

// One directly-probed key expectation for the continuous readers. `before` is
// the only legal value until `after` is observed; from then on `before` is
// illegal (monotone one-way transition). A constant expectation sets
// before == after.
struct ReaderExpectation {
    chat::Key key;
    std::optional<chat::Value> before;
    std::optional<chat::Value> after;
};

// All per-generation material in one place: the WN-side writes, the (real
// published format-A) FlushBatch carrying the same content, and the per-CN
// expected descriptor/task splits. The CN-side batch content is exactly what
// a serialization of the frozen generation would carry for these writes.
struct GenerationWork {
    chat::GenerationId generation = 0;
    std::shared_ptr<const chat::FlushBatch> batch;
    std::vector<std::pair<chat::Key, chat::Value>> writes;  // flattened, both shards
    std::vector<chat::Stable> expectedA;   // descriptors routed to CN 5 (shard 0)
    std::vector<chat::Stable> expectedB;   // descriptors routed to CN 2 (shard 1)
    std::vector<chat::InstallTask> tasksA;
    std::vector<chat::InstallTask> tasksB;
};

GenerationWork makeGenerationWork(const chat::ShardMap& map,
                                  chat::GenerationId generation,
                                  const std::vector<StableSpec>& specs) {
    GenerationWork work;
    work.generation = generation;
    work.batch = buildBatch(generation, specs);
    const std::span<const chat::Stable> stables = work.batch->stables();
    for (std::uint32_t index = 0; index < stables.size(); ++index) {
        const chat::Stable& stable = stables[index];
        const chat::ShardPlacement& placement = map.route(
            (static_cast<std::uint64_t>(stable.anchor.high) << 56) |
            (static_cast<std::uint64_t>(stable.anchor.second) << 48));
        require(placement.shard == stable.shard,
                "a StableSpec shard disagrees with ShardMap routing");
        if (placement.cooperativeNode == kCnA) {
            work.expectedA.push_back(stable);
            work.tasksA.push_back(makeTask(work.batch, index, kCnA));
        } else if (placement.cooperativeNode == kCnB) {
            work.expectedB.push_back(stable);
            work.tasksB.push_back(makeTask(work.batch, index, kCnB));
        } else {
            require(false, "a StableSpec routes outside the fixture CooperativeNodes");
        }
    }
    require(!work.expectedA.empty() && !work.expectedB.empty(),
            "a generation must carry at least one Stable per required CooperativeNode");
    for (const StableSpec& spec : specs) {
        for (const chat::MaterializedEntry& entry : spec.entries) {
            work.writes.push_back(
                {static_cast<chat::Key>(entry.key), entry.value});
        }
    }
    return work;
}

// A by-reference view of the persistent CooperativeNodes, so the shutdown
// body iterates the services themselves (cn.stop() / cn.join()), not
// pointers.
class CooperativeNodeRefs {
public:
    CooperativeNodeRefs(chat::CooperativeNode& a, chat::CooperativeNode& b)
        : nodes_{&a, &b} {}
    class Iterator {
    public:
        explicit Iterator(chat::CooperativeNode* const* it) : it_(it) {}
        chat::CooperativeNode& operator*() const { return **it_; }
        Iterator& operator++() { ++it_; return *this; }
        bool operator==(const Iterator& other) const { return it_ == other.it_; }
        bool operator!=(const Iterator& other) const { return !(*this == other); }
    private:
        chat::CooperativeNode* const* it_;
    };
    Iterator begin() const { return Iterator(nodes_.data()); }
    Iterator end() const { return Iterator(nodes_.data() + nodes_.size()); }

private:
    std::array<chat::CooperativeNode*, 2> nodes_;
};

// The persistent two-CN framework over directMap() (CN 5 serves shard 0, CN 2
// serves shard 1 of WorkingNode 0; the CNs are constructed id-descending).
// Worker id 0 is the driver (writes + lifecycle); workers 1..readerCount are
// the continuous readers.
class IntegratedFramework {
public:
    // The per-generation stable-identity evidence: the persistent CN objects,
    // their BaseLane and ring storage, and the consumer thread ids must never
    // change from framework startup to shutdown.
    struct IdentitySnapshot {
        const chat::CooperativeNode* cnA = nullptr;
        const chat::CooperativeNode* cnB = nullptr;
        const chat::BaseLane* laneA = nullptr;
        const chat::BaseLane* laneB = nullptr;
        const chat::SpscRing* ringA = nullptr;
        const chat::SpscRing* ringB = nullptr;
        std::thread::id consumerA;
        std::thread::id consumerB;
        friend bool operator==(const IdentitySnapshot&, const IdentitySnapshot&) = default;
    };

    explicit IntegratedFramework(std::uint32_t readerCount = 0)
        : map_(directMap()),
          wn_(std::make_unique<chat::WorkingNode>(map_, wnConfig(1 + readerCount))),
          cnA_(std::make_unique<chat::CooperativeNode>(map_, cnConfig(kCnA), *wn_)),
          cnB_(std::make_unique<chat::CooperativeNode>(map_, cnConfig(kCnB), *wn_)),
          endpointA_(cnA_->bindProducer()),
          endpointB_(cnB_->bindProducer()),
          readerCount_(readerCount) {
        writerCtx_.emplace(wn_->bindWorker(0));
    }
    IntegratedFramework(const IntegratedFramework&) = delete;
    IntegratedFramework& operator=(const IntegratedFramework&) = delete;
    ~IntegratedFramework() {
        // Unwind backstop: close admission and join every spawned thread
        // before member destruction. Members are declared map -> WN -> CNs, so
        // destruction retires the CooperativeNodes (whose destructors
        // backstop stop()+join()) before the WorkingNode, before the map.
        admissionOpen_.store(false, std::memory_order_release);
        for (std::thread& thread : producerThreads_) {
            if (thread.joinable()) thread.join();
        }
        for (std::thread& thread : readerThreads_) {
            if (thread.joinable()) thread.join();
        }
    }

    // --- fixed startup order -------------------------------------------------

    void configureEveryWorkingNodeRegistry() {
        require(!registryConfigured_, "the read registry was configured twice");
        const std::array<const chat::CooperativeNode*, 2> registry{cnA_.get(), cnB_.get()};
        wn_->configureReadRegistry(registry);
        registryConfigured_ = true;
    }
    void startEachCooperativeNodeOnce() {
        require(registryConfigured_, "CooperativeNodes started before the registry");
        require(!started_, "a CooperativeNode was started twice");
        cnA_->start();
        cnB_->start();
        started_ = true;
    }
    void openProducerAndReadAdmission() {
        require(started_, "admission opened before the services were ready");
        require(!admissionClosed_, "admission reopened after the shutdown close");
        admissionOpen_.store(true, std::memory_order_release);
    }

    // --- per-generation driver chain (the brief's Step-1 helpers) -----------

    IdentitySnapshot captureStableAddressesAndThreadIds() const {
        return IdentitySnapshot{cnA_.get(), cnB_.get(),
                                cnA_->laneForTesting(chat::ShardId(0)),
                                cnB_->laneForTesting(chat::ShardId(1)),
                                cnA_->ringStorageForTesting(0),
                                cnB_->ringStorageForTesting(0),
                                cnA_->consumerIdForTesting(0),
                                cnB_->consumerIdForTesting(0)};
    }

    // WN producer writes for the current active generation (driver thread).
    void writeActiveContent(const GenerationWork& work) {
        require(!admissionClosed_, "write admission is closed");
        for (const auto& [key, value] : work.writes) {
            require(wn_->put(key, value, *writerCtx_) == chat::PutStatus::Stored,
                    "framework write failed");
        }
    }

    // Freezes the current active generation and freezes its required CN set.
    chat::GenerationId freezeRequiredCnSet(
        chat::GenerationId expected,
        std::span<const chat::CooperativeNodeId> requiredIds) {
        require(!admissionClosed_, "rotation admission is closed");
        require(!finalFrozenPending_ && !finalOpen_,
                "a previous generation is still in flight");
        chat::FrozenGenerationView view;
        require(wn_->tryFreezeAndRotate(view) == chat::RotateStatus::Rotated,
                "framework rotation failed");
        require(view.generation == expected, "frozen generation id mismatch");
        wn_->beginCooperativeCompletion(view.generation, requiredIds);
        finalGeneration_ = view.generation;
        finalFrozenPending_ = true;
        // The driver's worker-0 pin may still reference the just-retired
        // active table; the aggregate acknowledgement would wait on the
        // driver's own reader slot. Release it before any report can ack.
        wn_->releasePin(*writerCtx_);
        return view.generation;
    }

    // Opens the generation on every required CN with its expected Stable set.
    void openAllRequired(const GenerationWork& work) {
        require(!admissionClosed_, "generation admission is closed");
        require(registryConfigured_ && started_,
                "a generation opened before all required services were ready");
        require(finalFrozenPending_ && work.generation == finalGeneration_,
                "open without the matching frozen generation");
        cnA_->openGeneration(work.generation, work.expectedA);
        cnB_->openGeneration(work.generation, work.expectedB);
        finalFrozenPending_ = false;
        finalOpen_ = true;
    }

    // Spawns one handoff producer thread per fixture CN endpoint, all
    // released by a common gate. The work object must outlive the join.
    void runProducers(const std::vector<chat::InstallTask>& tasksA,
                      const std::vector<chat::InstallTask>& tasksB) {
        require(finalOpen_, "producers started without an open generation");
        require(admissionOpen_.load(std::memory_order_acquire) && !admissionClosed_,
                "producer admission is not open");
        require(!producersActive_, "producer threads are already running");
        producerRejected_.store(0, std::memory_order_release);
        producerGate_.store(false, std::memory_order_release);
        producerThreads_.emplace_back(
            [this, &tasksA] { produceInto(endpointA_, tasksA); });
        producerThreads_.emplace_back(
            [this, &tasksB] { produceInto(endpointB_, tasksB); });
        producersActive_ = true;
        producerGate_.store(true, std::memory_order_release);
    }
    void runProducers(const GenerationWork& work) {
        require(work.generation == finalGeneration_, "producer work/generation mismatch");
        runProducers(work.tasksA, work.tasksB);
    }
    // Joins every producer thread (the driver-close precondition) and
    // requires that every task was accepted.
    void joinProducers() {
        if (!producersActive_) {
            return;
        }
        for (std::thread& thread : producerThreads_) {
            thread.join();
        }
        producerThreads_.clear();
        producersActive_ = false;
        require(producerRejected_.load(std::memory_order_acquire) == 0,
                "a producer thread observed a routing rejection");
        producersJoinedForGeneration_ = finalGeneration_;
    }
    void runAndJoinProducers(const GenerationWork& work) {
        runProducers(work);
        joinProducers();
    }

    // Closes the generation on every required CN; the producers of the
    // generation must have joined first (driver contract, enforced here).
    void closeAllRequired(chat::GenerationId generation) {
        require(finalOpen_ && generation == finalGeneration_,
                "close without the matching open generation");
        require(producersJoinedForGeneration_ == generation,
                "the generation's producers were not joined before close");
        cnA_->closeGeneration(generation);
        cnB_->closeGeneration(generation);
        finalOpen_ = false;
        finalClosed_ = true;
    }

    // Drains every required CN and hands each report to the WorkingNode
    // aggregation: the first report must leave the frozen generation
    // published, the last all-success report acks it exactly once.
    void drainAndReportAll(chat::GenerationId generation) {
        require(finalClosed_ && generation == finalGeneration_,
                "drain without the matching closed generation");
        const chat::DrainResult first = cnA_->drainGeneration(generation);
        require(first.status == chat::DrainStatus::Completed,
                "first CN drain failed: " + first.firstError);
        wn_->reportCooperativeCompletion(first);
        require(wn_->frozenForTesting() != nullptr,
                "the first CN report acknowledged early");
        const chat::DrainResult last = cnB_->drainGeneration(generation);
        require(last.status == chat::DrainStatus::Completed,
                "last CN drain failed: " + last.firstError);
        wn_->reportCooperativeCompletion(last);
        require(wn_->frozenForTesting() == nullptr,
                "the last all-success report did not acknowledge");
        const chat::CooperativeCompletionSnapshot snapshot = wn_->completionForTesting();
        require(snapshot.generation == generation && snapshot.requiredCount == 2 &&
                    snapshot.reportedCount == 2 && !snapshot.failed &&
                    snapshot.ackAttempted && snapshot.acknowledged,
                "the generation was not acknowledged exactly once");
        lastDrainA_ = first;
        lastDrainB_ = last;
        finalClosed_ = false;
    }
    void closeDrainAndReportAll(chat::GenerationId generation) {
        closeAllRequired(generation);
        drainAndReportAll(generation);
    }

    // --- continuous readers ---------------------------------------------------

    // Spawns the continuous readers (workers 1..readerCount). Every probe is a
    // direct production read; every observed value must be legal for its key
    // at that moment (see ReaderExpectation), forever, or the read failed.
    void spawnReaders(const std::vector<ReaderExpectation>& expectations) {
        require(admissionOpen_.load(std::memory_order_acquire) && !admissionClosed_,
                "read admission is not open");
        require(readerThreads_.empty(), "readers already spawned");
        for (std::uint32_t index = 0; index < readerCount_; ++index) {
            readerThreads_.emplace_back(
                [this, worker = index + 1, expectations] { readerMain(worker, expectations); });
        }
    }

    // --- framework shutdown seams (the brief's Step-3 body) -------------------

    void closeWriteRotationGenerationReadAdmission() {
        admissionOpen_.store(false, std::memory_order_release);
        admissionClosed_ = true;
        logEvent("admission-closed");
    }
    void joinWorkingNodeProducerHandoffAndReadThreads() {
        require(admissionClosed_, "threads joined before admission closed");
        joinProducers();  // idempotent; a no-op when none are in flight
        for (std::thread& thread : readerThreads_) {
            thread.join();
        }
        readerThreads_.clear();
        threadsJoined_ = true;
        logEvent("threads-joined");
    }
    bool hasFinalOpenGeneration() const { return finalOpen_; }
    void closeFinalGenerationAfterProducerJoin() {
        require(finalOpen_, "no final open generation");
        require(producersJoinedForGeneration_ == finalGeneration_,
                "the final generation's producers were not joined");
        cnA_->closeGeneration(finalGeneration_);
        cnB_->closeGeneration(finalGeneration_);
        finalOpen_ = false;
        finalClosed_ = true;
        logEvent("final-generation-closed");
    }
    void drainRequiredCnsAndReport() {
        require(finalClosed_, "no closed final generation to drain");
        const chat::DrainResult first = cnA_->drainGeneration(finalGeneration_);
        const chat::DrainResult last = cnB_->drainGeneration(finalGeneration_);
        lastDrainA_ = first;
        lastDrainB_ = last;
        allSucceeded_ = first.status == chat::DrainStatus::Completed &&
                        last.status == chat::DrainStatus::Completed;
        wn_->reportCooperativeCompletion(first);
        wn_->reportCooperativeCompletion(last);
        finalReported_ = true;
        logEvent("drain-reported");
    }
    void finishAggregateAckOnlyOnAllSuccess() {
        require(finalReported_, "no drained final generation");
        finalSnapshot_ = wn_->completionForTesting();
        if (allSucceeded_) {
            require(finalSnapshot_.ackAttempted && finalSnapshot_.acknowledged &&
                        !finalSnapshot_.failed,
                    "the final all-success generation was not acknowledged exactly once");
            require(wn_->frozenForTesting() == nullptr,
                    "the final generation stayed published after the aggregate ack");
        } else {
            // A failed generation is never acknowledged and never retried;
            // the frozen generation is retained for explicit failure handling.
            require(finalSnapshot_.failed && !finalSnapshot_.ackAttempted,
                    "a failed final generation was acknowledged");
            require(wn_->frozenForTesting() != nullptr,
                    "a failed final generation lost its frozen table");
        }
        finalClosed_ = false;
        finalReported_ = false;
        logEvent("ack-finished");
    }
    CooperativeNodeRefs cooperativeNodes() {
        return CooperativeNodeRefs(*cnA_, *cnB_);
    }
    void destroyCooperativeNodesBeforeWorkingNodes() {
        require(threadsJoined_,
                "the CooperativeNodes were destroyed before the read threads joined");
        preDestroyCnAAccepted_ = cnA_->accepted();
        preDestroyCnACompleted_ = cnA_->completed();
        preDestroyCnAFailed_ = cnA_->failed();
        preDestroyCnBAccepted_ = cnB_->accepted();
        preDestroyCnBCompleted_ = cnB_->completed();
        preDestroyCnBFailed_ = cnB_->failed();
        finalCompletion_ = wn_->completionForTesting();
        cnA_.reset();
        cnB_.reset();
        logEvent("cn-destroyed");
        // The driver's worker context must not outlive its WorkingNode.
        writerCtx_.reset();
        wn_.reset();
        logEvent("wn-destroyed");
        destroyed_ = true;
    }

    // --- simple teardown for the non-shutdown cases ---------------------------

    void stopAndJoinCooperativeNodes() {
        cnA_->stop();
        cnB_->stop();
        cnA_->join();
        cnB_->join();
    }

    // --- accessors for the case assertions ------------------------------------

    const chat::ShardMap& map() const { return map_; }
    chat::WorkingNode& workingNode() { return *wn_; }
    chat::CooperativeNode& cnA() { return *cnA_; }
    chat::CooperativeNode& cnB() { return *cnB_; }
    chat::CooperativeNode::ProducerEndpoint& endpointA() { return endpointA_; }
    chat::CooperativeNode::ProducerEndpoint& endpointB() { return endpointB_; }
    chat::WorkingNode::WorkerContext& writerContext() { return *writerCtx_; }
    const chat::DrainResult& lastDrainA() const {
        require(lastDrainA_.has_value(), "no CN 5 drain recorded");
        return *lastDrainA_;
    }
    const chat::DrainResult& lastDrainB() const {
        require(lastDrainB_.has_value(), "no CN 2 drain recorded");
        return *lastDrainB_;
    }
    // Driver-thread provenance probe of the published active table; the call
    // sites have no concurrent writers.
    std::optional<chat::Value> activeValue(chat::Key key) const {
        return wn_->activeForTesting()->tree().lookupValue(static_cast<std::uint64_t>(key));
    }
    std::uint64_t readerFailures() const { return readerFailures_.load(std::memory_order_acquire); }
    std::uint64_t readerProbes() const { return readerProbes_.load(std::memory_order_acquire); }
    const std::vector<std::string>& shutdownLog() const { return shutdownLog_; }
    const chat::CooperativeCompletionSnapshot& finalSnapshot() const { return finalSnapshot_; }
    const chat::CooperativeCompletionSnapshot& completionAtDestroy() const {
        return finalCompletion_;
    }
    std::uint64_t preDestroyCnAAccepted() const { return preDestroyCnAAccepted_; }
    std::uint64_t preDestroyCnACompleted() const { return preDestroyCnACompleted_; }
    std::uint64_t preDestroyCnAFailed() const { return preDestroyCnAFailed_; }
    std::uint64_t preDestroyCnBAccepted() const { return preDestroyCnBAccepted_; }
    std::uint64_t preDestroyCnBCompleted() const { return preDestroyCnBCompleted_; }
    std::uint64_t preDestroyCnBFailed() const { return preDestroyCnBFailed_; }

private:
    void produceInto(chat::CooperativeNode::ProducerEndpoint& endpoint,
                     const std::vector<chat::InstallTask>& prototypes) {
        while (!producerGate_.load(std::memory_order_acquire)) {
            _mm_pause();
        }
        for (const chat::InstallTask& prototype : prototypes) {
            chat::InstallTask task = prototype;  // a full-ring rejection keeps the task
            chat::EnqueueResult outcome;
            do {
                outcome = endpoint.enqueueInstall(std::move(task));
            } while (outcome == chat::EnqueueResult::RejectedQueueFull);
            if (outcome != chat::EnqueueResult::Accepted) {
                producerRejected_.fetch_add(1, std::memory_order_acq_rel);
                return;
            }
        }
    }

    void readerMain(std::uint32_t worker, std::vector<ReaderExpectation> expectations) {
        try {
            auto ctx = wn_->bindWorker(worker);
            std::vector<bool> transitioned(expectations.size(), false);
            while (admissionOpen_.load(std::memory_order_acquire)) {
                for (std::size_t i = 0; i < expectations.size(); ++i) {
                    const std::optional<chat::Value> observed =
                        wn_->lookupDirect(expectations[i].key, ctx);
                    const std::optional<chat::Value> allowed =
                        transitioned[i] ? expectations[i].after : expectations[i].before;
                    if (observed != allowed && observed != expectations[i].after) {
                        readerFailures_.fetch_add(1, std::memory_order_acq_rel);
                        return;  // an illegal value for this key at this moment
                    }
                    if (observed == expectations[i].after) {
                        transitioned[i] = true;  // one-way: `before` is illegal from now on
                    }
                    readerProbes_.fetch_add(1, std::memory_order_relaxed);
                }
                _mm_pause();
            }
        } catch (...) {
            readerFailures_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    void logEvent(const char* event) { shutdownLog_.push_back(event); }

    // Declaration order fixes the backstop destruction order: map last, the
    // WorkingNode before it, and the CooperativeNodes before the WorkingNode.
    const chat::ShardMap map_;
    std::unique_ptr<chat::WorkingNode> wn_;
    std::unique_ptr<chat::CooperativeNode> cnA_;  // CN 5, shard 0
    std::unique_ptr<chat::CooperativeNode> cnB_;  // CN 2, shard 1
    chat::CooperativeNode::ProducerEndpoint endpointA_;
    chat::CooperativeNode::ProducerEndpoint endpointB_;
    std::optional<chat::WorkingNode::WorkerContext> writerCtx_;
    const std::uint32_t readerCount_;

    bool registryConfigured_ = false;
    bool started_ = false;
    std::atomic<bool> admissionOpen_{false};
    bool admissionClosed_ = false;

    // Generation tracking (driver thread only).
    chat::GenerationId finalGeneration_ = 0;
    bool finalFrozenPending_ = false;
    bool finalOpen_ = false;
    bool finalClosed_ = false;
    bool finalReported_ = false;
    bool allSucceeded_ = false;
    std::optional<chat::DrainResult> lastDrainA_;
    std::optional<chat::DrainResult> lastDrainB_;
    chat::CooperativeCompletionSnapshot finalSnapshot_{};
    chat::CooperativeCompletionSnapshot finalCompletion_{};

    // Handoff producers (one per CN per generation).
    std::vector<std::thread> producerThreads_;
    std::atomic<bool> producerGate_{false};
    std::atomic<std::uint32_t> producerRejected_{0};
    bool producersActive_ = false;
    chat::GenerationId producersJoinedForGeneration_ = 0;

    // Continuous readers.
    std::vector<std::thread> readerThreads_;
    std::atomic<std::uint64_t> readerFailures_{0};
    std::atomic<std::uint64_t> readerProbes_{0};
    bool threadsJoined_ = false;

    // Shutdown evidence.
    std::vector<std::string> shutdownLog_;
    std::uint64_t preDestroyCnAAccepted_ = 0;
    std::uint64_t preDestroyCnACompleted_ = 0;
    std::uint64_t preDestroyCnAFailed_ = 0;
    std::uint64_t preDestroyCnBAccepted_ = 0;
    std::uint64_t preDestroyCnBCompleted_ = 0;
    std::uint64_t preDestroyCnBFailed_ = 0;
    bool destroyed_ = false;
};

}  // namespace

// ---------------------------------------------------------------------------
// Task 7E-5 integrated cases.
// ---------------------------------------------------------------------------

namespace {

constexpr std::array<chat::CooperativeNodeId, 2> kRequiredCns{kCnA, kCnB};

// The brief's Step-1 loop: two full generations over one persistent service
// set, stable identities, multi-CN ack gating, late/duplicate isolation and
// Base retention.
void testIntegratedTwoGenerationMultiCnHandoff() {
    IntegratedFramework framework;
    framework.configureEveryWorkingNodeRegistry();
    framework.startEachCooperativeNodeOnce();
    const IntegratedFramework::IdentitySnapshot startupIdentity =
        framework.captureStableAddressesAndThreadIds();
    require(startupIdentity.consumerA != std::thread::id() &&
                startupIdentity.consumerB != std::thread::id(),
            "start did not establish the consumer thread identities");

    constexpr chat::Value kV1a = 0xA000000000000101ull;
    constexpr chat::Value kV1b = 0xA000000000000102ull;
    constexpr chat::Value kVup1 = 0xA000000000000103ull;
    constexpr chat::Value kVup2 = 0xA000000000000203ull;
    constexpr chat::Value kV2a = 0xA000000000000121ull;
    constexpr chat::Value kV3a = 0xA000000000000231ull;
    constexpr chat::Value kV4a = 0xA000000000000241ull;
    constexpr chat::Value kV5a = 0xA000000000000251ull;
    constexpr chat::Value kV6a = 0xA000000000000261ull;

    const chat::Key k1a = keyFor(1, 11);   // shard 0, anchor {1, 0}
    const chat::Key k1b = keyFor(1, 12);
    const chat::Key kUp = keyFor(1, 13);   // rewritten by generation 2
    const chat::Key k2a = keyFor(33, 21);  // shard 1, anchor {33, 0}
    const chat::Key k3a = keyFor(1, 31);
    const chat::Key k4a = keyFor(33, 41);
    const chat::Key k5a = keyFor(1, 51);
    const chat::Key k6a = keyFor(33, 61);

    const GenerationWork work1 = makeGenerationWork(framework.map(), 1,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0},
          {{keyBits(1, 11), kV1a}, {keyBits(1, 12), kV1b}, {keyBits(1, 13), kVup1}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0},
          {{keyBits(33, 21), kV2a}}}});
    const GenerationWork work2 = makeGenerationWork(framework.map(), 2,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0},
          {{keyBits(1, 13), kVup2}, {keyBits(1, 31), kV3a}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0},
          {{keyBits(33, 41), kV4a}}}});

    std::optional<chat::DrainResult> savedReportA1;
    for (chat::GenerationId generation : {work1.generation, work2.generation}) {
        const auto before = framework.captureStableAddressesAndThreadIds();
        const GenerationWork& work = generation == work1.generation ? work1 : work2;
        framework.writeActiveContent(work);
        framework.freezeRequiredCnSet(generation, kRequiredCns);
        if (generation == work2.generation) {
            // Base retains the generation 1 data while generation 2 is in
            // flight, and the frozen generation shadows Base for the
            // rewritten key (the new active table holds neither key, so the
            // probes attribute the source directly).
            require(!framework.activeValue(k1a).has_value(),
                    "stale generation 1 content lingered in the active table");
            require(framework.workingNode().lookupDirect(k1a, framework.writerContext()) ==
                        std::optional<chat::Value>{kV1a},
                    "Base lost generation 1 content during generation 2");
            require(!framework.activeValue(kUp).has_value(),
                    "the rewritten key lingered in the active table");
            require(framework.workingNode().lookupDirect(kUp, framework.writerContext()) ==
                        std::optional<chat::Value>{kVup2},
                    "frozen did not shadow Base for the rewritten key");
        }
        framework.openAllRequired(work);
        if (generation == work1.generation) {
            // The first generation opens only after every required service is
            // ready; producer/read admission opens after it (startup order).
            framework.openProducerAndReadAdmission();
        }
        framework.runAndJoinProducers(work);
        framework.closeDrainAndReportAll(generation);
        require(framework.captureStableAddressesAndThreadIds() == before,
                "CN/Base/ring/thread identity changed across generation");
        require(framework.captureStableAddressesAndThreadIds() == startupIdentity,
                "CN/Base/ring/thread identity changed since framework startup");
        if (generation == work1.generation) {
            savedReportA1 = framework.lastDrainA();
        }
    }

    // After the generation-2 ack, Base took over the rewritten key and still
    // retains the generation 1 content (frozen retired, active empty: the
    // probes can only be served from Base).
    require(framework.workingNode().frozenForTesting() == nullptr &&
                !framework.activeValue(kUp).has_value(),
            "the handoff provenance is not Base");
    require(framework.workingNode().lookupDirect(kUp, framework.writerContext()) ==
                std::optional<chat::Value>{kVup2},
            "Base did not take over the rewritten key");
    require(framework.cnA().lookupBase(kUp) == std::optional<chat::Value>{kVup2},
            "Base lost the rewritten key");
    require(framework.workingNode().lookupDirect(k1a, framework.writerContext()) ==
                std::optional<chat::Value>{kV1a},
            "Base lost generation 1 content after generation 2");
    require(framework.workingNode().lookupDirect(k1b, framework.writerContext()) ==
                std::optional<chat::Value>{kV1b},
            "Base lost generation 1 content after generation 2");
    require(framework.workingNode().lookupDirect(k2a, framework.writerContext()) ==
                std::optional<chat::Value>{kV2a},
            "Base lost generation 1 content after generation 2");
    require(framework.workingNode().lookupDirect(k3a, framework.writerContext()) ==
                std::optional<chat::Value>{kV3a},
            "Base lost generation 2 content");
    require(framework.workingNode().lookupDirect(k4a, framework.writerContext()) ==
                std::optional<chat::Value>{kV4a},
            "Base lost generation 2 content");

    // Generation 3 supplies a live tracker for the pollution assertions: a
    // late generation-1 report and a duplicate generation-3 report are both
    // rejected without touching generation 3's aggregation state.
    const GenerationWork work3 = makeGenerationWork(framework.map(), 3,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 51), kV5a}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 61), kV6a}}}});
    framework.writeActiveContent(work3);
    framework.freezeRequiredCnSet(work3.generation, kRequiredCns);
    framework.openAllRequired(work3);
    framework.runAndJoinProducers(work3);
    framework.closeAllRequired(work3.generation);
    const chat::DrainResult reportA3 = framework.cnA().drainGeneration(work3.generation);
    require(reportA3.status == chat::DrainStatus::Completed,
            "generation 3 first CN drain failed: " + reportA3.firstError);
    framework.workingNode().reportCooperativeCompletion(reportA3);
    require(framework.workingNode().frozenForTesting() != nullptr,
            "the first CN report of generation 3 acknowledged early");
    requireLogicError(
        [&] { framework.workingNode().reportCooperativeCompletion(*savedReportA1); },
        "a late generation-1 report polluted generation 3");
    requireLogicError(
        [&] { framework.workingNode().reportCooperativeCompletion(reportA3); },
        "a duplicate generation-3 report was accepted");
    {
        const chat::CooperativeCompletionSnapshot snapshot =
            framework.workingNode().completionForTesting();
        require(snapshot.generation == work3.generation && snapshot.requiredCount == 2 &&
                    snapshot.reportedCount == 1 && !snapshot.failed && !snapshot.ackAttempted,
                "a rejected report changed generation 3's aggregation state");
    }
    const chat::DrainResult reportB3 = framework.cnB().drainGeneration(work3.generation);
    require(reportB3.status == chat::DrainStatus::Completed,
            "generation 3 last CN drain failed: " + reportB3.firstError);
    framework.workingNode().reportCooperativeCompletion(reportB3);
    require(framework.workingNode().frozenForTesting() == nullptr,
            "the last all-success report of generation 3 did not acknowledge");
    {
        const chat::CooperativeCompletionSnapshot snapshot =
            framework.workingNode().completionForTesting();
        require(snapshot.generation == work3.generation && snapshot.reportedCount == 2 &&
                    !snapshot.failed && snapshot.ackAttempted && snapshot.acknowledged,
                "generation 3 was not acknowledged exactly once");
    }
    require(framework.workingNode().lookupDirect(k5a, framework.writerContext()) ==
                std::optional<chat::Value>{kV5a} &&
            framework.workingNode().lookupDirect(k6a, framework.writerContext()) ==
                std::optional<chat::Value>{kV6a},
            "Base lost generation 3 content");
    require(framework.captureStableAddressesAndThreadIds() == startupIdentity,
            "CN/Base/ring/thread identity changed by the pollution probes");
    framework.stopAndJoinCooperativeNodes();
}

// Race 2: a Base consumer install concurrent with lookupBase/lookupDirect.
// Every probe of an installing key returns either the old or the new value —
// never a miss, never a torn/foreign value, and never old again after new.
void testIntegratedBaseInstallReadRaceOldOrNew() {
    constexpr std::uint64_t kRaceKeys = 2000;
    const auto raceKey = [](std::uint64_t i) { return keyBits(1, 1000 + i); };
    const auto oldValue = [](std::uint64_t i) { return 0x1111000000000000ull + i; };
    const auto newValue = [](std::uint64_t i) { return 0x2222000000000000ull + i; };

    IntegratedFramework framework(1);
    HoldLatch latch;
    latch.holdGeneration = 2;  // park only generation-2 tasks; armed once, before start
    framework.cnA().setInstallHookForTesting(&holdHook, &latch);
    framework.configureEveryWorkingNodeRegistry();
    framework.startEachCooperativeNodeOnce();

    std::vector<chat::MaterializedEntry> oldEntries;
    std::vector<chat::MaterializedEntry> newEntries;
    oldEntries.reserve(kRaceKeys);
    newEntries.reserve(kRaceKeys);
    for (std::uint64_t i = 0; i < kRaceKeys; ++i) {
        oldEntries.push_back({raceKey(i), oldValue(i)});
        newEntries.push_back({raceKey(i), newValue(i)});
    }
    const GenerationWork work1 = makeGenerationWork(framework.map(), 1,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, oldEntries},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 7), 0xD1ull}}}});
    const GenerationWork work2 = makeGenerationWork(framework.map(), 2,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, newEntries},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 8), 0xD2ull}}}});

    framework.writeActiveContent(work1);
    framework.freezeRequiredCnSet(1, kRequiredCns);
    framework.openAllRequired(work1);
    framework.openProducerAndReadAdmission();
    framework.runAndJoinProducers(work1);
    framework.closeDrainAndReportAll(1);
    // Base now holds the old values for every race key.

    framework.writeActiveContent(work2);
    framework.freezeRequiredCnSet(2, kRequiredCns);
    framework.openAllRequired(work2);
    framework.runAndJoinProducers(work2);
    // The CN 5 consumer popped the one generation-2 task and parks BEFORE the
    // install commits (the deterministic hold point).
    spinUntil([&] { return latch.entered.load(std::memory_order_acquire) == 1; },
              "the CN consumer hold point");
    LatchRelease latchGuard{latch};

    // While the install is held: pop is not install. Base serves ONLY the old
    // values; the direct read serves the frozen (new) value.
    for (std::uint64_t i = 0; i < kRaceKeys; ++i) {
        const chat::Key key = static_cast<chat::Key>(raceKey(i));
        require(framework.cnA().lookupBase(key) == std::optional<chat::Value>{oldValue(i)},
                "a popped-but-uninstalled task changed Base");
        require(framework.workingNode().lookupDirect(key, framework.writerContext()) ==
                    std::optional<chat::Value>{newValue(i)},
                "the frozen value was not served while the install was held");
    }

    // The concurrent window: the reader sweeps every key through BOTH seams
    // while the consumer merges; each key moves old -> new at most once.
    std::atomic<std::uint64_t> readerFailures{0};
    std::atomic<bool> readerDone{false};
    std::thread reader([&] {
        try {
            auto ctx = framework.workingNode().bindWorker(1);
            std::vector<bool> seenNew(kRaceKeys, false);
            std::size_t remaining = kRaceKeys;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (remaining > 0) {
                for (std::size_t i = 0; i < kRaceKeys; ++i) {
                    const chat::Key key = static_cast<chat::Key>(raceKey(i));
                    const std::optional<chat::Value> base = framework.cnA().lookupBase(key);
                    const std::optional<chat::Value> direct =
                        framework.workingNode().lookupDirect(key, ctx);
                    if (direct != std::optional<chat::Value>{newValue(i)}) {
                        readerFailures.fetch_add(1, std::memory_order_acq_rel);
                        return;  // the frozen layer must serve the new value throughout
                    }
                    if (!base.has_value()) {
                        readerFailures.fetch_add(1, std::memory_order_acq_rel);
                        return;  // Base never loses the key
                    }
                    if (seenNew[i]) {
                        if (*base != newValue(i)) {
                            readerFailures.fetch_add(1, std::memory_order_acq_rel);
                            return;  // a committed value reverted to the old one
                        }
                    } else if (*base == newValue(i)) {
                        seenNew[i] = true;
                        --remaining;
                    } else if (*base != oldValue(i)) {
                        readerFailures.fetch_add(1, std::memory_order_acq_rel);
                        return;  // neither old nor new: a torn/foreign value
                    }
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    readerFailures.fetch_add(1, std::memory_order_acq_rel);
                    return;  // the install never completed
                }
                _mm_pause();
            }
            readerDone.store(true, std::memory_order_release);
        } catch (...) {
            readerFailures.fetch_add(1, std::memory_order_acq_rel);
        }
    });
    latch.released.store(true, std::memory_order_release);
    reader.join();
    require(readerDone.load(std::memory_order_acquire) &&
                readerFailures.load(std::memory_order_acquire) == 0,
            "the Base install/read race produced an illegal value");
    framework.closeDrainAndReportAll(2);

    // After the ack the frozen generation is retired and the new active table
    // never held these keys: Base serves the new values.
    require(framework.workingNode().frozenForTesting() == nullptr,
            "the race generation stayed published");
    for (std::uint64_t i = 0; i < kRaceKeys; i += 97) {
        const chat::Key key = static_cast<chat::Key>(raceKey(i));
        require(!framework.activeValue(key).has_value(),
                "a race key leaked into the new active table");
        require(framework.workingNode().lookupDirect(key, framework.writerContext()) ==
                    std::optional<chat::Value>{newValue(i)},
                "Base did not take over the new value");
        require(framework.cnA().lookupBase(key) == std::optional<chat::Value>{newValue(i)},
                "Base lost the new value after the drain");
    }
    framework.closeWriteRotationGenerationReadAdmission();
    framework.joinWorkingNodeProducerHandoffAndReadThreads();
    framework.stopAndJoinCooperativeNodes();
}

// Race 3: the same key travels active -> frozen -> Base with a unique value
// per layer; a continuous reader only ever observes the recency-appropriate
// value (probe-based; no counters).
void testIntegratedActiveFrozenBaseHandoff() {
    IntegratedFramework framework(1);
    framework.configureEveryWorkingNodeRegistry();
    framework.startEachCooperativeNodeOnce();

    constexpr chat::Value kVBase = 0xB100000000000001ull;
    constexpr chat::Value kVFrozen = 0xB100000000000002ull;
    constexpr chat::Value kVActive = 0xB100000000000003ull;
    constexpr chat::Value kF1 = 0xB100000000000011ull;
    constexpr chat::Value kF2 = 0xB100000000000012ull;
    constexpr chat::Value kF3 = 0xB100000000000013ull;
    const chat::Key kHand = keyFor(1, 71);   // the handoff key (shard 0)
    const chat::Key kFill = keyFor(33, 72);  // the CN 2 filler key (shard 1)

    const GenerationWork work1 = makeGenerationWork(framework.map(), 1,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 71), kVBase}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 72), kF1}}}});
    const GenerationWork work2 = makeGenerationWork(framework.map(), 2,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 71), kVFrozen}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 72), kF2}}}});
    const GenerationWork work3 = makeGenerationWork(framework.map(), 3,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 71), kVActive}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 72), kF3}}}});

    // Generation 1: the Base layer value.
    framework.writeActiveContent(work1);
    framework.freezeRequiredCnSet(1, kRequiredCns);
    framework.openAllRequired(work1);
    framework.openProducerAndReadAdmission();
    framework.runAndJoinProducers(work1);
    framework.closeDrainAndReportAll(1);

    // Generation 2's frozen layer, then the active layer on top of it: the
    // key now carries a unique value per layer (Base kVBase, frozen kVFrozen,
    // active kVActive).
    framework.writeActiveContent(work2);
    framework.freezeRequiredCnSet(2, kRequiredCns);
    framework.writeActiveContent(work3);  // the new active: kVActive / kF3
    framework.spawnReaders({{kHand, kVActive, kVActive}, {kFill, kF3, kF3}});
    framework.openAllRequired(work2);
    framework.runAndJoinProducers(work2);
    framework.closeDrainAndReportAll(2);  // frozen -> Base: kVBase displaced by kVFrozen
    require(framework.workingNode().lookupDirect(kHand, framework.writerContext()) ==
                std::optional<chat::Value>{kVActive},
            "the active value did not survive the frozen handoff");
    require(framework.cnA().lookupBase(kHand) == std::optional<chat::Value>{kVFrozen},
            "Base did not take over the frozen value");

    // Generation 3: the active value's own active -> frozen -> Base travel,
    // with the reader running continuously across the rotation, the reports
    // and the aggregate ack.
    framework.freezeRequiredCnSet(3, kRequiredCns);
    require(!framework.activeValue(kHand).has_value(),
            "the handoff key lingered in the new active table");
    framework.openAllRequired(work3);
    framework.runAndJoinProducers(work3);
    framework.closeDrainAndReportAll(3);
    framework.closeWriteRotationGenerationReadAdmission();
    framework.joinWorkingNodeProducerHandoffAndReadThreads();
    require(framework.readerFailures() == 0,
            "the handoff reader observed a non-recency value");
    require(framework.readerProbes() > 0, "the handoff reader never probed");
    // Provenance: neither WorkingNode table holds the key; Base serves it.
    require(framework.workingNode().frozenForTesting() == nullptr &&
                !framework.activeValue(kHand).has_value(),
            "the handoff provenance is not Base");
    require(framework.workingNode().lookupDirect(kHand, framework.writerContext()) ==
                std::optional<chat::Value>{kVActive},
            "Base did not serve the handoff value");
    require(framework.cnA().lookupBase(kHand) == std::optional<chat::Value>{kVActive},
            "Base lost the handoff value");
    require(framework.workingNode().lookupDirect(kFill, framework.writerContext()) ==
                std::optional<chat::Value>{kF3} &&
            framework.cnB().lookupBase(kFill) == std::optional<chat::Value>{kF3},
            "the filler key did not complete its own handoff");
    framework.stopAndJoinCooperativeNodes();
}

// Race 4: rotation, required-set freeze, handoff producers, multi-CN reports
// and the aggregate ack all run concurrently with continuous reader pins.
void testIntegratedLifecycleRacesReaderPins() {
    IntegratedFramework framework(2);
    framework.configureEveryWorkingNodeRegistry();
    framework.startEachCooperativeNodeOnce();

    constexpr chat::Value kVa = 0xE10000000000000Aull;
    constexpr chat::Value kVb = 0xE10000000000000Bull;
    constexpr chat::Value kVc = 0xE10000000000000Cull;
    constexpr chat::Value kVd = 0xE10000000000000Dull;
    const chat::Key kA = keyFor(1, 11);
    const chat::Key kB = keyFor(33, 21);
    const chat::Key kC = keyFor(1, 31);   // published mid-race: nullopt -> kVc
    const chat::Key kD = keyFor(33, 41);
    const chat::Key kMiss = keyFor(3, 99);

    const GenerationWork work1 = makeGenerationWork(framework.map(), 1,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 11), kVa}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 21), kVb}}}});
    const GenerationWork work2 = makeGenerationWork(framework.map(), 2,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 31), kVc}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 41), kVd}}}});

    framework.writeActiveContent(work1);
    framework.freezeRequiredCnSet(1, kRequiredCns);
    framework.openAllRequired(work1);
    framework.openProducerAndReadAdmission();
    framework.runAndJoinProducers(work1);
    framework.closeDrainAndReportAll(1);

    framework.spawnReaders({{kA, kVa, kVa},
                            {kB, kVb, kVb},
                            {kMiss, std::nullopt, std::nullopt},
                            {kC, std::nullopt, kVc}});
    spinBriefly();
    // Every lifecycle step below races the reader pins.
    framework.writeActiveContent(work2);
    framework.freezeRequiredCnSet(2, kRequiredCns);
    framework.openAllRequired(work2);
    framework.runAndJoinProducers(work2);
    framework.closeDrainAndReportAll(2);
    framework.closeWriteRotationGenerationReadAdmission();
    framework.joinWorkingNodeProducerHandoffAndReadThreads();
    require(framework.readerFailures() == 0,
            "a reader observed an illegal value while the lifecycle raced its pins");
    require(framework.readerProbes() > 0, "the racing readers never probed");
    require(framework.workingNode().lookupDirect(kC, framework.writerContext()) ==
                std::optional<chat::Value>{kVc} &&
            framework.workingNode().lookupDirect(kD, framework.writerContext()) ==
                std::optional<chat::Value>{kVd},
            "Base did not take over the raced generation's content");
    require(framework.workingNode().lookupDirect(kA, framework.writerContext()) ==
                std::optional<chat::Value>{kVa} &&
            framework.workingNode().lookupDirect(kB, framework.writerContext()) ==
                std::optional<chat::Value>{kVb},
            "the raced generation disturbed the retained Base content");
    framework.stopAndJoinCooperativeNodes();
}

// Race 7: a failed generation is never acknowledged; the next generation's
// bookkeeping is independent. The failed generation is retired only through
// explicit driver-level failure handling (the public seam), never by the
// aggregate and never by a retry.
void testIntegratedFailedGenerationNeverAcked() {
    IntegratedFramework framework;
    framework.configureEveryWorkingNodeRegistry();
    framework.startEachCooperativeNodeOnce();

    constexpr chat::Value kVa = 0x710000000000000Aull;
    constexpr chat::Value kVb = 0x710000000000000Bull;
    constexpr chat::Value kVc = 0x710000000000000Cull;
    constexpr chat::Value kVd = 0x710000000000000Dull;
    constexpr chat::Value kVe = 0x710000000000000Eull;
    const chat::Key kA = keyFor(1, 11);
    const chat::Key kB = keyFor(33, 21);
    const chat::Key kC = keyForAnchor(33, 1, 22);  // the Stable that never arrives
    const chat::Key kD = keyFor(1, 31);
    const chat::Key kE = keyFor(33, 41);

    // CN 2 expects TWO Stables for generation 1; only the first ever arrives.
    const GenerationWork work1 = makeGenerationWork(framework.map(), 1,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 11), kVa}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 21), kVb}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 1}, {{keyBitsAnchor(33, 1, 22), kVc}}}});
    const GenerationWork work2 = makeGenerationWork(framework.map(), 2,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 31), kVd}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 41), kVe}}}});

    framework.writeActiveContent(work1);
    framework.freezeRequiredCnSet(1, kRequiredCns);
    framework.openAllRequired(work1);
    framework.openProducerAndReadAdmission();
    const std::vector<chat::InstallTask> arrivedB(work1.tasksB.begin(),
                                                  work1.tasksB.begin() + 1);
    framework.runProducers(work1.tasksA, arrivedB);
    framework.joinProducers();
    framework.closeAllRequired(1);
    const chat::DrainResult reportA = framework.cnA().drainGeneration(1);
    require(reportA.status == chat::DrainStatus::Completed,
            "the failed-generation first CN drain failed: " + reportA.firstError);
    framework.workingNode().reportCooperativeCompletion(reportA);
    require(framework.workingNode().frozenForTesting() != nullptr,
            "the first CN report acknowledged early");
    const chat::DrainResult reportB = framework.cnB().drainGeneration(1);
    require(reportB.status == chat::DrainStatus::Failed,
            "the missing Stable did not fail the generation");
    require(reportB.stablesExpected == 2 && reportB.stablesCompleted == 1,
            "the failed generation's stable accounting mismatch");
    framework.workingNode().reportCooperativeCompletion(reportB);
    require(framework.workingNode().frozenForTesting() != nullptr,
            "a failed generation retired the frozen generation");
    {
        const chat::CooperativeCompletionSnapshot snapshot =
            framework.workingNode().completionForTesting();
        require(snapshot.generation == 1 && snapshot.requiredCount == 2 &&
                    snapshot.reportedCount == 2 && snapshot.failed &&
                    !snapshot.ackAttempted && !snapshot.acknowledged,
                "a failed generation attempted an acknowledgement");
    }
    // Explicit driver-level failure handling (never an aggregate retry).
    require(framework.workingNode().acknowledgeFrozen(1),
            "explicit failure-handling acknowledgement failed");
    require(framework.workingNode().frozenForTesting() == nullptr,
            "the explicit acknowledgement did not retire the failed generation");
    // Partial state stays inspectable: the arrived Stables are installed, the
    // missing Stable's content is absent, nothing is bricked.
    require(framework.cnA().lookupBase(kA) == std::optional<chat::Value>{kVa},
            "the failed generation lost an installed Stable");
    require(framework.cnB().lookupBase(kB) == std::optional<chat::Value>{kVb},
            "the failed CN lost its arrived Stable");
    require(framework.cnB().lookupBase(kC) == std::nullopt,
            "the missing Stable's content leaked into Base");

    // The next generation's bookkeeping is independent and acks exactly once.
    framework.writeActiveContent(work2);
    framework.freezeRequiredCnSet(2, kRequiredCns);
    framework.openAllRequired(work2);
    framework.runAndJoinProducers(work2);
    framework.closeDrainAndReportAll(2);
    require(framework.lastDrainB().accepted == work2.tasksB.size() &&
                framework.lastDrainB().completed == work2.tasksB.size() &&
                framework.lastDrainB().failed == 0 &&
                framework.lastDrainB().stablesExpected == work2.tasksB.size(),
            "generation 2 inherited the failed generation's bookkeeping");
    require(framework.workingNode().lookupDirect(kD, framework.writerContext()) ==
                std::optional<chat::Value>{kVd} &&
            framework.workingNode().lookupDirect(kE, framework.writerContext()) ==
                std::optional<chat::Value>{kVe},
            "Base lost generation 2 content");
    require(framework.workingNode().lookupDirect(kA, framework.writerContext()) ==
                std::optional<chat::Value>{kVa} &&
            framework.workingNode().lookupDirect(kB, framework.writerContext()) ==
                std::optional<chat::Value>{kVb},
            "Base lost the failed generation's installed content");
    require(framework.workingNode().lookupDirect(kC, framework.writerContext()) == std::nullopt,
            "the missing Stable became readable after the next generation");
    framework.stopAndJoinCooperativeNodes();
}

// Step 3: framework shutdown with a final generation still in flight. The
// shutdown body is the brief's exact sequence.
void testFrameworkShutdownWithFinalGeneration() {
    IntegratedFramework framework(2);
    framework.configureEveryWorkingNodeRegistry();
    framework.startEachCooperativeNodeOnce();

    constexpr chat::Value kV1 = 0x9100000000000001ull;
    constexpr chat::Value kV2 = 0x9100000000000002ull;
    constexpr chat::Value kV3 = 0x9100000000000003ull;
    constexpr chat::Value kV4 = 0x9100000000000004ull;
    const chat::Key k1 = keyFor(1, 11);
    const chat::Key k2 = keyFor(33, 21);
    const chat::Key k3 = keyFor(1, 31);
    const chat::Key k4 = keyFor(33, 41);

    const GenerationWork work1 = makeGenerationWork(framework.map(), 1,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 11), kV1}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 21), kV2}}}});
    const GenerationWork work2 = makeGenerationWork(framework.map(), 2,
        {{chat::ShardId(0), chat::ArtAnchor{1, 0}, {{keyBits(1, 31), kV3}}},
         {chat::ShardId(1), chat::ArtAnchor{33, 0}, {{keyBits(33, 41), kV4}}}});

    framework.writeActiveContent(work1);
    framework.freezeRequiredCnSet(1, kRequiredCns);
    framework.openAllRequired(work1);
    framework.openProducerAndReadAdmission();
    framework.runAndJoinProducers(work1);
    framework.closeDrainAndReportAll(1);

    // Generation 2 is in flight at shutdown: written, frozen, opened, its
    // handoff producers released but not joined. The readers span the whole
    // in-flight window; every expectation is constant for that window.
    framework.writeActiveContent(work2);
    framework.freezeRequiredCnSet(2, kRequiredCns);
    framework.openAllRequired(work2);
    framework.runProducers(work2);
    framework.spawnReaders({{k1, kV1, kV1},
                            {k2, kV2, kV2},
                            {k3, kV3, kV3},
                            {k4, kV4, kV4}});
    spinBriefly();

    framework.closeWriteRotationGenerationReadAdmission();
    framework.joinWorkingNodeProducerHandoffAndReadThreads();
    if (framework.hasFinalOpenGeneration()) {
        framework.closeFinalGenerationAfterProducerJoin();
        framework.drainRequiredCnsAndReport();
        framework.finishAggregateAckOnlyOnAllSuccess();
    }
    for (auto& cn : framework.cooperativeNodes()) cn.stop();
    for (auto& cn : framework.cooperativeNodes()) cn.join();
    framework.destroyCooperativeNodesBeforeWorkingNodes();

    const std::vector<std::string> expectedLog{
        "admission-closed", "threads-joined", "final-generation-closed",
        "drain-reported", "ack-finished", "cn-destroyed", "wn-destroyed"};
    require(framework.shutdownLog() == expectedLog,
            "the shutdown order was not the exact framework sequence");
    require(framework.readerFailures() == 0 && framework.readerProbes() > 0,
            "the shutdown-window readers observed an illegal value");
    // The final generation really drained at shutdown and was acknowledged
    // exactly once; no required report was skipped or fabricated.
    require(framework.finalSnapshot().generation == 2 &&
                framework.finalSnapshot().requiredCount == 2 &&
                framework.finalSnapshot().reportedCount == 2 &&
                framework.finalSnapshot().ackAttempted &&
                framework.finalSnapshot().acknowledged &&
                !framework.finalSnapshot().failed,
            "the final generation was not acknowledged exactly once at shutdown");
    require(framework.preDestroyCnAAccepted() == work1.tasksA.size() + work2.tasksA.size() &&
                framework.preDestroyCnACompleted() == work1.tasksA.size() + work2.tasksA.size() &&
                framework.preDestroyCnAFailed() == 0,
            "the first CN's lifetime counters lost final-generation work");
    require(framework.preDestroyCnBAccepted() == work1.tasksB.size() + work2.tasksB.size() &&
                framework.preDestroyCnBCompleted() == work1.tasksB.size() + work2.tasksB.size() &&
                framework.preDestroyCnBFailed() == 0,
            "the second CN's lifetime counters lost final-generation work");
    require(framework.completionAtDestroy().generation == 2 &&
                framework.completionAtDestroy().acknowledged,
            "the WorkingNode was destroyed with an unacknowledged generation");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string only;
        if (argc == 3 && std::string(argv[1]) == "--only") {
            only = argv[2];
        } else if (argc != 1) {
            std::cerr << "usage: direct_read_test [--only SUBSTRING]\n";
            return 2;
        }
        std::size_t matched = 0;
        auto run = [&](const char* name, void (*test)()) {
            if (only.empty() || std::string(name).find(only) != std::string::npos) {
                ++matched;
                test();
                std::cout << "[PASS] " << name << '\n';
            }
        };
        run("unconfigured registry rejects before any probe",
            &testUnconfiguredRegistryRejectsBeforeAnyProbe);
        run("registry validation fails closed", &testRegistryValidationFailsClosed);
        run("registry publication concurrent readers",
            &testRegistryPublicationConcurrentReaders);
        run("direct read recency and full values", &testDirectReadRecencyAndFullValues);
        run("direct read batch", &testDirectReadBatch);
        run("integrated two-generation multi-CN handoff keeps stable identities",
            &testIntegratedTwoGenerationMultiCnHandoff);
        run("integrated base install and reads race old-or-new",
            &testIntegratedBaseInstallReadRaceOldOrNew);
        run("integrated active frozen base handoff serves recency value only",
            &testIntegratedActiveFrozenBaseHandoff);
        run("integrated lifecycle steps race reader pins",
            &testIntegratedLifecycleRacesReaderPins);
        run("integrated failed generation is never acknowledged",
            &testIntegratedFailedGenerationNeverAcked);
        run("framework shutdown drains the final generation in order",
            &testFrameworkShutdownWithFinalGeneration);

        // Fail closed: a non-empty --only filter that matches zero cases is a
        // usage error, not a green run.
        if (!only.empty() && matched == 0) {
            std::cerr << "[FAIL] no test case matches --only '" << only << "'\n";
            return 2;
        }

        const auto counts = chat::CacheTable::lifetimeCountsForTesting();
        require(counts.tablesConstructed == counts.tablesDestroyed,
                "cache tables were not destroyed exactly once");
        require(counts.ownedAllocated == counts.ownedReleased,
                "direct-node tables were not released exactly once");
        std::cout << "[PASS] lifetime accounting" << '\n';
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return 1;
    }
    return 0;
}
