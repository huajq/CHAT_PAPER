// Task 8 (变更 2): current side of the strictly paired workload driver.
//
// Replicates the paper LOAD + sync READ over the production components, with
// the frozen/active layering EMERGING from the real write path on both sides
// (mirroring workload.cpp's capacity-triggered inline flush) rather than being
// fabricated by a putRange helper:
//   LOAD  : warm 80 M direct-install Base (mirrors old func0_rtree
//           warm_insert into base_table_) + timed 20 M insert through the new
//           write-path collaborative flush (put -> OutOfSpace -> rotate ->
//           collaborative serialize -> enqueue to the persistent CN consumers
//           -> drain + acknowledge). finishPendingFlush() drains the tail
//           generation OUTSIDE the timed window.
//   READ  : state built EXACTLY like LOAD (warm 80 M direct + the same 20 M
//           natural insert through put(), so the threshold-driven rotation
//           produces the frozen/active tables), then sync lookupDirect
//           (active -> frozen -> Base) over the txn corpus with 16 reader
//           threads. Per-WN independent rotation vs old's global simultaneous
//           flip is the acknowledged H5 difference; only hit/miss and
//           throughput are compared, never the layer composition.
//
// The caller passes --phase load or --phase read; each invocation emits the
// per-round JSON rows for that phase. The paired checker runs load and read
// as separate commands and pairs the rows by round.

#include "chat_paired_workload_common.hpp"

#include "chat/cooperative_node.hpp"
#include "chat/delegated_reader.hpp"
#include "chat/install_task.hpp"
#include "chat/stable.hpp"
#include "chat/topology.hpp"
#include "chat/working_node.hpp"
#include "flush/flush_storage.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <immintrin.h>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace {

namespace pw = paired_workload;

struct StableSpec {
    chat::ShardId shard;
    chat::ArtAnchor anchor;
    std::vector<chat::MaterializedEntry> entries;
};

std::shared_ptr<const chat::FlushBatch> buildBatch(
    chat::GenerationId generation, const std::vector<StableSpec>& specs,
    int numaNode) {
    std::uint64_t entries = 0;
    for (const StableSpec& spec : specs) entries += spec.entries.size();
    chat::FlushBatchBuilder builder(
        chat::StablePayloadFormat::MaterializedKeyTid, generation, specs.size(),
        entries * sizeof(chat::MaterializedEntry), numaNode);
    auto* payload = reinterpret_cast<chat::MaterializedEntry*>(builder.payload().data());
    std::uint64_t cursor = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const StableSpec& spec = specs[i];
        for (const chat::MaterializedEntry& entry : spec.entries) payload[cursor++] = entry;
        builder.descriptors()[i] = chat::Stable{
            generation, spec.shard, spec.anchor,
            static_cast<std::uint32_t>(spec.entries.size()),
            (cursor - spec.entries.size()) * sizeof(chat::MaterializedEntry)};
    }
    return builder.finalize();
}

chat::InstallTask taskFor(const std::shared_ptr<const chat::FlushBatch>& batch,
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
    return task;
}

class CurrentSide {
public:
    CurrentSide(int argc, char** argv)
        : config_(pw::parseArgs(argc, argv, true)),
          corpus_(config_.smokeRecords > 0
                      ? pw::parseKeysPrefix(config_.loadInput, "INSERT",
                                            config_.smokeRecords)
                      : pw::parseKeys(config_.loadInput, "INSERT")) {
        const std::size_t corpusLimit =
            config_.smokeRecords > 0
                ? config_.smokeRecords
                : config_.measureRecords > 0
                      ? pw::kWarmRecords + config_.measureRecords
                      : pw::kTotalRecords;
        if (corpus_.size() < corpusLimit)
            throw pw::RuntimeError("load corpus has fewer than " +
                                   std::to_string(corpusLimit) + " records");
        corpus_.resize(corpusLimit);
        corpusSha_ = pw::sha256File(config_.loadInput);
        binarySha_ = pw::binarySha256();
        if (config_.phase == pw::Phase::Read)
            readPlan_.emplace(pw::makeReadPlan(config_));
        if (readPlan_) {
            readOwners_.resize(readPlan_->reads.size());
            for (std::size_t i = 0; i < readPlan_->reads.size(); ++i)
                readOwners_[i] = static_cast<std::uint8_t>(
                    map_.route(readPlan_->reads[i]).workingNode.value());
        }
        // The driver thread is a coordinator, not a workload core: run it on
        // the reserved OS cpu 96 (socket 2, physical 0) — the same core
        // CHAT_OLD/workload.cpp:784-788 reserves for its main thread — so it
        // never steals a WN writer / CN lane / reader core from the workload.
        pw::pinCurrentThread(96, "paired driver");
        buildFramework();
        if (config_.phase == pw::Phase::Load) {
            installWarmBase();
        } else {
            populateReadState();
        }
    }

    ~CurrentSide() {
        contexts_.clear();
        // Close admission and join the existing CN consumers while their
        // non-owning mailbox bindings are still valid. Only afterwards may
        // WN coroutine/slot storage be destroyed; the joined CN objects can
        // then outlive it safely because stop() is an idempotent Joined no-op.
        for (auto& cn : cns_) if (cn) cn->stop();
        for (auto& cn : cns_) if (cn) cn->join();
        delegatedReaders_ = {};
    }

    int run() {
        return config_.phase == pw::Phase::Load ? runLoad() : runRead();
    }

private:
    // ---------------------------------------------------------------------
    // framework construction
    // ---------------------------------------------------------------------

    std::size_t ownerFor(chat::CooperativeNodeId cn) const {
        for (std::size_t shard = 0; shard < map_.shardCount(); ++shard) {
            const auto& p = map_.placement(chat::ShardId(static_cast<std::uint16_t>(shard)));
            if (p.cooperativeNode == cn) return p.workingNode.value();
        }
        throw pw::RuntimeError("paper topology contains an empty CN");
    }

    void buildFramework() {
        // Both phases build the state through the SAME natural write path:
        // warm 80 M direct-install Base + the timed 20 M insert through put()
        // with a real soft limit, so the frozen/active layers emerge from the
        // threshold-driven rotation (mirroring workload.cpp's capacity-
        // triggered inline flush) instead of being fabricated. The limit
        // exactly mirrors CHAT_OLD MemTable::checkMemSize() (0.95 * 5 M),
        // not the nominal 5 M capacity; per-WN independent
        // rotation vs old's global flip is the acknowledged H5 difference.
        const std::uint64_t generationWriteLimit =
            config_.generationWriteLimit > 0
                ? config_.generationWriteLimit
                : config_.smokeRecords > 0
                      ? std::max<std::uint64_t>(1000, config_.smokeRecords / 4)
                      : 4'750'000ull;
        for (std::uint16_t id = 0; id < 2; ++id) {
            chat::WorkingNodeConfig cfg;
            cfg.node = chat::WorkingNodeId(id);
            cfg.workerCount = static_cast<std::uint32_t>(pw::kThreadsPerSocket);
            cfg.arenaBytes = config_.arenaBytes;
            cfg.prebuildBytes = config_.prebuildBytes;
            cfg.generationWriteLimit = generationWriteLimit;
            cfg.rotationThreshold = generationWriteLimit - 1;
            nodes_[id] = std::make_unique<chat::WorkingNode>(map_, cfg);
        }
        cns_.resize(map_.shardCount());
        endpoints_.resize(map_.shardCount());
        std::size_t laneOffset = 0;
        for (std::uint16_t id = 0; id < map_.shardCount(); ++id) {
            const chat::ShardPlacement& placement = map_.placement(chat::ShardId(id));
            chat::CooperativeNodeConfig cfg;
            cfg.node = placement.cooperativeNode;
            cfg.ringCapacity = config_.ringCapacity;
            cfg.baseWorkerArenaBytes = config_.baseWorkerArenaBytes;
            const std::size_t cpuBegin = laneOffset;
            const std::size_t cpuEnd = cpuBegin + placement.cooperativeThreadCount;
            if (cpuEnd > config_.cnRequestedCpus.size())
                throw pw::UsageError("--cn-cpus is shorter than the CN topology");
            cfg.consumerPhysicalCpus.assign(
                config_.cnRequestedCpus.begin() + cpuBegin,
                config_.cnRequestedCpus.begin() + cpuEnd);
            laneOffset = cpuEnd;
            const auto owner = ownerFor(chat::CooperativeNodeId(id));
            cns_[id] = std::make_unique<chat::CooperativeNode>(map_, cfg, *nodes_[owner]);
            endpoints_[id].reserve(cns_[id]->transportLaneCount());
            for (std::size_t lane = 0; lane < cns_[id]->transportLaneCount(); ++lane)
                endpoints_[id].push_back(cns_[id]->bindProducer());
        }
        if (laneOffset != config_.cnRequestedCpus.size())
            throw pw::RuntimeError("paper CN affinity does not tile the cn-cpus set");
        std::vector<const chat::CooperativeNode*> registry(cns_.size());
        for (std::size_t i = 0; i < cns_.size(); ++i) registry[i] = cns_[i].get();
        nodes_[0]->configureReadRegistry(registry);
        nodes_[1]->configureReadRegistry(registry);
        // The Direct baseline deliberately has no delegated mailbox state.
        // Delegated/Auto construct one reader per WN before the persistent CN
        // consumers start, giving 48 workers x C slots per WN without
        // creating a WN scheduler or CN read thread.
        if (config_.phase == pw::Phase::Read &&
            config_.readPath != pw::ReadPath::Direct) {
            chat::DelegatedReadConfig readConfig;
            readConfig.coroutinesPerWorker =
                static_cast<std::uint32_t>(config_.delegatedCoroutines);
            readConfig.batchCapacity =
                static_cast<std::uint32_t>(config_.delegatedBatchCapacity);
            readConfig.mode = config_.readPath == pw::ReadPath::Delegated
                                  ? chat::ReadPathMode::Delegated
                                  : chat::ReadPathMode::Auto;
            if (!config_.coroutineRuntime.empty()) {
                readConfig.runtime = config_.coroutineRuntime == "boost"
                    ? chat::CoroutineRuntime::Boost
                    : chat::CoroutineRuntime::Cpp20;
            }
            delegatedReaders_[0] = std::make_unique<chat::DelegatedReader>(*nodes_[0]);
            delegatedReaders_[1] = std::make_unique<chat::DelegatedReader>(*nodes_[1]);
            delegatedReaders_[0]->configure(readConfig, registry);
            delegatedReaders_[1]->configure(readConfig, registry);
        }
        flushEndpointAddresses_.reserve(map_.shardCount());
        for (std::size_t wn = 0; wn < 2; ++wn) {
            std::vector<chat::WorkingNode::FlushTargetConfig> targets;
            for (std::size_t shard = 0; shard < map_.shardCount(); ++shard) {
                const chat::ShardPlacement& placement =
                    map_.placement(chat::ShardId(static_cast<std::uint16_t>(shard)));
                if (placement.workingNode.value() != wn) continue;
                std::vector<const void*> endpointAddresses;
                endpointAddresses.reserve(endpoints_[shard].size());
                for (const auto& endpoint : endpoints_[shard]) {
                    endpointAddresses.push_back(static_cast<const void*>(&endpoint));
                }
                flushEndpointAddresses_.push_back(std::move(endpointAddresses));
                targets.push_back({cns_[shard].get(), flushEndpointAddresses_.back()});
            }
            nodes_[wn]->configureFlushTargets(targets);
        }
        for (auto& cn : cns_) cn->start();
        contexts_.resize(2 * pw::kThreadsPerSocket);
    }

    void installOne(chat::CooperativeNode& cn, chat::GenerationId generation,
                    const std::vector<StableSpec>& specs, int numaNode) {
        auto batch = buildBatch(generation, specs, numaNode);
        cn.openGeneration(generation, batch->stables());
        for (std::uint32_t i = 0; i < batch->stables().size(); ++i) {
            chat::InstallTask task = taskFor(batch, i, cn.node());
            auto& endpoint = endpoints_[cn.node().value()][i % endpoints_[cn.node().value()].size()];
            for (;;) {
                const chat::EnqueueResult result = endpoint.enqueueInstall(std::move(task));
                if (result == chat::EnqueueResult::Accepted) break;
                if (result != chat::EnqueueResult::RejectedQueueFull)
                    throw pw::RuntimeError("current Base enqueue rejected");
                _mm_pause();
            }
        }
        cn.closeGeneration(generation);
        const chat::DrainResult report = cn.drainGeneration(generation);
        if (report.status != chat::DrainStatus::Completed)
            throw pw::RuntimeError("current Base install failed: " + report.firstError);
    }

    // The warm 80 M direct-install Base, mirroring the Task 7E fixture. The
    // chunked direct install matches the old side's warm_insert to
    // base_table_ (both bypass the write-path flush for the untimed warm
    // load). CN generation ids start at 2000: the write-path flush opens each
    // CN once per WN rotation with the WN's frozen generation id, and the
    // first rotation's id can be as low as 1 — the two install namespaces
    // must never collide (the CN only requires each open to drain before the
    // next; ids may be reused, but disjoint offsets keep the evidence
    // unambiguous).
    void installWarmBase() {
        // The warm base covers the first min(80 M, corpus) records; the smoke
        // path shrinks the corpus below 80 M, so the band clamps to the actual
        // corpus size (a smoke corpus < 80 M installs entirely into Base).
        const std::size_t warmEnd = std::min(pw::kBaseRecords, corpus_.size());
        std::vector<chat::GenerationId> generations(cns_.size(), 2000);
        const std::size_t limit = config_.smokeRecords > 0 ? 1000 : 5'000'000;
        for (std::size_t begin = 0; begin < warmEnd; begin += limit) {
            const std::size_t end = std::min(warmEnd, begin + limit);
            std::vector<std::map<std::pair<std::uint8_t, std::uint8_t>,
                                 std::vector<chat::MaterializedEntry>>>
                grouped(cns_.size());
            for (std::size_t i = begin; i < end; ++i) {
                const std::uint64_t key = corpus_[i];
                const auto& p = map_.route(key);
                const std::pair<std::uint8_t, std::uint8_t> anchor{
                    static_cast<std::uint8_t>(key >> 56),
                    static_cast<std::uint8_t>(key >> 48)};
                grouped[p.cooperativeNode.value()][anchor].push_back(
                    {key, layerValue(pw::LogicalLayer::Base, key)});
            }
            for (std::size_t cnId = 0; cnId < grouped.size(); ++cnId) {
                if (grouped[cnId].empty()) continue;
                std::vector<StableSpec> specs;
                for (auto& [anchor, entries] : grouped[cnId]) {
                    std::sort(entries.begin(), entries.end(),
                              [](const auto& a, const auto& b) { return a.key < b.key; });
                    const std::uint64_t key = (std::uint64_t{anchor.first} << 56) |
                                              (std::uint64_t{anchor.second} << 48);
                    specs.push_back({map_.route(key).shard,
                                     {anchor.first, anchor.second}, std::move(entries)});
                }
                const int numa = map_.route(specs.front().entries.front().key).baseNumaNode;
                installOne(*cns_[cnId], generations[cnId]++, specs, numa);
            }
        }
    }

    // ---------------------------------------------------------------------
    // write-path helpers (put + collaborative flush), used by both LOAD
    // (timed) and READ-state build (untimed).
    // ---------------------------------------------------------------------

    static std::uint64_t layerValue(pw::LogicalLayer layer, std::uint64_t key) {
        return pw::mix64(key ^ (0x9e3779b97f4a7c15ull *
                                (1 + static_cast<std::uint8_t>(layer))));
    }

    // The natural write-path insert: 96 framework-lifetime WN producers bind a
    // WorkerContext each and put() the [begin, end) corpus band in 1024-key
    // chunks. The threshold-driven rotation (generationWriteLimit) fires the
    // collaborative flush, so the frozen/active layering EMERGES from the real
    // write path (mirroring workload.cpp's capacity-triggered inline flush)
    // instead of being fabricated. `layer` only selects the stored logical
    // value (hit/miss is the compared quantity, not the value). Returns the
    // elapsed seconds of the timed window (ready -> last producer finish);
    // LOAD times it, the READ-state build ignores it.
    double insertNatural(std::size_t begin, std::size_t end,
                         pw::LogicalLayer layer) {
        const std::uint64_t count = end - begin;
        if (count == 0) return 0.0;
        std::vector<std::thread> producers;
        producers.reserve(pw::kWorkerThreads);
        std::vector<std::string> errors(pw::kWorkerThreads);
        std::vector<std::uint64_t> writesCompleted(pw::kWorkerThreads, 0);
        std::atomic<std::size_t> ready{0};
        std::atomic<bool> go{false};
        for (std::size_t t = 0; t < pw::kWorkerThreads; ++t) {
            const int cpu = config_.wnRequestedCpus[t];
            producers.emplace_back([&, t, cpu] {
                const std::size_t owner = t / pw::kThreadsPerSocket;
                const std::uint32_t worker = t % pw::kThreadsPerSocket;
                // Each WN owns a routed subset of the key space.  Both WN
                // teams therefore scan the same band using their local
                // 48-thread partition; a producer submits only keys routed
                // to its WN.  Partitioning the band across all 96 threads
                // would silently write roughly half the keys to the wrong
                // WN and make direct reads miss them.
                const pw::ThreadRange range =
                    pw::rangeFor(count, pw::kThreadsPerSocket, worker);
                try {
                    pw::pinCurrentThread(cpu, "paired WN writer");
                    contexts_[t] =
                        std::make_unique<chat::WorkingNode::WorkerContext>(
                            nodes_[owner]->bindWorker(worker));
                } catch (const std::exception& error) {
                    errors[t] = error.what();
                    ready.fetch_add(1, std::memory_order_release);
                    return;
                }
                // Untimed pre-routing: filter this writer's share of the band
                // into a thread-local vector BEFORE the ready barrier, so the
                // timed loop is a pure sequential put stream with no route
                // scan, no skip branch and no remote corpus reads (the local
                // vector is first-touched by this writer on its own node).
                const std::uint64_t sliceBegin = begin + range.begin;
                const std::uint64_t sliceEnd = begin + range.end;
                std::vector<std::uint64_t> myKeys;
                myKeys.reserve((sliceEnd - sliceBegin) / 2 + 64);
                for (std::uint64_t i = sliceBegin; i < sliceEnd; ++i) {
                    if (map_.route(corpus_[i]).workingNode.value() == owner)
                        myKeys.push_back(corpus_[i]);
                }
                ready.fetch_add(1, std::memory_order_release);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                if (!errors[t].empty()) return;
                auto& ctx = *contexts_[t];
                if (config_.scanOnly) {
                    writesCompleted[t] = myKeys.size();
                    return;
                }
                for (const std::uint64_t key : myKeys) {
                    const chat::PutStatus status = nodes_[owner]->put(
                        static_cast<chat::Key>(key), layerValue(layer, key), ctx);
                    if (status != chat::PutStatus::Stored &&
                        status != chat::PutStatus::StoredRotationSuggested) {
                        errors[t] = "unexpected put status during write path";
                        return;
                    }
                }
                // Single writeback: per-put increments of the tightly packed
                // writesCompleted array would false-share cache lines across
                // neighbouring writers.
                writesCompleted[t] = myKeys.size();
            });
        }
        while (ready.load(std::memory_order_acquire) != pw::kWorkerThreads)
            std::this_thread::yield();
        const auto beginTime = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        for (auto& producer : producers) producer.join();
        const auto endTime = std::chrono::steady_clock::now();
        for (const std::string& error : errors)
            if (!error.empty()) throw pw::RuntimeError(error);
        const std::uint64_t completed = std::accumulate(
            writesCompleted.begin(), writesCompleted.end(), std::uint64_t{0});
        if (completed != count)
            throw pw::RuntimeError("write path completed fewer operations than requested");
        // Release every worker binding (the join proves no producer still runs):
        // WorkerContext::~WorkerContext clears the bound flag and unpins, so a
        // later band or round can re-bind the same worker ids. Without this a
        // second band or round throws "worker id is already bound".
        for (auto& ctx : contexts_) ctx.reset();
        return std::chrono::duration<double>(endTime - beginTime).count();
    }

    // ---------------------------------------------------------------------
    // LOAD
    // ---------------------------------------------------------------------

    double timedInsert() {
        // Timed band = [80 M, corpus end); clamped to the corpus so the smoke
        // path (corpus < 80 M) runs an empty timed window.
        const std::size_t begin = std::min(pw::kBaseRecords, corpus_.size());
        const std::size_t end = corpus_.size();
        chat::WorkingNode::resetPutTimingStats();
        if (config_.protocolStats) {
            for (auto& node : nodes_) node->resetPutProtocolStats();
        }
        const double seconds =
            insertNatural(begin, end, pw::LogicalLayer::Frozen);
        // Foreground time stops when every requested put has completed. Tail
        // serialize/enqueue and CN drain remain outside that interval, but
        // must finish before the stats snapshot so the result reports them
        // rather than silently hiding unfinished background work.
        for (auto& node : nodes_) node->finishPendingFlush();
        timedFlushStats_ = {};
        timedPutProtocolStats_ = {};
        timedReplacementTaskCount_ = 0;
        timedReplacementTasksCompleted_ = 0;
        timedReplacementTasksFailed_ = 0;
        timedReplacementMaxTaskNs_ = 0;
        timedReplacementHelperThreads_ = 0;
        for (const auto& node : nodes_) {
            const auto stats = node->flushStats();
            timedFlushStats_.flushCycles += stats.flushCycles;
            timedFlushStats_.rotationNs += stats.rotationNs;
            timedFlushStats_.replacementBuildNs += stats.replacementBuildNs;
            timedFlushStats_.stateCloseNs += stats.stateCloseNs;
            timedFlushStats_.activePublishNs += stats.activePublishNs;
            timedFlushStats_.quiescenceNs += stats.quiescenceNs;
            timedFlushStats_.quiescenceSpinRounds += stats.quiescenceSpinRounds;
            timedFlushStats_.serializeStartDelayNs += stats.serializeStartDelayNs;
            timedFlushStats_.serializeEnqueueNs += stats.serializeEnqueueNs;
            timedFlushStats_.rotationInFlightNs += stats.rotationInFlightNs;
            timedFlushStats_.serializeInFlightNs += stats.serializeInFlightNs;
            timedFlushStats_.writerReleaseNs += stats.writerReleaseNs;
            timedFlushStats_.inlineClaims += stats.inlineClaims;
            timedFlushStats_.inlineClaimTasks += stats.inlineClaimTasks;
            timedFlushStats_.inlineClaimNs += stats.inlineClaimNs;
            timedFlushStats_.slabPoolHits += stats.slabPoolHits;
            timedFlushStats_.slabPoolMisses += stats.slabPoolMisses;
            timedFlushStats_.serializeBackgroundNs += stats.serializeBackgroundNs;
            timedFlushStats_.cnInstallStartDelayNs += stats.cnInstallStartDelayNs;
            timedFlushStats_.serializePass1Ns += stats.serializePass1Ns;
            timedFlushStats_.serializePass2Ns += stats.serializePass2Ns;
            timedFlushStats_.serializeTasks += stats.serializeTasks;
            timedFlushStats_.serializeSegments += stats.serializeSegments;
            timedFlushStats_.segmentAllocationNs += stats.segmentAllocationNs;
            timedFlushStats_.segmentPayloadTouchedPages += stats.segmentPayloadTouchedPages;
            timedFlushStats_.segmentReservedEntries += stats.segmentReservedEntries;
            timedFlushStats_.segmentUsedEntries += stats.segmentUsedEntries;
            timedFlushStats_.serializeTaskMaxNs = std::max(
                timedFlushStats_.serializeTaskMaxNs, stats.serializeTaskMaxNs);
            timedFlushStats_.serializeWallNs += stats.serializeWallNs;
            timedFlushStats_.serializeEnqueueLagNs += stats.serializeEnqueueLagNs;
            timedFlushStats_.batchBuildNs += stats.batchBuildNs;
            timedFlushStats_.enqueueNs += stats.enqueueNs;
            timedFlushStats_.drainAckNs += stats.drainAckNs;
            timedFlushStats_.wrongGenerationWrites += stats.wrongGenerationWrites;
            if (config_.protocolStats) {
                const auto protocol = node->putProtocolStats();
                timedPutProtocolStats_.puts += protocol.puts;
                timedPutProtocolStats_.activeLoads += protocol.activeLoads;
                timedPutProtocolStats_.pinFastPathHits += protocol.pinFastPathHits;
                timedPutProtocolStats_.pinSlowPathAttempts += protocol.pinSlowPathAttempts;
                timedPutProtocolStats_.pinRevalidationFailures += protocol.pinRevalidationFailures;
                timedPutProtocolStats_.artInserts += protocol.artInserts;
                timedPutProtocolStats_.outOfSpace += protocol.outOfSpace;
                timedPutProtocolStats_.retries += protocol.retries;
            }
            const auto rotation = node->lastRotationTimings();
            timedReplacementTaskCount_ += rotation.replacementTaskCount;
            timedReplacementTasksCompleted_ += rotation.replacementTasksCompleted;
            timedReplacementTasksFailed_ += rotation.replacementTasksFailed;
            timedReplacementMaxTaskNs_ = std::max(
                timedReplacementMaxTaskNs_, rotation.replacementMaxTaskNs);
            timedReplacementHelperThreads_ = std::max(
                timedReplacementHelperThreads_, rotation.replacementHelperThreads);
        }
        // Put/raw-ART timing counters are process-global because the sampled
        // operation may execute on either WN. Read them once; summing once per
        // WN would double-count the same samples.
        const auto putStats = nodes_.front()->flushStats();
        timedFlushStats_.putTotalNs = putStats.putTotalNs;
        timedFlushStats_.rawArtNs = putStats.rawArtNs;
        timedFlushStats_.putTimingSamples = putStats.putTimingSamples;
        lastWritesCompleted_ = end - begin;
        return seconds;
    }

    std::uint64_t flushLanesUsed() const {
        std::uint64_t total = 0;
        for (const auto& node : nodes_) total += node->flushStats().lanesUsed;
        return total;
    }

    // ---------------------------------------------------------------------
    // READ state build
    // ---------------------------------------------------------------------

    // The READ state is built EXACTLY like the LOAD state — warm 80 M
    // direct-install Base + the same natural 20 M insert through put() with
    // the threshold-driven rotation — so the frozen/active tables are the
    // product of the real write path (mirroring old func0_rtree + func), not
    // a fabricated putRange. Per-WN independent rotation vs old's global
    // simultaneous flip is the acknowledged H5 difference; only hit/miss and
    // throughput are compared, so the layer composition is not part of the
    // contract. finishPendingFlush() retires any undrained frozen generation
    // before the reads (the tail active remains a read source).
    void populateReadState() {
        installWarmBase();
        const std::size_t begin = std::min(pw::kBaseRecords, corpus_.size());
        const std::size_t end = corpus_.size();
        insertNatural(begin, end, pw::LogicalLayer::Frozen);
        for (auto& node : nodes_) node->finishPendingFlush();
        std::this_thread::sleep_for(pw::kSettle);
        readStateActiveRecords_ = 0;
        readStateFrozenRecords_ = 0;
        for (const auto& node : nodes_) {
            readStateActiveRecords_ += node->activeForTesting()->writeCount();
            if (const chat::CacheTable* frozen = node->frozenForTesting())
                readStateFrozenRecords_ += frozen->writeCount();
        }
        if (readStateActiveRecords_ + readStateFrozenRecords_ > corpus_.size())
            throw pw::RuntimeError("observed current read layers exceed the corpus");
        readStateBaseRecords_ =
            corpus_.size() - readStateActiveRecords_ - readStateFrozenRecords_;
    }

    // ---------------------------------------------------------------------
    // READ
    // ---------------------------------------------------------------------

    // Sync lookupDirect with hit/miss only (values are not compared).
    // Reader contexts are thread-local: each reader thread binds worker id
    // `worker` on both WNs inside the reader body (the WorkerContext contract
    // requires the binding thread to be the using thread), so no shared context
    // vector is involved. A fresh thread per round re-binds cleanly (the
    // previous round's thread_local destructors cleared the bound flags).
    bool timedLookup(std::uint64_t key, std::size_t owner) {
        auto& ctx = *readerContexts_[owner];
        return nodes_[owner]->lookupDirect(static_cast<chat::Key>(key), ctx).has_value();
    }

    struct ReadCounters {
        std::uint64_t hits{};
        std::uint64_t misses{};
        std::uint64_t batches{};
    };

    ReadCounters timedDelegatedLookup(std::size_t owner,
                                      std::span<const std::uint64_t> keys,
                                      std::vector<chat::Key>& batchKeys,
                                      std::vector<std::optional<chat::Value>>& batchResults,
                                      chat::WorkingNode::WorkerContext& context) {
        chat::DelegatedReader& reader = *delegatedReaders_[owner];
        // The mailbox capacity remains the paper's 32 keys. A larger
        // caller-owned dispatch window lets the fixed C coroutines pipeline
        // many 32-key mailbox waves before their final drain, rather than
        // forcing a scheduler boundary after exactly C slots.
        constexpr std::size_t kMailboxWavesPerDispatch = 32;
        const std::size_t dispatchCapacity =
            config_.delegatedCoroutines * config_.delegatedBatchCapacity *
            kMailboxWavesPerDispatch;
        ReadCounters counts;
        for (const std::uint64_t key : keys) {
            batchKeys.push_back(static_cast<chat::Key>(key));
            if (batchKeys.size() != dispatchCapacity) continue;
            reader.lookupBatch(*nodes_[owner], batchKeys, batchResults, context);
#if CHAT_RUNTIME_TESTING
            for (const std::optional<chat::Value>& value : batchResults) {
                if (value) ++counts.hits; else ++counts.misses;
            }
#endif
            ++counts.batches;
            batchKeys.clear();
        }
        if (!batchKeys.empty()) {
            const std::size_t used = batchKeys.size();
            reader.lookupBatch(*nodes_[owner],
                               std::span<const chat::Key>(batchKeys.data(), used),
                               std::span<std::optional<chat::Value>>(batchResults.data(), used),
                               context);
#if CHAT_RUNTIME_TESTING
            for (std::size_t i = 0; i < used; ++i) {
                if (batchResults[i]) ++counts.hits; else ++counts.misses;
            }
#endif
            ++counts.batches;
            batchKeys.clear();
        }
        return counts;
    }

    // ---------------------------------------------------------------------
    // runners
    // ---------------------------------------------------------------------

    int runLoad() {
        std::ofstream out(config_.output, std::ios::trunc);
        if (!out) throw pw::RuntimeError("cannot open output");
        const std::size_t phases = config_.warmup + config_.rounds;
        const std::size_t measureRecords =
            corpus_.size() > pw::kBaseRecords ? corpus_.size() - pw::kBaseRecords : 0;
        for (std::size_t phaseIndex = 0; phaseIndex < phases; ++phaseIndex) {
            const double seconds = timedInsert();
            if (phaseIndex < config_.warmup) continue;
            const double opsPerSec = measureRecords / std::max(seconds, 1e-9);
            out << std::setprecision(17)
                << "{\"schema\":\"paired-workload/1\",\"schema_version\":4"
                << ",\"mode\":\"throughput\",\"scenario\":\"historical-headline\""
                << ",\"phase\":\"load\",\"round\":" << (phaseIndex - config_.warmup)
                << ",\"threads\":" << pw::kWorkerThreads
                << ",\"wn_nodes\":2,\"cn_nodes\":6,\"wn_numa\":[0,4],\"cn_numa\":[1,2,3,5,6,7]"
                << ",\"phys_cpus\":\"" << pw::escape(config_.physCpus) << "\""
                << ",\"wn_requested_cpus\":" << pw::jsonInts(config_.wnRequestedCpus)
                << ",\"cn_requested_cpus\":" << pw::jsonInts(config_.cnRequestedCpus)
                << ",\"configured_transport_lanes\":" << pw::kTransportLanes
                << ",\"flush_lanes_used\":" << flushLanesUsed()
                << ",\"base_shard_bands\":" << pw::jsonPaperBands()
                << ",\"cpu_role_overlap\":false"
                << ",\"corpus_sha256\":\"" << corpusSha_ << "\""
                << ",\"warmup_records\":" << pw::kBaseRecords
                << ",\"measure_records\":" << measureRecords
                << ",\"total_records\":" << corpus_.size()
                << ",\"writes_completed\":" << lastWritesCompleted_
                << ",\"protocol_stats_enabled\":"
                << ((config_.protocolStats && CHAT_ENABLE_PUT_DIAGNOSTICS)
                        ? "true" : "false")
                << ",\"put_diagnostics_compiled\":"
                << (CHAT_ENABLE_PUT_DIAGNOSTICS ? "true" : "false")
                << ",\"put_primary_metric\":\"foreground_wall_time_per_successful_put\""
                << ",\"flush_cycles\":" << timedFlushStats_.flushCycles
                << ",\"flush_rotation_ms\":" << (timedFlushStats_.rotationNs / 1e6)
                << ",\"flush_replacement_build_ms\":"
                << (timedFlushStats_.replacementBuildNs / 1e6)
                << ",\"flush_state_close_ms\":"
                << (timedFlushStats_.stateCloseNs / 1e6)
                << ",\"flush_active_publish_ms\":"
                << (timedFlushStats_.activePublishNs / 1e6)
                << ",\"flush_quiescence_ms\":"
                << (timedFlushStats_.quiescenceNs / 1e6)
                << ",\"flush_quiescence_spin_rounds\":"
                << timedFlushStats_.quiescenceSpinRounds
                << ",\"flush_serialize_start_delay_ms\":"
                << (timedFlushStats_.serializeStartDelayNs / 1e6)
                << ",\"flush_serialize_enqueue_ms\":"
                << (timedFlushStats_.serializeEnqueueNs / 1e6)
                << ",\"flush_rotation_in_flight_ms\":"
                << (timedFlushStats_.rotationInFlightNs / 1e6)
                << ",\"flush_serialize_in_flight_ms\":"
                << (timedFlushStats_.serializeInFlightNs / 1e6)
                << ",\"flush_writer_release_ms\":"
                << (timedFlushStats_.writerReleaseNs / 1e6)
                << ",\"flush_inline_claims\":"
                << timedFlushStats_.inlineClaims
                << ",\"flush_inline_claim_tasks\":"
                << timedFlushStats_.inlineClaimTasks
                << ",\"flush_inline_claim_ns\":"
                << timedFlushStats_.inlineClaimNs
                << ",\"slab_pool_hits\":" << timedFlushStats_.slabPoolHits
                << ",\"slab_pool_misses\":" << timedFlushStats_.slabPoolMisses
                << ",\"flush_serialize_background_ms\":"
                << (timedFlushStats_.serializeBackgroundNs / 1e6)
                << ",\"flush_cn_install_start_delay_ms\":"
                << (timedFlushStats_.cnInstallStartDelayNs / 1e6)
                << ",\"flush_pass1_ms\":" << (timedFlushStats_.serializePass1Ns / 1e6)
                << ",\"flush_pass2_ms\":" << (timedFlushStats_.serializePass2Ns / 1e6)
                << ",\"flush_tasks\":" << timedFlushStats_.serializeTasks
                << ",\"flush_segments\":" << timedFlushStats_.serializeSegments
                << ",\"flush_segment_alloc_ns\":" << timedFlushStats_.segmentAllocationNs
                << ",\"flush_payload_touched_pages\":"
                << timedFlushStats_.segmentPayloadTouchedPages
                << ",\"flush_segment_reserved_entries\":"
                << timedFlushStats_.segmentReservedEntries
                << ",\"flush_segment_used_entries\":"
                << timedFlushStats_.segmentUsedEntries
                << ",\"flush_task_max_ms\":"
                << (timedFlushStats_.serializeTaskMaxNs / 1e6)
                << ",\"flush_serialize_wall_ms\":"
                << (timedFlushStats_.serializeWallNs / 1e6)
                << ",\"flush_serialize_enqueue_lag_ms\":"
                << (timedFlushStats_.serializeEnqueueLagNs / 1e6)
                << ",\"flush_batch_build_ms\":" << (timedFlushStats_.batchBuildNs / 1e6)
                << ",\"flush_enqueue_ms\":" << (timedFlushStats_.enqueueNs / 1e6)
                << ",\"flush_drain_ack_ms\":" << (timedFlushStats_.drainAckNs / 1e6)
                << ",\"replacement_task_count\":" << timedReplacementTaskCount_
                << ",\"replacement_tasks_completed\":"
                << timedReplacementTasksCompleted_
                << ",\"replacement_tasks_failed\":" << timedReplacementTasksFailed_
                << ",\"replacement_max_task_ms\":"
                << (timedReplacementMaxTaskNs_ / 1e6)
                << ",\"replacement_helper_threads\":"
                << timedReplacementHelperThreads_
                << ",\"put_total_sampled_ms\":" << (timedFlushStats_.putTotalNs / 1e6)
                << ",\"raw_art_sampled_ms\":" << (timedFlushStats_.rawArtNs / 1e6)
                << ",\"put_protocol_sampled_ms\":"
                << ((timedFlushStats_.putTotalNs > timedFlushStats_.rawArtNs
                         ? timedFlushStats_.putTotalNs - timedFlushStats_.rawArtNs : 0) / 1e6)
                << ",\"put_timing_samples\":" << timedFlushStats_.putTimingSamples
                << ",\"put_protocol_puts\":" << timedPutProtocolStats_.puts
                << ",\"put_protocol_active_loads\":" << timedPutProtocolStats_.activeLoads
                << ",\"put_protocol_pin_fast_hits\":"
                << timedPutProtocolStats_.pinFastPathHits
                << ",\"put_protocol_pin_slow_attempts\":"
                << timedPutProtocolStats_.pinSlowPathAttempts
                << ",\"put_protocol_pin_revalidation_failures\":"
                << timedPutProtocolStats_.pinRevalidationFailures
                << ",\"put_protocol_art_inserts\":" << timedPutProtocolStats_.artInserts
                << ",\"put_protocol_out_of_space\":" << timedPutProtocolStats_.outOfSpace
                << ",\"put_protocol_retries\":" << timedPutProtocolStats_.retries
                << ",\"put_avg_us\":"
                << (timedFlushStats_.putTimingSamples
                        ? (timedFlushStats_.putTotalNs / 1000.0 /
                           (timedFlushStats_.putTimingSamples * 1024.0)) : 0.0)
                << ",\"raw_art_avg_us\":"
                << (timedFlushStats_.putTimingSamples
                        ? (timedFlushStats_.rawArtNs / 1000.0 /
                           (timedFlushStats_.putTimingSamples * 1024.0)) : 0.0)
                << ",\"put_protocol_avg_us\":"
                << (timedFlushStats_.putTimingSamples
                        ? ((timedFlushStats_.putTotalNs - timedFlushStats_.rawArtNs) /
                           1000.0 / (timedFlushStats_.putTimingSamples * 1024.0)) : 0.0)
                << ",\"protocol_avg_us\":"
                << (timedFlushStats_.putTimingSamples
                        ? ((timedFlushStats_.putTotalNs - timedFlushStats_.rawArtNs) /
                           1000.0 / (timedFlushStats_.putTimingSamples * 1024.0)) : 0.0)
                << ",\"foreground_wall_ns\":" << (seconds * 1e9)
                << ",\"foreground_wall_ms\":" << (seconds * 1000.0)
                << ",\"foreground_mops\":" << (opsPerSec / 1e6)
                << ",\"rotation_total_ns\":" << timedFlushStats_.rotationNs
                << ",\"replacement_build_ns\":"
                << timedFlushStats_.replacementBuildNs
                << ",\"state_close_ns\":" << timedFlushStats_.stateCloseNs
                << ",\"active_publish_ns\":" << timedFlushStats_.activePublishNs
                << ",\"quiescence_ns\":" << timedFlushStats_.quiescenceNs
                << ",\"quiescence_spin_rounds\":"
                << timedFlushStats_.quiescenceSpinRounds
                << ",\"serialize_ns\":"
                << (timedFlushStats_.serializePass1Ns + timedFlushStats_.serializePass2Ns)
                << ",\"serialize_start_delay_ns\":"
                << timedFlushStats_.serializeStartDelayNs
                << ",\"rotation_in_flight_ns\":"
                << timedFlushStats_.rotationInFlightNs
                << ",\"serialize_in_flight_ns\":"
                << timedFlushStats_.serializeInFlightNs
                << ",\"writer_release_ns\":"
                << timedFlushStats_.writerReleaseNs
                << ",\"inline_claims\":"
                << timedFlushStats_.inlineClaims
                << ",\"inline_claim_tasks\":"
                << timedFlushStats_.inlineClaimTasks
                << ",\"inline_claim_ns\":"
                << timedFlushStats_.inlineClaimNs
                                << ",\"slab_pool_hits\":" << timedFlushStats_.slabPoolHits
                << ",\"slab_pool_misses\":" << timedFlushStats_.slabPoolMisses
                << ",\"serialize_background_ns\":"
                << timedFlushStats_.serializeBackgroundNs
                << ",\"cn_install_start_delay_ns\":"
                << timedFlushStats_.cnInstallStartDelayNs
                << ",\"enqueue_ns\":" << timedFlushStats_.enqueueNs
                << ",\"serialize_wall_ns\":" << timedFlushStats_.serializeWallNs
                << ",\"serialize_enqueue_lag_ns\":"
                << timedFlushStats_.serializeEnqueueLagNs
                << ",\"protocol_retries\":" << timedPutProtocolStats_.retries
                << ",\"wrong_generation_writes\":"
                << timedFlushStats_.wrongGenerationWrites
                << ",\"correctness_failure\":"
                << (timedFlushStats_.wrongGenerationWrites != 0 ? "true" : "false")
                << ",\"ops_per_sec\":" << opsPerSec << ",\"seconds\":" << seconds
                << ",\"side\":\"current\",\"target\":\"chat_paired_workload\""
                << ",\"comparator_identity\":\"production-write-path\""
                << ",\"source_snapshot_id\":\"" << pw::escape(config_.sourceSnapshotId) << "\""
                << ",\"source_manifest_sha256\":\"" << pw::escape(config_.sourceManifestSha256) << "\""
                << ",\"binary_sha256\":\"" << binarySha_ << "\""
                << ",\"interference_state\":\"" << pw::escape(config_.interferenceState) << "\""
                << ",\"retry_index\":" << config_.retryIndex << "}\n";
        }
        return 0;
    }

    int runRead() {
        if (config_.readPath != pw::ReadPath::Direct) return runDelegatedRead();
        return config_.readWorkerTopology == pw::ReadWorkerTopology::Paper96
                   ? runPaperDirectRead()
                   : runDirectRead();
    }

    int runDelegatedRead() {
        if (!readPlan_ || !delegatedReaders_[0] || !delegatedReaders_[1])
            throw pw::RuntimeError("delegated READ framework was not initialized");
        if (config_.warmup != 0 || config_.rounds != 1) {
            throw pw::UsageError(
                "delegated READ uses one persistent WN-worker epoch per process; "
                "run one round per invocation and alternate invocations in the campaign");
        }
        if (config_.delegatedCoroutines == 0 || config_.delegatedBatchCapacity == 0 ||
            config_.delegatedCoroutines > std::numeric_limits<std::uint32_t>::max() ||
            config_.delegatedBatchCapacity > std::numeric_limits<std::uint32_t>::max() ||
            config_.delegatedCoroutines >
                std::numeric_limits<std::size_t>::max() / config_.delegatedBatchCapacity) {
            throw pw::UsageError("invalid delegated coroutine/batch preset");
        }
        const pw::ReadPlan& plan = *readPlan_;
        constexpr std::size_t kMailboxWavesPerDispatch = 32;
        const std::size_t dispatchCapacity =
            config_.delegatedCoroutines * config_.delegatedBatchCapacity *
            kMailboxWavesPerDispatch;
        std::ofstream out(config_.output, std::ios::trunc);
        if (!out) throw pw::RuntimeError("cannot open output");
        const std::size_t phases = config_.warmup + config_.rounds;
        for (std::size_t phaseIndex = 0; phaseIndex < phases; ++phaseIndex) {
            std::vector<std::thread> readers;
            readers.reserve(pw::kWorkerThreads);
            std::vector<ReadCounters> counters(pw::kWorkerThreads);
            std::vector<int> observedCpus(pw::kWorkerThreads, -1);
            std::vector<std::string> errors(pw::kWorkerThreads);
            std::atomic<std::size_t> ready{0};
            std::atomic<bool> go{false};
            for (std::size_t thread = 0; thread < pw::kWorkerThreads; ++thread) {
                readers.emplace_back([&, thread] {
                    const std::size_t owner = thread / pw::kThreadsPerSocket;
                    const std::uint32_t worker = static_cast<std::uint32_t>(
                        thread % pw::kThreadsPerSocket);
                    // Each owner gets a full 48-way range partition, then
                    // locally admits only keys routed to that WN.  The two WN
                    // teams therefore process every query exactly once while
                    // retaining the old paper topology's 96 workload cores.
                    const pw::ThreadRange range =
                        pw::rangeFor(plan.reads.size(), pw::kThreadsPerSocket, worker);
                    std::vector<std::uint64_t> myKeys;
                    std::vector<chat::Key> batchKeys;
                    std::vector<std::optional<chat::Value>> batchResults;
                    try {
                        observedCpus[thread] = pw::pinCurrentThread(
                            config_.wnRequestedCpus[thread],
                            "delegated-read WN worker");
                        auto context = nodes_[owner]->bindWorker(worker);
                        // Fixed Boost stacks are first-touched on the eventual
                        // WN core before the timing barrier. C++20 is a no-op.
                        delegatedReaders_[owner]->prepareWorker(context);
                        myKeys.reserve(range.end - range.begin);
                        for (std::size_t index = range.begin; index < range.end; ++index) {
                            if (readOwners_[index] == owner) myKeys.push_back(plan.reads[index]);
                        }
                        batchKeys.reserve(dispatchCapacity);
                        batchResults.resize(dispatchCapacity);
                        ready.fetch_add(1, std::memory_order_release);
                        while (!go.load(std::memory_order_acquire)) _mm_pause();
                        counters[thread] = timedDelegatedLookup(
                            owner, myKeys, batchKeys, batchResults, context);
                    } catch (const std::exception& error) {
                        errors[thread] = error.what();
                        ready.fetch_add(1, std::memory_order_release);
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) != pw::kWorkerThreads)
                _mm_pause();
            const auto begin = std::chrono::steady_clock::now();
            go.store(true, std::memory_order_release);
            for (auto& reader : readers) reader.join();
            const auto end = std::chrono::steady_clock::now();
            for (const std::string& error : errors)
                if (!error.empty()) throw pw::RuntimeError(error);

            std::uint64_t totalHits = 0, totalMisses = 0, totalBatches = 0;
            for (const ReadCounters& value : counters) {
                totalHits += value.hits;
                totalMisses += value.misses;
                totalBatches += value.batches;
            }
#if CHAT_RUNTIME_TESTING
            if (totalHits != plan.expectedHits || totalMisses != plan.expectedMisses) {
                throw pw::RuntimeError("delegated read hit/miss mismatch");
            }
#endif
            if (phaseIndex < config_.warmup) continue;

            const chat::DelegatedReadStats wn0 = delegatedReaders_[0]->stats();
            const chat::DelegatedReadStats wn1 = delegatedReaders_[1]->stats();
            chat::CooperativeNode::DelegatedReadServiceStats cnStats{};
            for (const auto& cn : cns_) {
                const auto stats = cn->delegatedReadStats();
                cnStats.batches += stats.batches;
                cnStats.keys += stats.keys;
                cnStats.installQuotaServices += stats.installQuotaServices;
            }
            const double seconds = std::max(
                std::chrono::duration<double>(end - begin).count(), 1e-9);
            const std::uint64_t localHits = wn0.localHits + wn1.localHits;
            const std::uint64_t delegatedBatches =
                wn0.delegatedBatches + wn1.delegatedBatches;
            const std::uint64_t delegatedKeys = wn0.delegatedKeys + wn1.delegatedKeys;
            const std::uint64_t delegatedFullBatches =
                wn0.delegatedFullBatches + wn1.delegatedFullBatches;
            const std::uint64_t delegatedPartialBatches =
                wn0.delegatedPartialBatches + wn1.delegatedPartialBatches;
            const std::uint64_t directBatches = wn0.directBatches + wn1.directBatches;
            const std::uint64_t directRelief =
                wn0.directReliefBatches + wn1.directReliefBatches;
            std::vector<int> cnObservedCpus;
            cnObservedCpus.reserve(pw::kTransportLanes);
            for (const auto& cn : cns_) {
                for (const chat::ConsumerCpuPlacement& placement :
                     cn->consumerCpuPlacement()) {
                    cnObservedCpus.push_back(placement.observed);
                }
            }
            out << std::setprecision(17)
                << "{\"schema\":\"delegated-read/1\",\"schema_version\":1"
                << ",\"mode\":\"throughput\",\"scenario\":\"historical-headline\""
                << ",\"phase\":\"read\",\"round\":" << (phaseIndex - config_.warmup)
                << ",\"read_path\":\"" << pw::readPathName(config_.readPath) << "\""
                << ",\"coroutine_runtime\":\"" << delegatedReaders_[0]->runtimeName() << "\""
                << ",\"coroutines_per_worker\":" << config_.delegatedCoroutines
                << ",\"batch_capacity\":" << config_.delegatedBatchCapacity
                << ",\"threads\":" << pw::kWorkerThreads
                << ",\"operations\":" << plan.reads.size()
                << ",\"wn_nodes\":2,\"cn_nodes\":6,\"wn_numa\":[0,4],\"cn_numa\":[1,2,3,5,6,7]"
                << ",\"phys_cpus\":\"" << pw::escape(config_.physCpus) << "\""
                << ",\"wn_requested_cpus\":" << pw::jsonInts(config_.wnRequestedCpus)
                << ",\"wn_observed_cpus\":" << pw::jsonInts(observedCpus)
                << ",\"cn_requested_cpus\":" << pw::jsonInts(config_.cnRequestedCpus)
                << ",\"cn_observed_cpus\":" << pw::jsonInts(cnObservedCpus)
                << ",\"configured_transport_lanes\":" << pw::kTransportLanes
                << ",\"base_shard_bands\":" << pw::jsonPaperBands()
                << ",\"cpu_role_overlap\":false"
                << ",\"corpus_sha256\":\"" << corpusSha_ << "\""
                << ",\"read_sha256\":\"" << plan.readSha256 << "\""
                << ",\"read_state_base_records\":" << readStateBaseRecords_
                << ",\"read_state_frozen_records\":" << readStateFrozenRecords_
                << ",\"read_state_active_records\":" << readStateActiveRecords_
                << ",\"read_state_kind\":\"observed-authoritative\""
                << ",\"expected_hits\":" << plan.expectedHits
                << ",\"expected_misses\":" << plan.expectedMisses
                << ",\"validation_enabled\":" << (CHAT_RUNTIME_TESTING ? "true" : "false")
#if CHAT_RUNTIME_TESTING
                << ",\"observed_hits\":" << totalHits
                << ",\"observed_misses\":" << totalMisses
#else
                // Production throughput deliberately has no per-batch result
                // validation scan or payload dereference; the formal
                // correctness build reports these fields instead.
                << ",\"observed_hits\":null,\"observed_misses\":null"
#endif
                << ",\"local_hits\":" << localHits
                << ",\"delegated_batches\":" << delegatedBatches
                << ",\"delegated_keys\":" << delegatedKeys
                << ",\"delegated_full_batches\":" << delegatedFullBatches
                << ",\"delegated_partial_batches\":" << delegatedPartialBatches
                << ",\"direct_batches\":" << directBatches
                << ",\"direct_relief_batches\":" << directRelief
                << ",\"submitted_read_batches\":" << totalBatches
                << ",\"cn_read_batches\":" << cnStats.batches
                << ",\"cn_read_keys\":" << cnStats.keys
                << ",\"cn_quota_install_services\":" << cnStats.installQuotaServices
                // Every delegated key reaches exactly one BaseLane in the
                // CN consumer.  Report the consumer-observed count rather
                // than a WN-side estimate; it stays outside the WN hot path.
                << ",\"base_lookup_count\":" << cnStats.keys
                << ",\"base_lookup_count_kind\":\"cn-service-observed\""
                << ",\"throughput_mops\":" << (plan.reads.size() / seconds / 1e6)
                << ",\"seconds\":" << seconds
                << ",\"side\":\"current\",\"target\":\"chat_delegated_read\""
                << ",\"comparator_identity\":\"production-"
                << (config_.readPath == pw::ReadPath::Auto ? "auto-delegated-read" : "delegated-read")
                << "\""
                << ",\"source_snapshot_id\":\"" << pw::escape(config_.sourceSnapshotId) << "\""
                << ",\"source_manifest_sha256\":\"" << pw::escape(config_.sourceManifestSha256) << "\""
                << ",\"binary_sha256\":\"" << binarySha_ << "\""
                << ",\"interference_state\":\"" << pw::escape(config_.interferenceState) << "\""
                << ",\"retry_index\":" << config_.retryIndex << "}\n";
        }
        return 0;
    }

    int runDirectRead() {
        if (!readPlan_) throw pw::RuntimeError("READ plan was not initialized");
        const pw::ReadPlan& plan = *readPlan_;
        const std::size_t measureRecords =
            corpus_.size() > pw::kBaseRecords ? corpus_.size() - pw::kBaseRecords : 0;
        std::ofstream out(config_.output, std::ios::trunc);
        if (!out) throw pw::RuntimeError("cannot open output");
        const std::size_t phases = config_.warmup + config_.rounds;
        for (std::size_t phaseIndex = 0; phaseIndex < phases; ++phaseIndex) {
            std::vector<std::thread> readers;
            std::vector<std::uint64_t> hits(pw::kReaderThreads), misses(pw::kReaderThreads);
            std::vector<int> observedCpus(pw::kReaderThreads, -1);
            std::vector<std::string> errors(pw::kReaderThreads);
            std::atomic<std::size_t> ready{0};
            std::atomic<bool> go{false};
            for (std::size_t t = 0; t < pw::kReaderThreads; ++t) {
                readers.emplace_back([&, t] {
                    const pw::ThreadRange range =
                        pw::rangeFor(plan.reads.size(), pw::kReaderThreads, t);
                    try {
                        observedCpus[t] = pw::pinCurrentThread(
                            config_.wnRequestedCpus[t], "paired-read WN reader");
                        // Each reader binds its own worker id on both WNs inside
                        // its own thread (the WorkerContext contract: the
                        // binding thread must be the using thread). Fresh thread
                        // per round means the previous round's thread_local
                        // destructors already released these worker ids.
                        readerContexts_[0] = std::make_unique<chat::WorkingNode::WorkerContext>(
                            nodes_[0]->bindWorker(static_cast<std::uint32_t>(t)));
                        readerContexts_[1] = std::make_unique<chat::WorkingNode::WorkerContext>(
                            nodes_[1]->bindWorker(static_cast<std::uint32_t>(t)));
                    } catch (const std::exception& error) {
                        errors[t] = error.what();
                    }
                    ready.fetch_add(1, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                    if (!errors[t].empty()) return;
                    for (std::size_t i = range.begin; i < range.end; ++i) {
                        if (timedLookup(plan.reads[i], readOwners_[i])) ++hits[t];
                        else ++misses[t];
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) != pw::kReaderThreads)
                std::this_thread::yield();
            const auto begin = std::chrono::steady_clock::now();
            go.store(true, std::memory_order_release);
            for (auto& reader : readers) reader.join();
            const auto end = std::chrono::steady_clock::now();
            for (const std::string& error : errors)
                if (!error.empty()) throw pw::RuntimeError(error);
            if (phaseIndex < config_.warmup) continue;
            std::uint64_t totalHits = 0, totalMisses = 0;
            for (std::size_t t = 0; t < pw::kReaderThreads; ++t) {
                totalHits += hits[t]; totalMisses += misses[t];
            }
            if (totalHits != plan.expectedHits || totalMisses != plan.expectedMisses)
                throw pw::RuntimeError(
                    "current read hit/miss mismatch (expected hits=" +
                    std::to_string(plan.expectedHits) + ", misses=" +
                    std::to_string(plan.expectedMisses) + ", observed hits=" +
                    std::to_string(totalHits) + ", misses=" +
                    std::to_string(totalMisses) + ")");
            double seconds = std::chrono::duration<double>(end - begin).count();
            seconds = std::max(seconds, 1e-9);
            out << std::setprecision(17)
                << "{\"schema\":\"paired-workload/1\",\"schema_version\":4"
                << ",\"mode\":\"throughput\",\"scenario\":\"historical-headline\""
                << ",\"phase\":\"read\",\"round\":" << (phaseIndex - config_.warmup)
                << ",\"threads\":" << pw::kReaderThreads
                << ",\"wn_nodes\":2,\"cn_nodes\":6,\"wn_numa\":[0,4],\"cn_numa\":[1,2,3,5,6,7]"
                << ",\"phys_cpus\":\"" << pw::escape(config_.physCpus) << "\""
                << ",\"operations\":" << plan.reads.size()
                << ",\"wn_requested_cpus\":" << pw::jsonInts(config_.wnRequestedCpus)
                << ",\"cn_requested_cpus\":" << pw::jsonInts(config_.cnRequestedCpus)
                << ",\"configured_transport_lanes\":" << pw::kTransportLanes
                << ",\"flush_lanes_used\":" << flushLanesUsed()
                << ",\"base_shard_bands\":" << pw::jsonPaperBands()
                << ",\"cpu_role_overlap\":false"
                << ",\"corpus_sha256\":\"" << corpusSha_ << "\""
                << ",\"warmup_records\":" << pw::kBaseRecords
                << ",\"measure_records\":" << measureRecords
                << ",\"total_records\":" << corpus_.size()
                << ",\"read_sha256\":\"" << plan.readSha256 << "\""
                << ",\"read_state_base_records\":" << readStateBaseRecords_
                << ",\"read_state_frozen_records\":" << readStateFrozenRecords_
                << ",\"read_state_active_records\":" << readStateActiveRecords_
                << ",\"read_state_kind\":\"observed-authoritative\""
                << ",\"expected_hits\":" << plan.expectedHits
                << ",\"expected_misses\":" << plan.expectedMisses
                << ",\"observed_hits\":" << totalHits
                << ",\"observed_misses\":" << totalMisses
                << ",\"active_hits\":" << plan.activeHits
                << ",\"frozen_hits\":" << plan.frozenHits
                << ",\"base_hits\":" << plan.baseHits
                << ",\"throughput_mops\":" << (plan.reads.size() / seconds / 1e6)
                << ",\"seconds\":" << seconds
                << ",\"side\":\"current\",\"target\":\"chat_paired_workload\""
                << ",\"comparator_identity\":\"production-direct-read\""
                << ",\"source_snapshot_id\":\"" << pw::escape(config_.sourceSnapshotId) << "\""
                << ",\"source_manifest_sha256\":\"" << pw::escape(config_.sourceManifestSha256) << "\""
                << ",\"binary_sha256\":\"" << binarySha_ << "\""
                << ",\"interference_state\":\"" << pw::escape(config_.interferenceState) << "\""
                << ",\"retry_index\":" << config_.retryIndex << "}\n";
        }
        return 0;
    }

    // Paper-topology direct control.  This is intentionally a benchmark
    // adapter rather than a change to WorkingNode: it uses the unmodified
    // synchronous lookupDirect seam, but schedules the work on the same 96
    // WN workload cores as delegated reads.  Each WN's 48 workers receives
    // the same range partition and locally retains only keys owned by that
    // WN, so every operation is admitted exactly once without an owner lookup
    // in the timed direct path.
    int runPaperDirectRead() {
        if (!readPlan_) throw pw::RuntimeError("READ plan was not initialized");
        const pw::ReadPlan& plan = *readPlan_;
        if (config_.warmup != 0 || config_.rounds != 1) {
            throw pw::UsageError(
                "paper96 direct READ uses one WN-worker epoch per process; "
                "run one round per invocation and alternate invocations in the campaign");
        }
        std::ofstream out(config_.output, std::ios::trunc);
        if (!out) throw pw::RuntimeError("cannot open output");

        std::vector<std::thread> readers;
        readers.reserve(pw::kWorkerThreads);
        std::vector<ReadCounters> counters(pw::kWorkerThreads);
        std::vector<int> observedCpus(pw::kWorkerThreads, -1);
        std::vector<std::string> errors(pw::kWorkerThreads);
        std::atomic<std::size_t> ready{0};
        std::atomic<bool> go{false};
        for (std::size_t thread = 0; thread < pw::kWorkerThreads; ++thread) {
            readers.emplace_back([&, thread] {
                const std::size_t owner = thread / pw::kThreadsPerSocket;
                const std::uint32_t worker = static_cast<std::uint32_t>(
                    thread % pw::kThreadsPerSocket);
                try {
                    observedCpus[thread] = pw::pinCurrentThread(
                        config_.wnRequestedCpus[thread], "paper-direct WN worker");
                    auto context = nodes_[owner]->bindWorker(worker);
                    // Reserve and populate the routed local work before the
                    // timing barrier; no container growth, benchmark-side
                    // owner classification, or allocation is performed in
                    // the direct lookup stream. lookupDirect still performs
                    // its required ShardMap ownership validation itself.
                    const pw::ThreadRange range = pw::rangeFor(
                        plan.reads.size(), pw::kThreadsPerSocket, worker);
                    std::vector<chat::Key> myKeys;
                    myKeys.reserve(range.end - range.begin);
                    for (std::size_t index = range.begin; index < range.end; ++index) {
                        if (readOwners_[index] == owner)
                            myKeys.push_back(static_cast<chat::Key>(plan.reads[index]));
                    }
                    ready.fetch_add(1, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) _mm_pause();

                    ReadCounters local;
                    for (const chat::Key key : myKeys) {
#if CHAT_RUNTIME_TESTING
                        if (nodes_[owner]->lookupDirect(
                                key, context)) {
                            ++local.hits;
                        } else {
                            ++local.misses;
                        }
#else
                        // Do not inspect the optional payload in a production
                        // throughput build.  lookupDirect itself remains the
                        // synchronous active -> frozen -> Base seam.
                        [[maybe_unused]] const std::optional<chat::Value> value =
                            nodes_[owner]->lookupDirect(key, context);
#endif
                    }
                    local.batches = 1;
                    nodes_[owner]->releasePin(context);
                    counters[thread] = local;
                } catch (const std::exception& error) {
                    errors[thread] = error.what();
                    ready.fetch_add(1, std::memory_order_release);
                }
            });
        }
        while (ready.load(std::memory_order_acquire) != pw::kWorkerThreads) _mm_pause();
        const auto begin = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        for (auto& reader : readers) reader.join();
        const auto end = std::chrono::steady_clock::now();
        for (const std::string& error : errors)
            if (!error.empty()) throw pw::RuntimeError(error);

        std::uint64_t totalHits = 0;
        std::uint64_t totalMisses = 0;
        std::uint64_t submittedBatches = 0;
        for (const ReadCounters& countersForThread : counters) {
            totalHits += countersForThread.hits;
            totalMisses += countersForThread.misses;
            submittedBatches += countersForThread.batches;
        }
#if CHAT_RUNTIME_TESTING
        if (totalHits != plan.expectedHits || totalMisses != plan.expectedMisses) {
            throw pw::RuntimeError("paper96 direct read hit/miss mismatch");
        }
#endif
        std::vector<int> cnObservedCpus;
        cnObservedCpus.reserve(pw::kTransportLanes);
        for (const auto& cn : cns_) {
            for (const chat::ConsumerCpuPlacement& placement :
                 cn->consumerCpuPlacement()) {
                cnObservedCpus.push_back(placement.observed);
            }
        }
        const double seconds = std::max(
            std::chrono::duration<double>(end - begin).count(), 1e-9);
        // This count is derived from the immutable read plan/layer setup,
        // rather than adding a branch/counter to lookupDirect's hot path:
        // Base receives Base hits and misses after active/frozen have missed.
        // The paired state has an explicitly documented per-WN rotation
        // difference from old, so expose that this is a plan-derived direct
        // control estimate, not a new per-operation instrumentation counter.
        const std::uint64_t baseLookupCount =
            plan.baseHits + plan.expectedMisses;
        out << std::setprecision(17)
            << "{\"schema\":\"delegated-read/1\",\"schema_version\":1"
            << ",\"mode\":\"throughput\",\"scenario\":\"historical-headline\""
            << ",\"phase\":\"read\",\"round\":0"
            << ",\"read_path\":\"direct\""
            << ",\"read_worker_topology\":\"paper96\""
            << ",\"coroutine_runtime\":\"none\""
            << ",\"coroutines_per_worker\":0,\"batch_capacity\":0"
            << ",\"threads\":" << pw::kWorkerThreads
            << ",\"operations\":" << plan.reads.size()
            << ",\"wn_nodes\":2,\"cn_nodes\":6,\"wn_numa\":[0,4],\"cn_numa\":[1,2,3,5,6,7]"
            << ",\"phys_cpus\":\"" << pw::escape(config_.physCpus) << "\""
            << ",\"wn_requested_cpus\":" << pw::jsonInts(config_.wnRequestedCpus)
            << ",\"wn_observed_cpus\":" << pw::jsonInts(observedCpus)
            << ",\"cn_requested_cpus\":" << pw::jsonInts(config_.cnRequestedCpus)
            << ",\"cn_observed_cpus\":" << pw::jsonInts(cnObservedCpus)
            << ",\"configured_transport_lanes\":" << pw::kTransportLanes
            << ",\"base_shard_bands\":" << pw::jsonPaperBands()
            << ",\"cpu_role_overlap\":false"
            << ",\"corpus_sha256\":\"" << corpusSha_ << "\""
            << ",\"read_sha256\":\"" << plan.readSha256 << "\""
            << ",\"read_state_base_records\":" << readStateBaseRecords_
            << ",\"read_state_frozen_records\":" << readStateFrozenRecords_
            << ",\"read_state_active_records\":" << readStateActiveRecords_
            << ",\"read_state_kind\":\"observed-authoritative\""
            << ",\"expected_hits\":" << plan.expectedHits
            << ",\"expected_misses\":" << plan.expectedMisses
            << ",\"validation_enabled\":" << (CHAT_RUNTIME_TESTING ? "true" : "false")
#if CHAT_RUNTIME_TESTING
            << ",\"observed_hits\":" << totalHits
            << ",\"observed_misses\":" << totalMisses
#else
            << ",\"observed_hits\":null,\"observed_misses\":null"
#endif
            << ",\"local_hits\":0,\"delegated_batches\":0,\"delegated_keys\":0"
            << ",\"delegated_full_batches\":0,\"delegated_partial_batches\":0"
            << ",\"direct_batches\":" << submittedBatches
            << ",\"direct_relief_batches\":0"
            << ",\"submitted_read_batches\":" << submittedBatches
            << ",\"cn_read_batches\":0,\"cn_read_keys\":0"
            << ",\"cn_quota_install_services\":0"
            << ",\"base_lookup_count\":" << baseLookupCount
            << ",\"base_lookup_count_kind\":\"read-plan-derived\""
            << ",\"throughput_mops\":" << (plan.reads.size() / seconds / 1e6)
            << ",\"seconds\":" << seconds
            << ",\"side\":\"current\",\"target\":\"chat_delegated_read\""
            << ",\"comparator_identity\":\"production-direct-read-paper96\""
            << ",\"source_snapshot_id\":\"" << pw::escape(config_.sourceSnapshotId) << "\""
            << ",\"source_manifest_sha256\":\"" << pw::escape(config_.sourceManifestSha256) << "\""
            << ",\"binary_sha256\":\"" << binarySha_ << "\""
            << ",\"interference_state\":\"" << pw::escape(config_.interferenceState) << "\""
            << ",\"retry_index\":" << config_.retryIndex << "}\n";
        return 0;
    }

    pw::Config config_;
    std::vector<std::uint64_t> corpus_;
    std::vector<std::uint8_t> readOwners_;
    std::string corpusSha_;
    std::string binarySha_;
    std::optional<pw::ReadPlan> readPlan_;
    const chat::ShardMap map_{chat::makePaperServerShardMap()};
    std::array<std::unique_ptr<chat::WorkingNode>, 2> nodes_;
    std::vector<std::unique_ptr<chat::CooperativeNode>> cns_;
    std::vector<std::vector<chat::CooperativeNode::ProducerEndpoint>> endpoints_;
    std::vector<std::vector<const void*>> flushEndpointAddresses_;
    // Declared after cns_: reverse destruction tears down all WN coroutine
    // state and mailbox producers before CN/Base ownership is released.
    std::array<std::unique_ptr<chat::DelegatedReader>, 2> delegatedReaders_;
    // contexts_ indexed by [worker + kThreadsPerSocket * owner]; bound by the
    // producer threads and released after each band/round (the constructor
    // never touches them).
    std::vector<std::unique_ptr<chat::WorkingNode::WorkerContext>> contexts_;
    std::size_t lastWritesCompleted_ = 0;
    chat::WorkingNode::FlushStats timedFlushStats_;
    chat::WorkingNodePutProtocolStats timedPutProtocolStats_;
    std::uint64_t timedReplacementTaskCount_ = 0;
    std::uint64_t timedReplacementTasksCompleted_ = 0;
    std::uint64_t timedReplacementTasksFailed_ = 0;
    std::uint64_t timedReplacementMaxTaskNs_ = 0;
    std::uint64_t timedReplacementHelperThreads_ = 0;
    std::uint64_t readStateBaseRecords_ = 0;
    std::uint64_t readStateFrozenRecords_ = 0;
    std::uint64_t readStateActiveRecords_ = 0;
    // Reader-only thread-local contexts (one per owner), bound inside each
    // reader thread body.
    static thread_local std::array<std::unique_ptr<chat::WorkingNode::WorkerContext>, 2>
        readerContexts_;
};

thread_local std::array<std::unique_ptr<chat::WorkingNode::WorkerContext>, 2>
    CurrentSide::readerContexts_;

}  // namespace

int main(int argc, char** argv) {
    try {
        CurrentSide side(argc, argv);
        return side.run();
    } catch (const pw::UsageError& e) {
        std::cerr << "Usage: " << argv[0]
                  << " --phase load|read --load-input ... [--protocol-stats 0|1] [options]\n"
                  << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
