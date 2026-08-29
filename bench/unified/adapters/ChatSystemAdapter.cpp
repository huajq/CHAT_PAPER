#include "ChatSystemAdapter.h"

#include "artpool_olc/ScanReader.h"

#include "chat/base_lane.hpp"
#include "chat/cache_table.hpp"
#include "chat/cooperative_node.hpp"
#include "chat/delegated_reader.hpp"
#include "chat/install_task.hpp"
#include "chat/stable.hpp"
#include "chat/topology.hpp"
#include "chat/working_node.hpp"
#include "flush/flush_storage.hpp"

#include "ChatSystemDelegAdapter.h"

#include <pthread.h>
#include <sched.h>

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace unified_bench {
namespace {

// Paper topology (mirrors makePaperServerShardMap and the paired driver):
// wn_numa {0,4}, cn_numa {1,2,3,5,6,7}; with the defaults wn=2/cn=6 this
// reproduces makePaperServerShardMap() exactly.
enum class SysTopology { kPaper, kSocket44 };

// Runtime topology select. Default reproduces makePaperServerShardMap();
// CHAT_SYS_TOPO=socket44 puts WN on {0,1,4,5} and CN on {2,3,6,7} (two
// nodes per socket each; WN team i pairs with same-socket CN shard i, so
// mailbox round trips stay socket-local at 192+192).
SysTopology sysTopology() {
    static const SysTopology cached = [] {
        const char* env = std::getenv("CHAT_SYS_TOPO");
        return env != nullptr && std::string(env) == "socket44"
                   ? SysTopology::kSocket44
                   : SysTopology::kPaper;
    }();
    return cached;
}

// Comma-separated node id lists for sweep placements, e.g.
// CHAT_SYS_WN_NODES=0,1 CHAT_SYS_CN_NODES=4,5. Empty means the built-in
// paper/socket44 tables.
std::vector<int> parseNodeList(const char* env) {
    std::vector<int> out;
    if (env == nullptr || *env == 0) return out;
    std::string s(env);
    std::size_t pos = 0;
    while (pos <= s.size()) {
        const std::size_t comma = s.find(",", pos);
        const std::string part =
            s.substr(pos, comma == std::string::npos ? comma : comma - pos);
        if (!part.empty()) out.push_back(std::stoi(part));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

const std::vector<int>& workingNumaNodes() {
    static const std::vector<int> kPaper{0, 4};
    static const std::vector<int> kSocket44{0, 1, 4, 5};
    static const std::vector<int> kCustom =
        parseNodeList(std::getenv("CHAT_SYS_WN_NODES"));
    if (!kCustom.empty()) return kCustom;
    return sysTopology() == SysTopology::kSocket44 ? kSocket44 : kPaper;
}

const std::vector<int>& cooperativeNumaNodes() {
    static const std::vector<int> kPaper{1, 2, 3, 5, 6, 7};
    static const std::vector<int> kSocket44{2, 3, 6, 7};
    static const std::vector<int> kCustom =
        parseNodeList(std::getenv("CHAT_SYS_CN_NODES"));
    if (!kCustom.empty()) return kCustom;
    return sysTopology() == SysTopology::kSocket44 ? kSocket44 : kPaper;
}
constexpr std::uint32_t kCnThreadsPerNode = 48;

chat::ShardMap makeShardMap(std::uint32_t wnNodes, std::uint32_t cnNodes,
                            std::uint32_t cnThreadsTotal) {
    if (wnNodes < 1 || wnNodes > workingNumaNodes().size()) {
        throw std::invalid_argument("chat-sys wnNodes exceeds working NUMA map");
    }
    if (cnNodes < 1 || cnNodes > cooperativeNumaNodes().size()) {
        throw std::invalid_argument("chat-sys cnNodes exceeds cooperative NUMA map");
    }
    if (cnNodes < wnNodes) {
        throw std::invalid_argument("chat-sys needs at least one shard per WN");
    }
    // Distribute the consumer budget as evenly as possible; 0 keeps the
    // paper's 48 per CN. Unequal counts weight the ShardMap key bands
    // proportionally (by design).
    const std::uint32_t total =
        cnThreadsTotal == 0 ? kCnThreadsPerNode * cnNodes : cnThreadsTotal;
    if (total < cnNodes) {
        throw std::invalid_argument("chat-sys needs at least one consumer per CN");
    }
    const std::uint32_t base = total / cnNodes;
    const std::uint32_t remainder = total % cnNodes;
    std::vector<chat::ShardPlacement> placements;
    placements.reserve(cnNodes);
    for (std::uint32_t shard = 0; shard < cnNodes; ++shard) {
        const std::uint32_t workingIndex = shard * wnNodes / cnNodes;
        placements.push_back(chat::ShardPlacement{
            chat::ShardId(static_cast<std::uint16_t>(shard)),
            chat::WorkingNodeId(static_cast<std::uint16_t>(workingIndex)),
            chat::CooperativeNodeId(static_cast<std::uint16_t>(shard)),
            chat::EndpointId(static_cast<std::uint16_t>(shard)),
            workingNumaNodes()[workingIndex], cooperativeNumaNodes()[shard],
            base + (shard < remainder ? 1 : 0)});
    }
    return chat::ShardMap(std::move(placements));
}

// Physical cores of a NUMA node first (node*48 + idx), then its SMT
// siblings (384 + node*48 + idx-48); disjoint across nodes by construction.
int cpuOnNode(int numaNode, std::uint32_t index) {
    if (index < 48) {
        return numaNode * 48 + static_cast<int>(index);
    }
    return 384 + numaNode * 48 + static_cast<int>(index - 48);
}

// One WorkerContext for the team WN of this worker thread: the
// WorkerContext contract requires the binding thread to be the using
// thread, and the write path requires one thread to write to one WN (the
// per-thread arena binding is monogamous; see putImpl boundTable_ caching).
struct SysThreadState {
    std::unique_ptr<chat::WorkingNode::WorkerContext> context;
    std::uint32_t team = 0;
    // Delegated-read wave buffers (sized coroutinesPerWorker x
    // batchCapacity in threadInit when the delegated path is enabled).
    std::uint64_t readWindowCounter = 0;
    std::uint64_t dbgDispatchNs = 0;
    std::uint64_t dbgDispatchCount = 0;
    std::uint64_t dbgReadKeys = 0;
    std::uint64_t dbgCallNs = 0;
    std::vector<chat::Key> readWindowKeys;
    std::vector<std::optional<chat::Value>> readWindowResults;
};

std::uint32_t teamBeginOf(std::uint32_t team, std::uint32_t threads,
                          std::uint32_t wnCount) {
    return (team * threads) / wnCount;
}

// Warm-install batch assembly, mirroring the paired driver buildBatch /
// StableSpec / taskFor helpers one to one.
struct StableSpec {
    chat::ShardId shard;
    chat::ArtAnchor anchor;
    std::vector<chat::MaterializedEntry> entries;
};

std::shared_ptr<const chat::FlushBatch> buildWarmBatch(
    chat::GenerationId generation, const std::vector<StableSpec>& specs,
    int numaNode) {
    std::uint64_t entries = 0;
    for (const StableSpec& spec : specs) entries += spec.entries.size();
    chat::FlushBatchBuilder builder(
        chat::StablePayloadFormat::MaterializedKeyTid, generation,
        specs.size(), entries * sizeof(chat::MaterializedEntry), numaNode);
    auto* payload =
        reinterpret_cast<chat::MaterializedEntry*>(builder.payload().data());
    std::uint64_t cursor = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const StableSpec& spec = specs[i];
        for (const chat::MaterializedEntry& entry : spec.entries) {
            payload[cursor++] = entry;
        }
        builder.descriptors()[i] = chat::Stable{
            generation, spec.shard, spec.anchor,
            static_cast<std::uint32_t>(spec.entries.size()),
            (cursor - spec.entries.size()) * sizeof(chat::MaterializedEntry)};
    }
    return builder.finalize();
}

}  // namespace

struct ChatSystemAdapter::Impl {
    explicit Impl(ChatSystemConfig c)
        : cfg(std::move(c)),
          map(makeShardMap(cfg.wnNodes, cfg.cnNodes, cfg.cnThreadsTotal)) {}

    ChatSystemConfig cfg;
    chat::ShardMap map;
    std::vector<std::unique_ptr<chat::WorkingNode>> nodes;
    std::vector<std::unique_ptr<chat::CooperativeNode>> cns;
    std::vector<std::vector<chat::CooperativeNode::ProducerEndpoint>> endpoints;
    std::vector<std::vector<const void*>> flushEndpointAddresses;
    // Declared last so the readers are destroyed first (they reference the
    // WNs and CNs above; framework shutdown still runs stop()/join() on the
    // CNs from ~ChatSystemAdapter before Impl destruction).
    std::vector<std::unique_ptr<chat::DelegatedReader>> delegatedReaders;
    // Dispatch-level cost accounting for the delegated read path: total
    // wall time inside lookupBatch calls, dispatch count and read keys,
    // summed at threadExit (cold path reads only).
    std::atomic<std::uint64_t> dbgDispatchNs{0};
    std::atomic<std::uint64_t> dbgDispatchCount{0};
    std::atomic<std::uint64_t> dbgReadKeys{0};
    std::atomic<std::uint64_t> dbgTeamDispatchNs[2]{{0}, {0}};
    std::atomic<std::uint64_t> dbgTeamReadKeys[2]{{0}, {0}};
    std::atomic<std::uint64_t> dbgCallNsTotal{0};
    // consumerServiceNs() snapshot taken in afterLoadPhases (pre-settle /
    // pre-txn), so read-phase CN busy time = end total - snapshot.
    std::uint64_t dbgCnServiceNsSnapshot = 0;
    std::uint64_t dbgScanSvcNsSnapshot = 0;
    std::uint64_t dbgScanSvcCountSnapshot = 0;
    std::uint64_t dbgScanCompletedSnapshot = 0;
    bool started = false;
    std::uint64_t generationWriteLimit = 0;
    std::uint64_t arenaBytesUsed = 0;
};

ChatSystemAdapter::ChatSystemAdapter(std::string variant,
                                     ChatSystemConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))),
      variant_(std::move(variant)) {
    Impl& w = *impl_;
    // CHAT_SYS_BASE_ARENA_MB overrides the per-CN-consumer base arena (MB);
    // needed for small-domain configs where consumer count x 128MiB cannot
    // hold the base tree (e.g. dom1 WN24+CN24 on a single node).
    if (const char* env = std::getenv("CHAT_SYS_BASE_ARENA_MB")) {
        w.cfg.baseWorkerArenaBytes = std::stoull(env) << 20;
    }
    const std::uint64_t totalKeys = w.cfg.totalLoadKeys;
    // Mirrors the paired driver: 5 M at formal scale, corpus/4 for smoke
    // runs so the rotation pipeline still fires on small loads.
    w.generationWriteLimit =
        totalKeys >= 80000000
            ? 5000000
            : std::max<std::uint64_t>(1000, totalKeys / 4);
    // Ablation override: CHAT_ABL_GEN_LIMIT forces the generation write
    // limit (e.g. a huge value disables rotation entirely, the pure
    // absorption control cell).
    if (const char* env = std::getenv("CHAT_ABL_GEN_LIMIT")) {
        w.generationWriteLimit = std::stoull(env);
    }
    // Mirrors the formal 32 GiB per-generation arena at full scale and
    // shrinks with the load; arenas are NUMA bump arenas, so unused
    // capacity is never touched.
    w.arenaBytesUsed = w.cfg.arenaBytes;
    if (w.arenaBytesUsed == 0) {
        // Size the arena to the generation, not the corpus: a 5M-key
        // generation holds ~1.3-2 GB (256 B/key base + growth garbage +
        // prebuild), so totalKeys x 256 (25.6 GB at 100M) was ~8x
        // overprovisioned and is a direct footprint answer (R2-W3/R3-D3).
        w.arenaBytesUsed =
            std::getenv("CHAT_ABL_GEN_LIMIT") != nullptr
                ? std::max<std::uint64_t>(
                      2ull << 30,
                      std::min<std::uint64_t>(
                          32ull << 30, w.generationWriteLimit * 640))
                : (totalKeys >= 80000000
                       ? w.generationWriteLimit * 640
                       : std::max<std::uint64_t>(2ull << 30,
                                                 std::min<std::uint64_t>(
                                                     32ull << 30,
                                                     totalKeys * 256)));
    }
    w.nodes.resize(w.cfg.wnNodes);
    for (std::uint32_t id = 0; id < w.cfg.wnNodes; ++id) {
        chat::WorkingNodeConfig wcfg;
        wcfg.node = chat::WorkingNodeId(static_cast<std::uint16_t>(id));
        // One worker id per team thread (teams tile the unified threads).
        wcfg.workerCount =
            (w.cfg.threads + w.cfg.wnNodes - 1) / w.cfg.wnNodes;
        wcfg.arenaBytes = static_cast<std::size_t>(w.arenaBytesUsed);
        wcfg.prebuildBytes = static_cast<std::size_t>(w.cfg.prebuildBytes);
        wcfg.generationWriteLimit = w.generationWriteLimit;
        // Ablation: CHAT_SKEL_POOL_COPIES=0 disables skeleton-pool reuse
        // (the generation-carried frontier); the rotation then always
        // rebuilds the routing structure inline.
        if (const char* env = std::getenv("CHAT_SKEL_POOL_COPIES")) {
            wcfg.skeletonPoolCopies =
                static_cast<std::size_t>(std::stoull(env));
        }
        wcfg.rotationThreshold = w.generationWriteLimit - 1;
        w.nodes[id] = std::make_unique<chat::WorkingNode>(w.map, wcfg);
    }
    const std::size_t shardCount = w.map.shardCount();
    w.cns.resize(shardCount);
    w.endpoints.resize(shardCount);
    w.flushEndpointAddresses.reserve(shardCount);
    for (std::uint32_t shard = 0; shard < shardCount; ++shard) {
        const chat::ShardPlacement& placement =
            w.map.placement(chat::ShardId(static_cast<std::uint16_t>(shard)));
        chat::CooperativeNodeConfig ccfg;
        ccfg.node = placement.cooperativeNode;
        ccfg.ringCapacity = static_cast<std::size_t>(w.cfg.ringCapacity);
        ccfg.baseWorkerArenaBytes =
            static_cast<std::size_t>(w.cfg.baseWorkerArenaBytes);
        if (w.cfg.delegatedRead) {
            // Mailbox depth: total slots over total lanes, clamped to the
            // 4-wide lane array; 2 preserves the measured bank mapping.
            std::uint64_t totalLanes = 0;
            for (std::uint32_t s = 0; s < w.map.shardCount(); ++s) {
                totalLanes += w.map
                                  .placement(chat::ShardId(
                                      static_cast<std::uint16_t>(s)))
                                  .cooperativeThreadCount;
            }
            const std::uint64_t totalSlots =
                static_cast<std::uint64_t>(w.nodes.size()) *
                ((w.cfg.threads + w.cfg.wnNodes - 1) / w.cfg.wnNodes) *
                w.cfg.readCoroutinesPerWorker;
            const std::uint64_t need =
                totalLanes == 0 ? 2 : (totalSlots + totalLanes - 1) / totalLanes;
            ccfg.maxReadSlotsPerLane =
                static_cast<std::size_t>(std::min<std::uint64_t>(
                    4, std::max<std::uint64_t>(2, need)));
        }
        // A CN sharing its base NUMA node with a WN team must start its
        // consumers past the workers of that team, not on top of them
        // (the single-domain placement puts WN and CN on the same node).
        const auto& wnNodes = workingNumaNodes();
        const bool sharesWnNode =
            std::find(wnNodes.begin(), wnNodes.end(),
                      placement.baseNumaNode) != wnNodes.end();
        const std::uint32_t cpuOffset =
            sharesWnNode
                ? (w.cfg.threads + w.cfg.wnNodes - 1) / w.cfg.wnNodes
                : 0;
        ccfg.consumerPhysicalCpus.reserve(placement.cooperativeThreadCount);
        for (std::uint32_t k = 0; k < placement.cooperativeThreadCount; ++k) {
            ccfg.consumerPhysicalCpus.push_back(
                cpuOnNode(placement.baseNumaNode, cpuOffset + k));
        }
        const std::uint32_t owner = placement.workingNode.value();
        w.cns[shard] =
            std::make_unique<chat::CooperativeNode>(w.map, ccfg,
                                                    *w.nodes[owner]);
        w.endpoints[shard].reserve(w.cns[shard]->transportLaneCount());
        for (std::size_t lane = 0; lane < w.cns[shard]->transportLaneCount();
             ++lane) {
            w.endpoints[shard].push_back(w.cns[shard]->bindProducer());
        }
    }
    std::vector<const chat::CooperativeNode*> registry(shardCount);
    for (std::size_t i = 0; i < shardCount; ++i) {
        registry[i] = w.cns[i].get();
    }
    for (auto& node : w.nodes) {
        node->configureReadRegistry(registry);
    }
    for (std::uint32_t wn = 0; wn < w.cfg.wnNodes; ++wn) {
        std::vector<chat::WorkingNode::FlushTargetConfig> targets;
        for (std::uint32_t shard = 0; shard < shardCount; ++shard) {
            const chat::ShardPlacement& placement =
                w.map.placement(chat::ShardId(static_cast<std::uint16_t>(shard)));
            if (placement.workingNode.value() != wn) continue;
            std::vector<const void*> addresses;
            addresses.reserve(w.endpoints[shard].size());
            for (const auto& endpoint : w.endpoints[shard]) {
                addresses.push_back(static_cast<const void*>(&endpoint));
            }
            w.flushEndpointAddresses.push_back(std::move(addresses));
            targets.push_back(
                {w.cns[shard].get(), w.flushEndpointAddresses.back()});
        }
        w.nodes[wn]->configureFlushTargets(targets);
    }
    // Delegated readers configure against Constructed CNs (bindReadSlot and
    // configureBaseReadDirectory both require the pre-start state); the
    // consumers are spawned later by startCooperative().
    if (w.cfg.delegatedRead) {
        chat::DelegatedReadConfig rcfg;
        rcfg.coroutinesPerWorker = w.cfg.readCoroutinesPerWorker;
        rcfg.batchCapacity = w.cfg.readBatchCapacity;
        rcfg.mode = chat::ReadPathMode::Delegated;
        w.delegatedReaders.resize(w.cfg.wnNodes);
        for (std::uint32_t i = 0; i < w.cfg.wnNodes; ++i) {
            w.delegatedReaders[i] =
                std::make_unique<chat::DelegatedReader>(*w.nodes[i]);
            w.delegatedReaders[i]->configure(rcfg, registry);
        }
    }
}

ChatSystemAdapter::~ChatSystemAdapter() {
    if (impl_ == nullptr) return;
    for (auto& cn : impl_->cns) {
        if (cn) cn->stop();
    }
    for (auto& cn : impl_->cns) {
        if (cn) cn->join();
    }
}

void ChatSystemAdapter::startCooperative(int) {
    if (impl_->started) return;
    for (auto& cn : impl_->cns) {
        cn->start();
    }
    impl_->started = true;
}

void ChatSystemAdapter::warmupBulk(const Op* ops, std::size_t count) {
    if (count == 0) return;
    Impl& w = *impl_;
    auto installOne = [&](std::size_t cnIndex, chat::GenerationId generation,
                          const std::vector<StableSpec>& specs, int numaNode) {
        auto batch = buildWarmBatch(generation, specs, numaNode);
        chat::CooperativeNode& cn = *w.cns[cnIndex];
        cn.openGeneration(generation, batch->stables());
        for (std::uint32_t i = 0; i < batch->stables().size(); ++i) {
            const chat::Stable& stable = batch->stables()[i];
            chat::InstallTask task;
            task.batch = batch;
            task.stable_index = i;
            task.generation = stable.generation;
            task.shard = stable.shard;
            task.cooperative_node = cn.node();
            task.anchor = stable.anchor;
            task.sequence = i;
            auto& endpoint =
                w.endpoints[cnIndex][i % w.endpoints[cnIndex].size()];
            for (;;) {
                const chat::EnqueueResult result =
                    endpoint.enqueueInstall(std::move(task));
                if (result == chat::EnqueueResult::Accepted) break;
                if (result != chat::EnqueueResult::RejectedQueueFull) {
                    throw std::runtime_error(
                        "chat-sys warm install enqueue rejected");
                }
                _mm_pause();
            }
        }
        cn.closeGeneration(generation);
        const chat::DrainResult report = cn.drainGeneration(generation);
        if (report.status != chat::DrainStatus::Completed) {
            throw std::runtime_error("chat-sys warm install drain failed: " +
                                     report.firstError);
        }
    };
    // Mirrors installWarmBase, but processes the whole warmup in ONE pass
    // per CN: every anchor band then arrives as a single stable and the
    // structural install builds each anchor subtree right-sized in one
    // graft. (The previous 5M chunking grafted every band ~16 times and
    // left ~1 GB of grow corpses in the base arenas.) Transient cost is
    // bounded by the corpus (grouped keys + one batch payload, ~2x16 B/key).
    const std::size_t chunkLimit = 5000000;
    std::vector<chat::GenerationId> generations(w.cns.size(), 2000);
    for (std::size_t begin = 0; begin < count; begin += chunkLimit) {
        const std::size_t end = std::min(count, begin + chunkLimit);
        std::vector<std::map<std::pair<std::uint8_t, std::uint8_t>,
                             std::vector<chat::MaterializedEntry>>>
            grouped(w.cns.size());
        for (std::size_t i = begin; i < end; ++i) {
            const std::uint64_t key = ops[i].key;
            const auto& p = w.map.route(key);
            const std::pair<std::uint8_t, std::uint8_t> anchor{
                static_cast<std::uint8_t>(key >> 56),
                static_cast<std::uint8_t>(key >> 48)};
            grouped[p.cooperativeNode.value()][anchor].push_back({key, key});
        }
        for (std::size_t cnId = 0; cnId < grouped.size(); ++cnId) {
            if (grouped[cnId].empty()) continue;
            std::vector<StableSpec> specs;
            for (auto& [anchor, entries] : grouped[cnId]) {
                std::sort(entries.begin(), entries.end(),
                          [](const auto& a, const auto& b) {
                              return a.key < b.key;
                          });
                const std::uint64_t key = (std::uint64_t{anchor.first} << 56) |
                                          (std::uint64_t{anchor.second} << 48);
                specs.push_back({w.map.route(key).shard,
                                 {anchor.first, anchor.second},
                                 std::move(entries)});
            }
            const int numa =
                w.map.placement(chat::ShardId(static_cast<std::uint16_t>(cnId)))
                    .baseNumaNode;
            installOne(cnId, generations[cnId]++, specs, numa);
        }
    }
}

void ChatSystemAdapter::afterLoadPhases() {
    for (auto& node : impl_->nodes) {
        node->finishPendingFlush();
    }
    std::uint64_t total = 0;
    std::uint64_t scanNs = 0, scanCnt = 0, scanDone = 0;
    for (const auto& cn : impl_->cns) {
        total += cn->consumerServiceNs();
        const auto s = cn->delegatedReadStats();
        scanNs += s.scanSvcNs;
        scanCnt += s.scanSvcCount;
        scanDone += s.scanCompleted;
    }
    impl_->dbgCnServiceNsSnapshot = total;
    impl_->dbgScanSvcNsSnapshot = scanNs;
    impl_->dbgScanSvcCountSnapshot = scanCnt;
    impl_->dbgScanCompletedSnapshot = scanDone;
}

void ChatSystemAdapter::pinWorker(int threadId) {
    const std::uint32_t threads = impl_->cfg.threads;
    const std::uint32_t wnCount = impl_->cfg.wnNodes;
    const std::uint32_t t = static_cast<std::uint32_t>(threadId);
    const std::uint32_t team = (t * wnCount) / threads;
    const std::uint32_t teamBegin = (team * threads) / wnCount;
    const std::uint32_t index = t - teamBegin;
    const int cpu = cpuOnNode(workingNumaNodes()[team], index);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

void ChatSystemAdapter::threadInit(ThreadCtx& ctx) {
    auto* state = new SysThreadState();
    try {
        state->team = teamForThread(ctx.threadId);
        const std::uint32_t worker =
            static_cast<std::uint32_t>(ctx.threadId) -
            teamBeginOf(state->team, impl_->cfg.threads, impl_->cfg.wnNodes);
        state->context = std::make_unique<chat::WorkingNode::WorkerContext>(
            impl_->nodes[state->team]->bindWorker(worker));
        if (impl_->cfg.delegatedRead) {
            impl_->delegatedReaders[state->team]->prepareWorker(*state->context);
            // One dispatch pipelines 32 mailbox waves per coroutine before
            // its final drain, exactly the paired driver's
            // kMailboxWavesPerDispatch=32 shape. Per-key latency is then
            // the completion time of the key's dispatch window (32-wave
            // granularity), sampled at the engine-wide 1/16 rate.
            state->readWindowKeys.reserve(
                impl_->cfg.readCoroutinesPerWorker * impl_->cfg.readBatchCapacity * 32);
            state->readWindowResults.resize(
                impl_->cfg.readCoroutinesPerWorker * impl_->cfg.readBatchCapacity * 32);
        }
    } catch (...) {
        delete state;
        throw;
    }
    ctx.opaque = state;
}

// CHAT_SCAN_TIMING per-thread scan segment accumulators (env-gated).
struct ScanTiming {
    std::uint64_t scans = 0;
    std::uint64_t captureNs = 0;
    std::uint64_t scanANs = 0;
    std::uint64_t scanFNs = 0;
    std::uint64_t scanBNs = 0;
    std::uint64_t mergeNs = 0;
    std::uint64_t refills = 0;
    std::uint64_t pages = 0;
    std::uint64_t aSeeks = 0;
    std::uint64_t aNodes = 0;
    std::uint64_t bSeeks = 0;
    std::uint64_t bNodes = 0;
    std::uint64_t bSeekNs = 0;
    std::uint64_t bWalkNs = 0;
    std::uint64_t aRetryBlown = 0;
    std::uint64_t delegWaitNs = 0;
    std::uint64_t delegWaitCount = 0;
    std::uint64_t mbWaitCount = 0;
    std::uint64_t mbWaitNs = 0;
};
thread_local ScanTiming g_scanTiming;
const bool kScanTiming = getenv("CHAT_SCAN_TIMING") != nullptr;
inline long long scanNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void ChatSystemAdapter::threadExit(ThreadCtx& ctx) {
    if (kScanTiming && g_scanTiming.scans != 0) {
        const ScanTiming& t = g_scanTiming;
        std::fprintf(stderr,
                     "[scan-timing] tid=%d scans=%llu pages=%llu refills=%llu "
                     "capture=%.1fus A=%.1fus F=%.1fus B=%.1fus merge=%.1fus "
                     "aSeeks=%llu aNodes=%llu bSeeks=%llu bNodes=%llu "
                     "aBlown=%llu wave=%.1fus waveN=%llu bSeek=%.1fus bWalk=%.1fus\n",
                     ctx.threadId, (unsigned long long)t.scans,
                     (unsigned long long)t.pages,
                     (unsigned long long)t.refills, t.captureNs / 1e3,
                     t.scanANs / 1e3, t.scanFNs / 1e3, t.scanBNs / 1e3,
                     t.mergeNs / 1e3,                     (unsigned long long)t.aSeeks,
                     (unsigned long long)t.aNodes,
                     (unsigned long long)t.bSeeks,
                     (unsigned long long)t.bNodes,
                     (unsigned long long)t.aRetryBlown, t.mbWaitNs / 1e3,
                     (unsigned long long)t.mbWaitCount, t.bSeekNs / 1e3,
                     t.bWalkNs / 1e3);
    }
    SysThreadState* state = static_cast<SysThreadState*>(ctx.opaque);
    if (state != nullptr && impl_->cfg.delegatedRead) {
        impl_->dbgDispatchNs.fetch_add(state->dbgDispatchNs,
                                       std::memory_order_relaxed);
        impl_->dbgDispatchCount.fetch_add(state->dbgDispatchCount,
                                          std::memory_order_relaxed);
        impl_->dbgReadKeys.fetch_add(state->dbgReadKeys,
                                     std::memory_order_relaxed);
        impl_->dbgCallNsTotal.fetch_add(state->dbgCallNs,
                                        std::memory_order_relaxed);
        if (state->team < 2) {
            impl_->dbgTeamDispatchNs[state->team].fetch_add(
                state->dbgDispatchNs, std::memory_order_relaxed);
            impl_->dbgTeamReadKeys[state->team].fetch_add(
                state->dbgReadKeys, std::memory_order_relaxed);
        }
    }
    delete state;
    ctx.opaque = nullptr;
}

std::uint32_t ChatSystemAdapter::teamCount() const {
    return impl_->cfg.wnNodes;
}

std::uint32_t ChatSystemAdapter::teamForThread(int threadId) const {
    return (static_cast<std::uint32_t>(threadId) * impl_->cfg.wnNodes) /
           impl_->cfg.threads;
}

std::uint32_t ChatSystemAdapter::teamForKey(std::uint64_t key) const {
    return impl_->map.route(key).workingNode.value();
}

int ChatSystemAdapter::teamNumaNode(std::uint32_t team) const {
    return workingNumaNodes().at(team);
}

bool ChatSystemAdapter::ownsKey(std::uint64_t key, std::uint32_t team) const {
    return impl_->map.route(key).workingNode.value() == team;
}

bool ChatSystemAdapter::insert(std::uint64_t key, std::uint64_t value,
                               ThreadCtx& ctx) {
    SysThreadState* state = static_cast<SysThreadState*>(ctx.opaque);
    const std::uint32_t owner = impl_->map.route(key).workingNode.value();
    const chat::PutStatus status =
        impl_->nodes[owner]->put(static_cast<chat::Key>(key),
                                 static_cast<chat::Value>(value),
                                 *state->context);
    if (status != chat::PutStatus::Stored &&
        status != chat::PutStatus::StoredRotationSuggested) {
        // ForeignKey means the routing above diverged from the WN shard
        // ownership: an assembly bug, never a data condition.
        throw std::runtime_error(
            "chat-sys put returned unexpected status " +
            std::to_string(static_cast<int>(status)));
    }
    return true;
}

bool ChatSystemAdapter::read(std::uint64_t key, std::uint64_t& valueOut,
                             ThreadCtx& ctx) {
    SysThreadState* state = static_cast<SysThreadState*>(ctx.opaque);
    const std::uint32_t owner = impl_->map.route(key).workingNode.value();
    const auto result = impl_->nodes[owner]->lookupDirect(
        static_cast<chat::Key>(key), *state->context);
    if (!result.has_value()) {
        return false;
    }
    valueOut = *result;
    return true;
}

namespace {

// CHAT_SCAN_VERIFY self-check: recomputes the page's expected content as
// the plain union of full per-source scans over the SAME captured view and
// compares it against the floor-merge output. Deterministic (same pinned
// view), so any mismatch is a real merge defect. Returns true on mismatch.
bool scanVerifyPage(const chat::CacheTable* active,
                    const chat::CacheTable* frozen,
                    const chat::BaseLane* lane, std::uint64_t start,
                    const std::uint64_t* merged, std::uint64_t mergedCount) {
    constexpr std::size_t kCap = 2048;
    if (mergedCount == 0 || mergedCount > kCap) return false;  // unchecked
    ARTPOOL_OLC::LeafEntry uA[kCap], uF[kCap], uB[kCap];
    const ARTPOOL_OLC::ScanResult sa =
        ARTPOOL_OLC::scanRange(active->tree(), start, uA, kCap);
    const ARTPOOL_OLC::ScanResult sf =
        frozen != nullptr
            ? ARTPOOL_OLC::scanRange(frozen->tree(), start, uF, kCap)
            : ARTPOOL_OLC::ScanResult{};
    const ARTPOOL_OLC::ScanResult sb =
        ARTPOOL_OLC::scanRange(lane->tree(), start, uB, kCap);
    if (sa.status != ARTPOOL_OLC::ScanStatus::Complete ||
        sf.status != ARTPOOL_OLC::ScanStatus::Complete ||
        sb.status != ARTPOOL_OLC::ScanStatus::Complete) {
        return false;  // sources longer than the cap: page not checkable
    }
    // Only keys < the page's last key plus that key itself are compared.
    const std::uint64_t hi = merged[mergedCount - 1];
    auto unionInto = [&](std::uint64_t* dst, std::size_t& dn) {
        dn = 0;
        std::size_t ia = 0, ifz = 0, ib = 0;
        for (;;) {
            const std::uint64_t kA =
                ia < sa.count ? uA[ia].key : ~std::uint64_t{0};
            const std::uint64_t kF =
                ifz < sf.count ? uF[ifz].key : ~std::uint64_t{0};
            const std::uint64_t kB =
                ib < sb.count ? uB[ib].key : ~std::uint64_t{0};
            const std::uint64_t k = std::min(kA, std::min(kF, kB));
            if (k == ~std::uint64_t{0} || k > hi) break;
            dst[dn++] = k;
            if (kA == k) ++ia;
            if (kF == k) ++ifz;
            if (kB == k) ++ib;
        }
    };
    std::uint64_t u1[2048], u2[2048];
    std::size_t n1 = 0, n2 = 0;
    unionInto(u1, n1);
    unionInto(u2, n2);
    const bool unstable =
        n1 != n2 || std::memcmp(u1, u2, n1 * sizeof(std::uint64_t)) != 0;
    bool mismatch = false;
    if (unstable) {
        // The live sources changed between the two recomputes (concurrent
        // CN grafts or writes): the page cannot be checked deterministically.
        return false;
    }
    if (n1 != mergedCount || std::memcmp(u1, merged,
                                         n1 * sizeof(std::uint64_t)) != 0) {
        mismatch = true;
        std::size_t im = 0;
        while (im < n1 && im < mergedCount && u1[im] == merged[im]) ++im;
        std::fprintf(stderr,
                     "[scan-verify] MISMATCH start=%llu merged=%llu (im=%zu)\n",
                     (unsigned long long)start,
                     (unsigned long long)mergedCount, im);
    }
    return mismatch;
}

}  // namespace

namespace {

// Root-slot probe for a sparse source: when the result window shares one
// first byte (the common case for short scans on a dense Base), every
// in-range key of the source must live under the root slot at that byte.
// A Null slot means the source contributes nothing in-window and its
// whole capped walk is skipped; an inline leaf IS the only possible
// contribution (byte-indexed root, one slot per byte). Only the frontier
// N256 root (prefixLen == 0) is probed this way; anything else falls
// back to the normal capped scanRange.
ARTPOOL_OLC::ScanResult probeSparseSource(const ARTPOOL_OLC::Tree& tree,
                                          std::uint64_t start,
                                          std::uint64_t cap,
                                          ARTPOOL_OLC::LeafEntry* buf,
                                          std::size_t want,
                                          bool windowSingleByte) {
    ARTPOOL_OLC::ScanResult r;
    const ARTPOOL_OLC::N* root = tree.rootNode();
    if (windowSingleByte && root != nullptr &&
        root->getType() == ARTPOOL_OLC::NTypes::N256 &&
        root->getPrefixLength() == 0) {
        const auto* n256 = static_cast<const ARTPOOL_OLC::N256*>(root);
        ARTPOOL_OLC::InlineChildSlot slot;
        bool ok = false;
        for (std::uint32_t retry = 0; retry < 8; ++retry) {
            slot = ARTPOOL_OLC::loadSlotLight(
                n256->children[start >> 56]);
            if (slot.kind() != ARTPOOL_OLC::SlotKind::Malformed) {
                ok = true;
                break;
            }
        }
        if (ok && slot.kind() == ARTPOOL_OLC::SlotKind::Null) {
            r.status = ARTPOOL_OLC::ScanStatus::Complete;
            return r;
        }
        if (ok && slot.kind() == ARTPOOL_OLC::SlotKind::InlineLeaf) {
            const ARTPOOL_OLC::InlineLeaf lf = slot.decodeInlineLeaf();
            if (lf.key >= start && lf.key < cap) {
                buf[0] = ARTPOOL_OLC::LeafEntry{lf.key, lf.value};
                r.count = 1;
            }
            // The leaf (or its absence) is the entire in-window content:
            // any other key with this first byte would have forced an
            // internal child at this slot instead.
            r.status = ARTPOOL_OLC::ScanStatus::Complete;
            return r;
        }
        // Internal child (or an unreadable slot): normal capped scan.
    }
    return ARTPOOL_OLC::scanRange(tree, start, buf, want, 16, nullptr, cap);
}

}  // namespace

std::uint64_t ChatSystemAdapter::scan(std::uint64_t lowKey, int count,
                                      std::uint64_t* out, ThreadCtx& ctx) {
    if (count <= 0 || out == nullptr) return 0;
    auto* state = static_cast<SysThreadState*>(ctx.opaque);
    const std::uint32_t team = state->team;
    const auto& map = impl_->nodes[team]->shardMap();
    if (map.route(lowKey).workingNode != impl_->nodes[team]->node()) {
        throw std::invalid_argument("scan start key routes to a different WN");
    }
    chat::WorkingNode& wn = *impl_->nodes[team];
    const chat::BaseLane* lane =
        impl_->cns[team]->laneForTesting(
            chat::ShardId(static_cast<std::uint16_t>(team)));
    if (lane == nullptr) {
        throw std::logic_error("scan: no Base lane for this shard");
    }

    // Keys materialized per captured view; the view is released after each
    // page so acknowledgement/rotation never waits on a scan for longer.
    constexpr std::size_t kPage = 512;
    ARTPOOL_OLC::LeafEntry bufA[kPage];
    ARTPOOL_OLC::LeafEntry bufF[kPage];
    ARTPOOL_OLC::LeafEntry bufB[kPage];

    std::uint64_t written = 0;
    std::uint64_t start = lowKey;
    while (written < static_cast<std::uint64_t>(count)) {
        const std::uint64_t pageBegin = written;
        // Capture one short-lived view. Both sources use per-worker pins;
        // acknowledgement unpublishes first and waits for these pins, so no
        // shared mutex or lease-count RMW is needed on the scan hot path.
        const chat::CacheTable* active = nullptr;
        const chat::CacheTable* frozen = nullptr;
        const long long tCap0 = kScanTiming ? scanNowNs() : 0;
        for (;;) {
            wn.releasePin(*state->context);
            frozen = wn.pinFrozenForScan(*state->context);
            active = wn.pinActiveForScan(*state->context);
            if (active == nullptr) {
                if (frozen != nullptr) wn.releaseFrozenForScan(*state->context);
                continue;
            }
            if (frozen != nullptr) {
                if (frozen->generation() + 1 == active->generation()) {
                    break;
                }
            } else {
                // No leasable frozen. A frozen table that is still Closing
                // (published but not yet markFrozen) is not installed in
                // Base yet, so scanning Active+Base would skip its keys:
                // accept the no-frozen capture only when no frozen exists.
                if (wn.frozenForTesting() == nullptr) {
                    break;
                }
            }
            if (frozen != nullptr) wn.releaseFrozenForScan(*state->context);
            wn.releasePin(*state->context);
            active = nullptr;
            frozen = nullptr;
            // Closing is transient: wait for a consistent view instead of
            // returning a false empty scan during generation rotation.
            _mm_pause();
        }
        if (kScanTiming) {
            g_scanTiming.captureNs += scanNowNs() - tCap0;
            ++g_scanTiming.pages;
        }

        // Floor-bounded three-way merge with per-source refill: a key may
        // be emitted only below every source's next possible key, and a
        // source exhausted below that floor is refilled first -- the merge
        // never emits past an unfetched boundary. Cross-source dedup
        // advances all cursors (priority Active > Frozen > Base; the bench
        // stores identity values, so emitting keys is enough).
        const std::size_t want =
            std::min(kPage,
                     static_cast<std::size_t>(
                         static_cast<std::uint64_t>(count) - written));
        // Base first: its page end bounds the merge floor anyway, so the
        // sparse Active/Frozen trees are scanned with that key as a hard
        // endExclusive -- otherwise a sparse source walks ~100 nodes per
        // scan collecting candidates the merge can never use.
        long long tS = kScanTiming ? scanNowNs() : 0;
        ARTPOOL_OLC::ScanStats stb;
        ARTPOOL_OLC::ScanResult rb =
            ARTPOOL_OLC::scanRange(lane->tree(), start, bufB, want, 16,
                                   kScanTiming ? &stb : nullptr);
        if (kScanTiming) {
            g_scanTiming.scanBNs += scanNowNs() - tS;
            g_scanTiming.bSeeks += stb.seeksUsed;
            g_scanTiming.bNodes += stb.nodesVisited;
            g_scanTiming.bSeekNs += stb.seekNs;
            g_scanTiming.bWalkNs += stb.walkNs;
            tS = scanNowNs();
        }
        const std::uint64_t cap =
            rb.status == ARTPOOL_OLC::ScanStatus::Complete
                ? ~std::uint64_t{0}
                : rb.resumeKey;
        // Result-window single-byte check: the probe below only applies
        // when every in-range key shares the first byte.
        const bool windowSingleByte =
            cap != ~std::uint64_t{0} &&
            ((start >> 56) == ((cap - 1) >> 56));
        ARTPOOL_OLC::ScanStats sta;
        const bool kProbeA = !kScanTiming;
        ARTPOOL_OLC::ScanResult ra =
            kProbeA
                ? probeSparseSource(active->tree(), start, cap, bufA, want,
                                    windowSingleByte)
                : ARTPOOL_OLC::scanRange(active->tree(), start, bufA, want,
                                         16, &sta, cap);
        if (kScanTiming) {
            g_scanTiming.scanANs += scanNowNs() - tS;
            g_scanTiming.aSeeks += sta.seeksUsed;
            g_scanTiming.aNodes += sta.nodesVisited;
            tS = scanNowNs();
        }
        ARTPOOL_OLC::ScanResult rf =
            frozen != nullptr
                ? probeSparseSource(frozen->tree(), start, cap, bufF, want,
                                    windowSingleByte)
                : ARTPOOL_OLC::ScanResult{};
        if (kScanTiming) {
            g_scanTiming.scanFNs += scanNowNs() - tS;
            tS = scanNowNs();
        }

        bool retryBlown =
            ra.status == ARTPOOL_OLC::ScanStatus::RetryExhausted ||
            rf.status == ARTPOOL_OLC::ScanStatus::RetryExhausted ||
            rb.status == ARTPOOL_OLC::ScanStatus::RetryExhausted;

        std::size_t ia = 0, ifz = 0, ib = 0;
        std::uint64_t lastKey = 0;
        const long long tMer0 = kScanTiming ? scanNowNs() : 0;
        while (!retryBlown &&
               written < static_cast<std::uint64_t>(count) &&
               written - pageBegin < kPage) {
            const std::uint64_t inf = ~std::uint64_t{0};
            const std::uint64_t nA =
                ia < ra.count
                    ? bufA[ia].key
                    : (ra.status == ARTPOOL_OLC::ScanStatus::Complete
                           ? inf
                           : ra.resumeKey);
            const std::uint64_t nF =
                ifz < rf.count
                    ? bufF[ifz].key
                    : (frozen == nullptr ||
                               rf.status == ARTPOOL_OLC::ScanStatus::Complete
                           ? inf
                           : rf.resumeKey);
            const std::uint64_t nB =
                ib < rb.count
                    ? bufB[ib].key
                    : (rb.status == ARTPOOL_OLC::ScanStatus::Complete
                           ? inf
                           : rb.resumeKey);
            const std::uint64_t floor = std::min(nA, std::min(nF, nB));
            if (floor == inf) break;  // all sources complete and drained
            if (floor == cap) break;  // Base page end: this capture is done

            // A source exhausted exactly at the floor may hold a key equal
            // to it: refill before emitting anything at the floor.
            bool refilled = false;
            if (ia == ra.count &&
                ra.status != ARTPOOL_OLC::ScanStatus::Complete &&
                nA == floor) {
                ra = ARTPOOL_OLC::scanRange(active->tree(), floor, bufA,
                                            want, 16, nullptr, cap);
                ia = 0;
                refilled = true;
            } else if (frozen != nullptr && ifz == rf.count &&
                       rf.status != ARTPOOL_OLC::ScanStatus::Complete &&
                       nF == floor) {
                rf = ARTPOOL_OLC::scanRange(frozen->tree(), floor, bufF,
                                            want, 16, nullptr, cap);
                ifz = 0;
                refilled = true;
            } else if (ib == rb.count &&
                       rb.status != ARTPOOL_OLC::ScanStatus::Complete &&
                       nB == floor) {
                rb = ARTPOOL_OLC::scanRange(lane->tree(), floor, bufB,
                                            want);
                ib = 0;
                refilled = true;
            }
            if (refilled) {
                if (kScanTiming) ++g_scanTiming.refills;
                retryBlown =
                    ra.status == ARTPOOL_OLC::ScanStatus::RetryExhausted ||
                    rf.status == ARTPOOL_OLC::ScanStatus::RetryExhausted ||
                    rb.status == ARTPOOL_OLC::ScanStatus::RetryExhausted;
                continue;
            }

            const std::uint64_t k = floor;
            out[written++] = k;
            lastKey = k;
            if (ia < ra.count && bufA[ia].key == k) ++ia;
            if (ifz < rf.count && bufF[ifz].key == k) ++ifz;
            if (ib < rb.count && bufB[ib].key == k) ++ib;
        }

        if (kScanTiming) {
            g_scanTiming.mergeNs += scanNowNs() - tMer0;
            ++g_scanTiming.scans;
            if (ra.status == ARTPOOL_OLC::ScanStatus::RetryExhausted) {
                ++g_scanTiming.aRetryBlown;
            }
        }
        static const bool kVerifyScan = getenv("CHAT_SCAN_VERIFY") != nullptr;
        if (kVerifyScan && written > pageBegin) {
            scanVerifyPage(active, frozen, lane, start, out + pageBegin,
                           written - pageBegin);
        }

        if (frozen != nullptr) wn.releaseFrozenForScan(*state->context);
        wn.releasePin(*state->context);

        if (retryBlown) break;  // write pressure: end with finalized prefix
        if (written == pageBegin) break;  // no progress: defensive stop
        if (written == static_cast<std::uint64_t>(count)) break;
        const bool aMore =
            ia < ra.count || ra.status != ARTPOOL_OLC::ScanStatus::Complete;
        const bool fMore =
            frozen != nullptr &&
            (ifz < rf.count ||
             rf.status != ARTPOOL_OLC::ScanStatus::Complete);
        const bool bMore =
            ib < rb.count || rb.status != ARTPOOL_OLC::ScanStatus::Complete;
        if (!aMore && !fMore && !bMore) break;
        start = lastKey + 1;
    }
    return written;
}

std::uint64_t ChatSystemAdapter::memoryFootprint() const {
    std::uint64_t total = 0;
    for (const auto& node : impl_->nodes) {
        if (const chat::CacheTable* active = node->activeForTesting()) {
            total += static_cast<std::uint64_t>(active->arenaStats().used);
        }
        if (const chat::CacheTable* frozen = node->frozenForTesting()) {
            total += static_cast<std::uint64_t>(frozen->arenaStats().used);
        }
    }
    for (std::size_t shard = 0; shard < impl_->cns.size(); ++shard) {
        const chat::BaseLane* lane = impl_->cns[shard]->laneForTesting(
            chat::ShardId(static_cast<std::uint16_t>(shard)));
        if (lane != nullptr) {
            total += static_cast<std::uint64_t>(lane->arenaStats().used);
        }
    }
    return total;
}

std::string ChatSystemAdapter::pipelineStatsJson() const {
    chat::WorkingNode::FlushStats sum;
    for (const auto& node : impl_->nodes) {
        const auto stats = node->flushStats();
        sum.lastFlushedGeneration =
            std::max(sum.lastFlushedGeneration, stats.lastFlushedGeneration);
        sum.entriesFlushed += stats.entriesFlushed;
        sum.stablesFlushed += stats.stablesFlushed;
        sum.inlineClaims += stats.inlineClaims;
        sum.inlineClaimTasks += stats.inlineClaimTasks;
        sum.inlineClaimNs += stats.inlineClaimNs;
        sum.lanesUsed += stats.lanesUsed;
        sum.slabPoolHits += stats.slabPoolHits;
        sum.slabPoolMisses += stats.slabPoolMisses;
        sum.flushCycles += stats.flushCycles;
        sum.rotationNs += stats.rotationNs;
        sum.replacementBuildNs += stats.replacementBuildNs;
        sum.stateCloseNs += stats.stateCloseNs;
        sum.activePublishNs += stats.activePublishNs;
        sum.quiescenceNs += stats.quiescenceNs;
        sum.serializeStartDelayNs += stats.serializeStartDelayNs;
        sum.rotationInFlightNs += stats.rotationInFlightNs;
        sum.serializeInFlightNs += stats.serializeInFlightNs;
        sum.writerReleaseNs += stats.writerReleaseNs;
        sum.serializeBackgroundNs += stats.serializeBackgroundNs;
        sum.cnInstallStartDelayNs += stats.cnInstallStartDelayNs;
        sum.serializePass1Ns += stats.serializePass1Ns;
        sum.serializePass2Ns += stats.serializePass2Ns;
        sum.serializeTasks += stats.serializeTasks;
        sum.serializeSegments += stats.serializeSegments;
        sum.segmentReservedEntries += stats.segmentReservedEntries;
        sum.segmentUsedEntries += stats.segmentUsedEntries;
        sum.serializeWallNs += stats.serializeWallNs;
        sum.batchBuildNs += stats.batchBuildNs;
        sum.enqueueNs += stats.enqueueNs;
        sum.drainAckNs += stats.drainAckNs;
        sum.drainResolutionWaitNs += stats.drainResolutionWaitNs;
        sum.ackGraceNs += stats.ackGraceNs;
        sum.drainInCycleNs += stats.drainInCycleNs;
        sum.drainFinalNs += stats.drainFinalNs;
        sum.ackGraceSpinNs += stats.ackGraceSpinNs;
        sum.ackSkeletonRetireNs += stats.ackSkeletonRetireNs;
        sum.ackOwnerResetNs += stats.ackOwnerResetNs;
        sum.replacementTaskCount += stats.replacementTaskCount;
        sum.replacementTasksCompleted += stats.replacementTasksCompleted;
        sum.replacementTasksFailed += stats.replacementTasksFailed;
        sum.wrongGenerationWrites += stats.wrongGenerationWrites;
        sum.arenaPoolReuse += stats.arenaPoolReuse;
        sum.arenaPoolFills += stats.arenaPoolFills;
        sum.arenaPoolMisses += stats.arenaPoolMisses;
        sum.skelPoolHits += stats.skelPoolHits;
        sum.skelPoolMisses += stats.skelPoolMisses;
        sum.prewarmSkeletonSkips += stats.prewarmSkeletonSkips;
    }
    // Sampled put/raw-ART counters are process-global (the sampled op may
    // run on either WN); read them once like the paired driver does.
    const auto sampled = impl_->nodes.front()->flushStats();
    sum.putTotalNs = sampled.putTotalNs;
    sum.rawArtNs = sampled.rawArtNs;
    sum.putTimingSamples = sampled.putTimingSamples;

    // CN-side merge accumulators (BaseLane debug counters, public).
    std::uint64_t mbdLocked = 0, mbdNew = 0, mbdSplit = 0, mbdCas = 0,
                  mbdUpg = 0, mbdExc = 0, mbdN4 = 0, mbdN16 = 0, mbdN48 = 0;
    std::uint64_t runRuns = 0, runBuilt = 0, runGrafted = 0, runFallback = 0,
                  walkNs = 0, graftNs = 0, runGraftNs = 0;
    for (std::size_t shard = 0; shard < impl_->cns.size(); ++shard) {
        const chat::BaseLane* lane = impl_->cns[shard]->laneForTesting(
            chat::ShardId(static_cast<std::uint16_t>(shard)));
        if (lane == nullptr) continue;
        const chat::BaseLane::DbgCounters dt = lane->dbgTotals();
        mbdLocked += dt.mbdLocked;
        mbdNew += dt.mbdNew;
        mbdSplit += dt.mbdSplit;
        mbdCas += dt.mbdCas;
        mbdUpg += dt.mbdUpg;
        mbdExc += dt.mbdExc;
        mbdN4 += dt.mbdN4;
        mbdN16 += dt.mbdN16;
        mbdN48 += dt.mbdN48;
        runRuns += dt.runRuns;
        runBuilt += dt.runBuiltNodes;
        runGrafted += dt.runGraftedKeys;
        runFallback += dt.runFallbackKeys;
        walkNs += dt.walkNs;
        graftNs += dt.graftNs;
        runGraftNs += dt.runGraftNs;
    }

    std::ostringstream out;
    out << "{\"write_path\":{";
    out << "\"flush_cycles\":" << sum.flushCycles;
    out << ",\"last_flushed_generation\":" << sum.lastFlushedGeneration;
    out << ",\"entries_flushed\":" << sum.entriesFlushed;
    out << ",\"stables_flushed\":" << sum.stablesFlushed;
    out << ",\"rotation_ns\":" << sum.rotationNs;
    out << ",\"replacement_build_ns\":" << sum.replacementBuildNs;
    out << ",\"state_close_ns\":" << sum.stateCloseNs;
    out << ",\"active_publish_ns\":" << sum.activePublishNs;
    out << ",\"quiescence_ns\":" << sum.quiescenceNs;
    out << ",\"serialize_start_delay_ns\":" << sum.serializeStartDelayNs;
    out << ",\"rotation_in_flight_ns\":" << sum.rotationInFlightNs;
    out << ",\"serialize_in_flight_ns\":" << sum.serializeInFlightNs;
    out << ",\"writer_release_ns\":" << sum.writerReleaseNs;
    out << ",\"inline_claims\":" << sum.inlineClaims;
    out << ",\"inline_claim_tasks\":" << sum.inlineClaimTasks;
    out << ",\"inline_claim_ns\":" << sum.inlineClaimNs;
    out << ",\"serialize_pass1_ns\":" << sum.serializePass1Ns;
    out << ",\"serialize_pass2_ns\":" << sum.serializePass2Ns;
    out << ",\"serialize_tasks\":" << sum.serializeTasks;
    out << ",\"serialize_wall_ns\":" << sum.serializeWallNs;
    out << ",\"batch_build_ns\":" << sum.batchBuildNs;
    out << ",\"enqueue_ns\":" << sum.enqueueNs;
    out << ",\"drain_ack_ns\":" << sum.drainAckNs;
    out << ",\"drain_resolution_wait_ns\":" << sum.drainResolutionWaitNs;
    out << ",\"ack_grace_ns\":" << sum.ackGraceNs;
    out << ",\"drain_in_cycle_ns\":" << sum.drainInCycleNs;
    out << ",\"drain_final_ns\":" << sum.drainFinalNs;
    out << ",\"ack_grace_spin_ns\":" << sum.ackGraceSpinNs;
    out << ",\"ack_skel_retire_ns\":" << sum.ackSkeletonRetireNs;
    out << ",\"ack_owner_reset_ns\":" << sum.ackOwnerResetNs;
    out << ",\"replacement_task_count\":" << sum.replacementTaskCount;
    out << ",\"replacement_tasks_completed\":"
        << sum.replacementTasksCompleted;
    out << ",\"replacement_tasks_failed\":" << sum.replacementTasksFailed;
    out << ",\"wrong_generation_writes\":" << sum.wrongGenerationWrites;
    out << ",\"arena_pool_reuse\":" << sum.arenaPoolReuse;
    out << ",\"arena_pool_fills\":" << sum.arenaPoolFills;
    out << ",\"arena_pool_misses\":" << sum.arenaPoolMisses;
    out << ",\"skel_pool_hits\":" << sum.skelPoolHits;
    out << ",\"skel_pool_misses\":" << sum.skelPoolMisses;
    out << ",\"prewarm_skeleton_skips\":" << sum.prewarmSkeletonSkips;
    out << ",\"put_total_sampled_ns\":" << sum.putTotalNs;
    out << ",\"raw_art_sampled_ns\":" << sum.rawArtNs;
    out << ",\"put_timing_samples\":" << sum.putTimingSamples;
    out << "},\"shadow\":{";
    out << "\"serialize_background_ns\":" << sum.serializeBackgroundNs;
    out << ",\"cn_install_start_delay_ns\":" << sum.cnInstallStartDelayNs;
    out << ",\"slab_pool_hits\":" << sum.slabPoolHits;
    out << ",\"slab_pool_misses\":" << sum.slabPoolMisses;
    out << ",\"serialize_segments\":" << sum.serializeSegments;
    out << ",\"segment_reserved_entries\":" << sum.segmentReservedEntries;
    out << ",\"segment_used_entries\":" << sum.segmentUsedEntries;
    out << ",\"lanes_used\":" << sum.lanesUsed;
    out << "},\"merge\":{";
    out << "\"mbd_locked\":" << mbdLocked;
    out << ",\"mbd_new\":" << mbdNew;
    out << ",\"mbd_split\":" << mbdSplit;
    out << ",\"mbd_cas\":" << mbdCas;
    out << ",\"mbd_upg\":" << mbdUpg;
    out << ",\"mbd_exc\":" << mbdExc;
    out << ",\"mbd_n4\":" << mbdN4;
    out << ",\"mbd_n16\":" << mbdN16;
    out << ",\"mbd_n48\":" << mbdN48;
    out << ",\"run_runs\":" << runRuns;
    out << ",\"run_built_nodes\":" << runBuilt;
    out << ",\"run_grafted_keys\":" << runGrafted;
    out << ",\"run_fallback_keys\":" << runFallback;
    out << ",\"walk_ns\":" << walkNs;
    out << ",\"graft_ns\":" << graftNs;
    out << ",\"run_graft_ns\":" << runGraftNs;
    if (impl_->cfg.delegatedRead) {
        chat::DelegatedReadStats rd;
        for (const auto& reader : impl_->delegatedReaders) {
            const auto s = reader->stats();
            rd.localHits += s.localHits;
            rd.delegatedBatches += s.delegatedBatches;
            rd.delegatedKeys += s.delegatedKeys;
            rd.delegatedFullBatches += s.delegatedFullBatches;
            rd.delegatedPartialBatches += s.delegatedPartialBatches;
            rd.respNs += s.respNs;
            rd.collectCount += s.collectCount;
            rd.probeNs += s.probeNs;
            rd.probeCount += s.probeCount;
            rd.frozenPresentBatches += s.frozenPresentBatches;
            rd.waitNs += s.waitNs;
            rd.collectNs += s.collectNs;
            rd.directBatches += s.directBatches;
            rd.directReliefBatches += s.directReliefBatches;
            rd.mailboxRtNs += s.mailboxRtNs;
            rd.mailboxRtSamples += s.mailboxRtSamples;
            if (s.mailboxRtMaxNs > rd.mailboxRtMaxNs) {
                rd.mailboxRtMaxNs = s.mailboxRtMaxNs;
            }
            for (std::uint32_t b = 0; b < 40; ++b) {
                rd.mailboxRtBuckets[b] += s.mailboxRtBuckets[b];
            }
            rd.streamLatNs += s.streamLatNs;
            rd.streamLatSamples += s.streamLatSamples;
            if (s.streamLatMaxNs > rd.streamLatMaxNs) {
                rd.streamLatMaxNs = s.streamLatMaxNs;
            }
            for (std::uint32_t b = 0; b < 40; ++b) {
                rd.streamLatBuckets[b] += s.streamLatBuckets[b];
            }
        }
        std::uint64_t cnBatches = 0, cnKeys = 0, cnQuota = 0;
        for (const auto& cn : impl_->cns) {
            const auto s = cn->delegatedReadStats();
            cnBatches += s.batches;
            cnKeys += s.keys;
            cnQuota += s.installQuotaServices;
        }
        out << ",\"delegated_read\":{";
        out << "\"local_hits\":" << rd.localHits;
        out << ",\"batches\":" << rd.delegatedBatches;
        out << ",\"keys\":" << rd.delegatedKeys;
        out << ",\"full_batches\":" << rd.delegatedFullBatches;
        out << ",\"partial_batches\":" << rd.delegatedPartialBatches;
        out << ",\"direct_batches\":" << rd.directBatches;
        out << ",\"direct_relief_batches\":" << rd.directReliefBatches;
        out << ",\"cn_batches\":" << cnBatches;
        out << ",\"cn_keys\":" << cnKeys;
        std::uint64_t cnServiceNs = 0;
        for (const auto& cn : impl_->cns) {
            cnServiceNs += cn->consumerServiceNs();
        }
        {
            const std::uint64_t keys =
                rd.probeCount > 0 ? rd.probeCount : 1;
            out << ",\"reader_probe_avg_ns\":" << (rd.probeNs / keys);
            out << ",\"reader_wait_avg_ns\":" << (rd.waitNs / keys);
            out << ",\"reader_collect_avg_ns\":" << (rd.collectNs / keys);
            out << ",\"frozen_present_batches\":" << rd.frozenPresentBatches;
        }
        out << ",\"cn_install_quota_services\":" << cnQuota;
        {
            const std::uint64_t n = rd.delegatedBatches > 0 ? rd.delegatedBatches : 1;
            std::uint64_t qw = 0, sv = 0;
            for (const auto& cn : impl_->cns) {
                const auto s = cn->delegatedReadStats();
                qw += s.qWaitNs;
                sv += s.svcNs;
            }
            out << ",\"segm_q_wait_avg_ns\":" << (qw / n);
            out << ",\"segm_svc_avg_ns\":" << (sv / n);
            out << ",\"segm_resp_avg_ns\":" << (rd.respNs / n);
            out << ",\"segm_collects\":" << rd.collectCount;
        }
        out << ",\"cn_service_ns\":" << cnServiceNs;
        out << ",\"cn_service_ns_at_read_start\":"
            << impl_->dbgCnServiceNsSnapshot;
        {
            std::uint64_t scanNs = 0, scanCnt = 0, scanDone = 0;
            for (const auto& cn : impl_->cns) {
                const auto s = cn->delegatedReadStats();
                scanNs += s.scanSvcNs;
                scanCnt += s.scanSvcCount;
                scanDone += s.scanCompleted;
            }
            out << ",\"scan_svc_ns\":"
                << (scanNs - impl_->dbgScanSvcNsSnapshot);
            out << ",\"scan_svc_count\":"
                << (scanCnt - impl_->dbgScanSvcCountSnapshot);
            out << ",\"scan_completed\":"
                << (scanDone - impl_->dbgScanCompletedSnapshot);
        }
        // True per-mailbox round-trip latency (Ready -> collected Complete):
        // the honest delegated-read latency. The engine-wide latency_ns
        // histogram for this adapter instead carries the dispatch-window
        // wall time (a scheduling/throughput figure, not a per-key latency).
        out << ",\"mailbox_rt_samples\":" << rd.mailboxRtSamples;
        if (rd.mailboxRtSamples > 0) {
            out << ",\"mailbox_rt_avg_ns\":"
                << (static_cast<double>(rd.mailboxRtNs) /
                    static_cast<double>(rd.mailboxRtSamples));
        }
        out << ",\"mailbox_rt_max_ns\":" << rd.mailboxRtMaxNs;
        {
            std::uint64_t total = 0;
            for (std::uint32_t b = 0; b < 40; ++b)
                total += rd.mailboxRtBuckets[b];
            auto pctOf = [&](double q) -> std::uint64_t {
                std::uint64_t acc = 0;
                const std::uint64_t target =
                    static_cast<std::uint64_t>(total * q / 100.0);
                for (std::uint32_t b = 0; b < 40; ++b) {
                    acc += rd.mailboxRtBuckets[b];
                    if (target > 0 && acc >= target) {
                        return static_cast<std::uint64_t>(
                            1.41421356 * (1ull << b));
                    }
                }
                return 0;
            };
            out << ",\"mailbox_rt_p50_ns\":" << pctOf(50.0);
            out << ",\"mailbox_rt_p99_ns\":" << pctOf(99.0);
        }
        // Streaming per-key availability latency (per-group completion minus
        // submit): early interleave groups complete early, so this is the
        // honest per-key latency rather than the whole-mailbox round trip.
        out << ",\"stream_lat_samples\":" << rd.streamLatSamples;
        if (rd.streamLatSamples > 0) {
            out << ",\"stream_lat_avg_ns\":"
                << (static_cast<double>(rd.streamLatNs) /
                    static_cast<double>(rd.streamLatSamples));
        }
        out << ",\"stream_lat_max_ns\":" << rd.streamLatMaxNs;
        {
            std::uint64_t total = 0;
            for (std::uint32_t b = 0; b < 40; ++b)
                total += rd.streamLatBuckets[b];
            auto pctOf = [&](double q) -> std::uint64_t {
                std::uint64_t acc = 0;
                const std::uint64_t target =
                    static_cast<std::uint64_t>(total * q / 100.0);
                for (std::uint32_t b = 0; b < 40; ++b) {
                    acc += rd.streamLatBuckets[b];
                    if (target > 0 && acc >= target) {
                        return static_cast<std::uint64_t>(
                            1.41421356 * (1ull << b));
                    }
                }
                return 0;
            };
            out << ",\"stream_lat_p50_ns\":" << pctOf(50.0);
            out << ",\"stream_lat_p99_ns\":" << pctOf(99.0);
        }
        out << "}";
    }
    out << "}}";
    return out.str();
}

std::string ChatSystemAdapter::variantStatsJson() const {
    std::ostringstream out;
    // Memory decomposition for the report: WN active/frozen arena used,
    // base-lane arena used, and base-lane live structure (census).
    std::uint64_t memActive = 0, memFrozen = 0, memBaseUsed = 0,
                  memBaseLive = 0, memActiveLive = 0, memSkelPool = 0;
    for (const auto& node : impl_->nodes) {
        memSkelPool += node->skeletonPoolBytesForTesting();
        if (const chat::CacheTable* active = node->activeForTesting()) {
            memActive += static_cast<std::uint64_t>(active->arenaStats().used);
            memActiveLive += active->liveBytesForTesting();
        }
        if (const chat::CacheTable* frozen = node->frozenForTesting()) {
            memFrozen += static_cast<std::uint64_t>(frozen->arenaStats().used);
        }
    }
    for (std::size_t shard = 0; shard < impl_->cns.size(); ++shard) {
        const chat::BaseLane* lane = impl_->cns[shard]->laneForTesting(
            chat::ShardId(static_cast<std::uint16_t>(shard)));
        if (lane != nullptr) {
            memBaseUsed += static_cast<std::uint64_t>(lane->arenaStats().used);
            memBaseLive += lane->liveBytesForTesting();
        }
    }
    out << "{\"mem_active_bytes\":" << memActive
        << ",\"mem_frozen_bytes\":" << memFrozen
        << ",\"mem_base_used_bytes\":" << memBaseUsed
        << ",\"mem_base_live_bytes\":" << memBaseLive
        << ",\"mem_active_live_bytes\":" << memActiveLive
        << ",\"mem_skeleton_pool_bytes\":" << memSkelPool
        << ",\"wn_nodes\":" << impl_->cfg.wnNodes
        << ",\"topology\":\""
        << (sysTopology() == SysTopology::kSocket44 ? "socket44" : "paper")
        << "\"";
    if (impl_->cfg.delegatedRead) {
        out << ",\"read_mode\":\"delegated\"";
        out << ",\"coroutines_per_worker\":" << impl_->cfg.readCoroutinesPerWorker;
        out << ",\"batch_capacity\":" << impl_->cfg.readBatchCapacity;
        out << ",\"interleave\":8";
        out << ",\"coroutine_runtime\":\""
            << impl_->delegatedReaders.front()->runtimeName() << "\"";
        out << ",\"dbg_dispatch_ns_total\":" << impl_->dbgDispatchNs.load();
        out << ",\"dbg_dispatch_count\":" << impl_->dbgDispatchCount.load();
        out << ",\"dbg_read_keys\":" << impl_->dbgReadKeys.load();
        out << ",\"dbg_team0_ns\":" << impl_->dbgTeamDispatchNs[0].load();
        out << ",\"dbg_team0_keys\":" << impl_->dbgTeamReadKeys[0].load();
        out << ",\"dbg_team1_ns\":" << impl_->dbgTeamDispatchNs[1].load();
        out << ",\"dbg_team1_keys\":" << impl_->dbgTeamReadKeys[1].load();
        out << ",\"dbg_call_ns_total\":" << impl_->dbgCallNsTotal.load();
        std::uint64_t consumers = 0;
        for (std::size_t shard = 0; shard < impl_->map.shardCount(); ++shard) {
            consumers += impl_->map
                             .placement(chat::ShardId(
                                 static_cast<std::uint16_t>(shard)))
                             .cooperativeThreadCount;
        }
        out << ",\"cn_consumers\":" << consumers;
    }
    out << ",\"cn_nodes\":" << impl_->cfg.cnNodes;
    out << ",\"generation_write_limit\":" << impl_->generationWriteLimit;
    out << ",\"rotation_threshold\":" << (impl_->generationWriteLimit - 1);
    out << ",\"arena_bytes\":" << impl_->arenaBytesUsed;
    out << ",\"prebuild_bytes\":" << impl_->cfg.prebuildBytes;
    out << ",\"ring_capacity\":" << impl_->cfg.ringCapacity;
    out << ",\"base_worker_arena_bytes\":" << impl_->cfg.baseWorkerArenaBytes;
    out << "}";
    return out.str();
}

// ---------------------------------------------------------------------------
// chat-sys-deleg
// ---------------------------------------------------------------------------

ChatSystemDelegAdapter::ChatSystemDelegAdapter(std::string variant,
                                               ChatSystemConfig config)
    : ChatSystemAdapter(std::move(variant), [&config] {
          ChatSystemConfig c = config;
          c.delegatedRead = true;
          return c;
      }()) {}

namespace {

enum class ScanDelegMode { kDirect, kFixed, kRolling };

ScanDelegMode scanDelegMode() {
    static const ScanDelegMode cached = [] {
        const char* env = std::getenv("CHAT_SCAN_DELEG");
        if (env == nullptr) return ScanDelegMode::kDirect;
        if (std::strcmp(env, "fixed") == 0) return ScanDelegMode::kFixed;
        if (std::strcmp(env, "rolling") == 0) return ScanDelegMode::kRolling;
        return ScanDelegMode::kDirect;
    }();
    return cached;
}

long long scanWaveDeadlineUs() {
    static const long long cached = [] {
        const char* env = std::getenv("CHAT_SCAN_WAVE_DEADLINE_US");
        return env != nullptr ? std::atoll(env) : 100LL;
    }();
    return cached;
}

}  // namespace

namespace {

// Shared per-op tail: given a completed Base page, bound the sparse
// sources by its end and merge. NO speculative Active scanning: the cap
// comes only from a completed Base page, exactly like direct.
std::uint64_t scanMergeOne(const chat::CacheTable* active,
                           const chat::CacheTable* frozen,
                           std::uint64_t key, int len,
                           const ARTPOOL_OLC::ScanResult& rb,
                           const ARTPOOL_OLC::LeafEntry* baseEntries,
                           std::uint64_t* out) {
    const int want =
        std::min(len, static_cast<int>(chat::ScanDelegateSlot::kCapacity));
    ARTPOOL_OLC::LeafEntry bufA[chat::ScanDelegateSlot::kCapacity];
    ARTPOOL_OLC::LeafEntry bufF[chat::ScanDelegateSlot::kCapacity];
    const std::uint64_t cap =
        rb.status == ARTPOOL_OLC::ScanStatus::Complete ? ~std::uint64_t{0}
                                                       : rb.resumeKey;
    ARTPOOL_OLC::ScanStats sta;
    const long long tA0 = kScanTiming ? scanNowNs() : 0;
    ARTPOOL_OLC::ScanResult ra =
        ARTPOOL_OLC::scanRange(active->tree(), key, bufA,
                               static_cast<std::size_t>(want), 16,
                               kScanTiming ? &sta : nullptr, cap);
    if (kScanTiming) {
        g_scanTiming.scanANs += scanNowNs() - tA0;
        g_scanTiming.aSeeks += sta.seeksUsed;
        g_scanTiming.aNodes += sta.nodesVisited;
    }
    ARTPOOL_OLC::ScanResult rf =
        frozen != nullptr
            ? ARTPOOL_OLC::scanRange(frozen->tree(), key, bufF,
                                     static_cast<std::size_t>(want), 16,
                                     nullptr, cap)
            : ARTPOOL_OLC::ScanResult{};

    bool retryBlown = ra.status == ARTPOOL_OLC::ScanStatus::RetryExhausted ||
                      rf.status == ARTPOOL_OLC::ScanStatus::RetryExhausted ||
                      rb.status == ARTPOOL_OLC::ScanStatus::RetryExhausted;

    std::size_t ia = 0, ifz = 0, ib = 0;
    std::uint64_t written = 0;
    const long long tMer0 = kScanTiming ? scanNowNs() : 0;
    if (ra.count == 0 && ra.status == ARTPOOL_OLC::ScanStatus::Complete &&
        (frozen == nullptr ||
         (rf.count == 0 &&
          rf.status == ARTPOOL_OLC::ScanStatus::Complete)) &&
        rb.status != ARTPOOL_OLC::ScanStatus::RetryExhausted) {
        // Both sparse sources provably empty over the range: copy the Base
        // page directly instead of the three-way floor iteration.
        written = std::min<std::uint64_t>(rb.count,
                                          static_cast<std::uint64_t>(len));
        for (std::uint64_t i = 0; i < written; ++i) {
            out[i] = baseEntries[i].key;
        }
        if (kScanTiming) {
            g_scanTiming.mergeNs += scanNowNs() - tMer0;
            ++g_scanTiming.scans;
        }
        return written;
    }
    while (!retryBlown && written < static_cast<std::uint64_t>(len)) {
        const std::uint64_t inf = ~std::uint64_t{0};
        const std::uint64_t nA =
            ia < ra.count ? bufA[ia].key
                          : (ra.status == ARTPOOL_OLC::ScanStatus::Complete
                                 ? inf
                                 : ra.resumeKey);
        const std::uint64_t nF =
            ifz < rf.count
                ? bufF[ifz].key
                : (frozen == nullptr ||
                           rf.status == ARTPOOL_OLC::ScanStatus::Complete
                       ? inf
                       : rf.resumeKey);
        const std::uint64_t nB =
            ib < rb.count ? baseEntries[ib].key
                          : (rb.status == ARTPOOL_OLC::ScanStatus::Complete
                                 ? inf
                                 : rb.resumeKey);
        const std::uint64_t floor = std::min(nA, std::min(nF, nB));
        if (floor == inf) break;
        if (floor == cap) break;

        bool refilled = false;
        if (ia == ra.count &&
            ra.status != ARTPOOL_OLC::ScanStatus::Complete && nA == floor) {
            ra = ARTPOOL_OLC::scanRange(active->tree(), floor, bufA,
                                        static_cast<std::size_t>(want), 16,
                                        nullptr, cap);
            ia = 0;
            refilled = true;
        } else if (frozen != nullptr && ifz == rf.count &&
                   rf.status != ARTPOOL_OLC::ScanStatus::Complete &&
                   nF == floor) {
            rf = ARTPOOL_OLC::scanRange(frozen->tree(), floor, bufF,
                                        static_cast<std::size_t>(want), 16,
                                        nullptr, cap);
            ifz = 0;
            refilled = true;
        }
        if (refilled) {
            retryBlown =
                ra.status == ARTPOOL_OLC::ScanStatus::RetryExhausted ||
                rf.status == ARTPOOL_OLC::ScanStatus::RetryExhausted;
            continue;
        }

        const std::uint64_t k = floor;
        out[written++] = k;
        if (ia < ra.count && bufA[ia].key == k) ++ia;
        if (ifz < rf.count && bufF[ifz].key == k) ++ifz;
        if (ib < rb.count && baseEntries[ib].key == k) ++ib;
    }
    if (kScanTiming) {
        g_scanTiming.mergeNs += scanNowNs() - tMer0;
        ++g_scanTiming.scans;
        if (retryBlown) ++g_scanTiming.aRetryBlown;
    }
    return written;
}

// Continuous per-worker scan executor: the eight mailboxes are driven as
// a pipeline instead of drain-per-wave. A completed Base page is copied
// out and its slot freed at once, later requests refill the window, and
// the local A/F+merge tail runs under one short guard per batch, so CN
// round trips overlap local materialization. No WN pin or frozen lease is
// ever held across a mailbox wait (generation acknowledgement always
// drains instantly), and an overdue mailbox falls back to a local direct
// scan, so an install/rotation backlog can never stall the pipeline.
class ScanExec {
  public:
    ScanExec(ChatSystemAdapter& local, chat::WorkingNode& wn,
             chat::DelegatedReader& reader, std::uint32_t worker)
        : local_(local), wn_(wn), reader_(reader), worker_(worker) {}

    std::uint64_t submit(std::uint64_t key, int len, ThreadCtx& ctx) {
        // Opportunistic pipeline maintenance (cheap when nothing pending).
        std::uint64_t hits = drive(ctx, /*materializeAll=*/false);
        int idx = findFree();
        while (idx < 0) {
            hits += drive(ctx, /*materializeAll=*/false);
            idx = findFree();
            if (idx >= 0) break;
            const std::uint64_t relief = relieveOldest(ctx);
            if (relief != 0) {
                hits += relief;
                continue;
            }
            if (allStale()) {
                thread_local std::uint64_t out[1024];
                return hits + local_.scan(key, len, out, ctx);
            }
            _mm_pause();
        }
        publish(idx, key, len);
        return hits;
    }

    std::uint64_t drain(ThreadCtx& ctx) {
        std::uint64_t hits = 0;
        for (;;) {
            bool pending = false;
            for (const Slot& s : slots_) {
                if (s.st == SlotState::Published ||
                    s.st == SlotState::Harvested) {
                    pending = true;
                    break;
                }
            }
            if (!pending) break;
            const std::uint64_t got = drive(ctx, /*materializeAll=*/true);
            hits += got;
            if (got == 0) {
                const std::uint64_t relief = relieveOldest(ctx);
                if (relief != 0) {
                    hits += relief;
                } else {
                    _mm_pause();
                }
            }
        }
        // Reclaim abandoned slots: the CN always finishes eventually and
        // those completions are simply discarded.
        for (;;) {
            bool anyStale = false;
            for (int j = 0; j < 8; ++j) {
                Slot& s = slots_[j];
                if (s.st != SlotState::Stale) continue;
                chat::ScanDelegateSlot& slot =
                    reader_.scanSlotForWorker(worker_, j);
                if (slot.completed()) {
                    slot.reset();
                    s.st = SlotState::Free;
                } else {
                    anyStale = true;
                }
            }
            if (!anyStale) break;
            _mm_pause();
        }
        return hits;
    }

  private:
    enum class SlotState : std::uint8_t {
        Free,
        Published,
        Harvested,
        Stale,
        Redo
    };
    struct Slot {
        SlotState st = SlotState::Free;
        std::uint64_t key = 0;
        int len = 0;
        long long submitNs = 0;
        chat::GenerationId aGen = 0;
        chat::GenerationId fGen = 0;
        bool hadFrozen = false;
        ARTPOOL_OLC::ScanResult rb{};
        ARTPOOL_OLC::LeafEntry page[chat::ScanDelegateSlot::kCapacity];
    };

    int findFree() const {
        for (int j = 0; j < 8; ++j) {
            if (slots_[j].st == SlotState::Free) return j;
        }
        return -1;
    }
    bool allStale() const {
        for (const Slot& s : slots_) {
            if (s.st != SlotState::Stale) return false;
        }
        return true;
    }

    void publish(int idx, std::uint64_t key, int len) {
        Slot& s = slots_[idx];
        s.key = key;
        s.len = len;
        const chat::CacheTable* a0 = wn_.activeForTesting();
        const chat::CacheTable* f0 = wn_.frozenForTesting();
        s.aGen = a0 != nullptr ? a0->generation() : 0;
        s.fGen = f0 != nullptr ? f0->generation() : 0;
        s.hadFrozen = f0 != nullptr;
        s.submitNs = scanNowNs();
        reader_.scanSlotForWorker(worker_, idx)
            .publish(key, static_cast<std::uint32_t>(len),
                     static_cast<std::uint64_t>(s.submitNs));
        s.st = SlotState::Published;
    }

    std::uint64_t drive(ThreadCtx& ctx, bool materializeAll) {
        std::uint64_t hits = 0;
        for (int j = 0; j < 8; ++j) {
            Slot& s = slots_[j];
            if (s.st != SlotState::Stale) continue;
            chat::ScanDelegateSlot& slot =
                reader_.scanSlotForWorker(worker_, j);
            if (slot.completed()) {
                slot.reset();
                s.st = SlotState::Free;
            }
        }
        int harvested = 0;
        for (int j = 0; j < 8; ++j) {
            Slot& s = slots_[j];
            if (s.st != SlotState::Published) continue;
            chat::ScanDelegateSlot& slot =
                reader_.scanSlotForWorker(worker_, j);
            if (!slot.completed()) continue;
            s.rb.count = slot.resultCount();
            s.rb.status =
                static_cast<ARTPOOL_OLC::ScanStatus>(slot.status());
            s.rb.resumeKey = slot.resumeKey();
            std::memcpy(s.page, slot.entries(),
                        s.rb.count * sizeof(ARTPOOL_OLC::LeafEntry));
            slot.reset();
            s.st = SlotState::Harvested;
            ++harvested;
        }
        if (harvested > 0 && (materializeAll || findFree() < 0)) {
            hits += materialize(ctx);
        }
        return hits;
    }

    std::uint64_t relieveOldest(ThreadCtx& ctx) {
        const long long now = scanNowNs();
        const long long budget = 1000LL * scanWaveDeadlineUs();
        for (int j = 0; j < 8; ++j) {
            Slot& s = slots_[j];
            if (s.st != SlotState::Published) continue;
            if (now - s.submitNs < budget) continue;
            s.st = SlotState::Stale;
            thread_local std::uint64_t out[1024];
            return local_.scan(s.key, s.len, out, ctx);
        }
        return 0;
    }

    std::uint64_t materialize(ThreadCtx& ctx) {
        auto* state = static_cast<SysThreadState*>(ctx.opaque);
        constexpr unsigned kCaptureAttempts = 16;
        const chat::CacheTable* active = nullptr;
        std::optional<chat::FrozenGenerationLease> lease;
        const chat::CacheTable* frozen = nullptr;
        bool captured = false;
        for (unsigned attempt = 0; attempt < kCaptureAttempts; ++attempt) {
            wn_.releasePin(*state->context);
            lease = wn_.acquireFrozenGeneration();
            active = wn_.pinActiveForScan(*state->context);
            if (active == nullptr) {
                lease = std::nullopt;
                break;
            }
            frozen = lease ? &lease->table() : nullptr;
            if (frozen != nullptr) {
                if (frozen->generation() + 1 == active->generation()) {
                    captured = true;
                    break;
                }
            } else {
                if (wn_.frozenForTesting() == nullptr) {
                    captured = true;
                    break;
                }
            }
            lease = std::nullopt;
            wn_.releasePin(*state->context);
            active = nullptr;
        }
        thread_local std::uint64_t outBuf[1024];
        if (!captured) {
            std::uint64_t hits = 0;
            for (int j = 0; j < 8; ++j) {
                Slot& s = slots_[j];
                if (s.st != SlotState::Harvested) continue;
                hits += local_.scan(s.key, s.len, outBuf, ctx);
                s.st = SlotState::Free;
            }
            return hits;
        }
        std::uint64_t hits = 0;
        for (int j = 0; j < 8; ++j) {
            Slot& s = slots_[j];
            if (s.st != SlotState::Harvested) continue;
            if (active->generation() != s.aGen ||
                (frozen != nullptr) != s.hadFrozen ||
                (frozen != nullptr && frozen->generation() != s.fGen)) {
                s.st = SlotState::Redo;
                continue;
            }
            hits += scanMergeOne(active, frozen, s.key, s.len, s.rb, s.page,
                                 outBuf);
            s.st = SlotState::Free;
        }
        lease = std::nullopt;
        wn_.releasePin(*state->context);
        for (int j = 0; j < 8; ++j) {
            Slot& s = slots_[j];
            if (s.st != SlotState::Redo) continue;
            hits += local_.scan(s.key, s.len, outBuf, ctx);
            s.st = SlotState::Free;
        }
        return hits;
    }

    ChatSystemAdapter& local_;
    chat::WorkingNode& wn_;
    chat::DelegatedReader& reader_;
    const std::uint32_t worker_;
    Slot slots_[8];
};

ScanExec& scanExecFor(ChatSystemAdapter& local, chat::WorkingNode& wn,
                      chat::DelegatedReader& reader, std::uint32_t worker) {
    thread_local ScanExec exec(local, wn, reader, worker);
    return exec;
}

}  // namespace

std::uint64_t ChatSystemDelegAdapter::readBatch(const Op* ops,
                                                std::uint64_t count,
                                                ThreadCtx& ctx,
                                                LatencyHistogram* hist,
                                                bool owned) {
    SysThreadState* state = static_cast<SysThreadState*>(ctx.opaque);
    Impl& w = *impl_;
    const auto callStart = std::chrono::steady_clock::now();
    const std::uint64_t keysAtCallStart = state->dbgReadKeys;
    const std::size_t waveCapacity = state->readWindowResults.size();
    std::uint64_t hits = 0;
    std::size_t used = 0;
    auto flushWave = [&]() {
        if (used == 0) return;
        // Time one wave per 16 (the engine-wide 1/16 sampling rate). The
        // wave wall time is the single-key completion time of every key in
        // it: all results publish when the mailbox wave completes.
        const bool sampleWave =
            hist != nullptr && ((state->readWindowCounter++ & 15) == 0);
        const auto t0 = std::chrono::steady_clock::now();  // always timed (debug accounting)
        w.delegatedReaders[state->team]->lookupBatch(
            *w.nodes[state->team],
            std::span<const chat::Key>(state->readWindowKeys.data(), used),
            std::span<std::optional<chat::Value>>(
                state->readWindowResults.data(), used),
            *state->context);
        const auto t1 = std::chrono::steady_clock::now();
        const std::uint64_t waveNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                .count());
        state->dbgDispatchNs += waveNs;
        state->dbgDispatchCount += 1;
        state->dbgReadKeys += used;
        for (std::size_t i = 0; i < used; ++i) {
            if (state->readWindowResults[i].has_value()) {
                ++hits;
            }
            if (sampleWave) {
                hist->add(waveNs);
            }
        }
        used = 0;
        state->readWindowKeys.clear();  // the next wave starts empty
    };
    // Continuous scan executor (per worker thread, lazily constructed);
    // nullptr in direct mode or when scan mailboxes are not configured.
    chat::DelegatedReader* execReader =
        impl_->delegatedReaders[state->team].get();
    ScanExec* exec = nullptr;
    if (execReader != nullptr && execReader->hasScanSlots() &&
        scanDelegMode() != ScanDelegMode::kDirect) {
        exec = &scanExecFor(*this, *w.nodes[state->team], *execReader,
                            state->context->workerIndex());
    }
    for (std::uint64_t i = 0; i < count; ++i) {
        const Op& op = ops[i];
        // Legacy chunks require a team filter here. Owner-routed batches set
        // owned=true and skip this duplicate check; WN-internal route and
        // CN/anchor validation still apply to every key.
        if (!owned && !ownsKey(op.key, state->team)) {
            continue;
        }
        if (op.kind == OpKind::Read) {
            state->readWindowKeys.push_back(static_cast<chat::Key>(op.key));
            ++used;
            if (used == waveCapacity) {
                flushWave();
            }
        } else {
            // Non-read ops inside a bulk chunk keep the per-op timing
            // discipline of the plain engine path (same 1/16 sampling).
            const bool sampleOp =
                hist != nullptr && ((state->readWindowCounter++ & 15) == 0);
            const auto t0 = std::chrono::steady_clock::now();
            if (op.kind == OpKind::Insert) {
                if (exec != nullptr) hits += exec->drain(ctx);
                insert(op.key, op.key, ctx);
            } else if (op.kind == OpKind::Scan) {
                int len = op.scanLen != 0 ? static_cast<int>(op.scanLen) : 1;
                if (len > 1024) len = 1024;
                if (len > static_cast<int>(chat::ScanDelegateSlot::kCapacity) ||
                    exec == nullptr) {
                    thread_local std::uint64_t scanOut[1024];
                    hits += ChatSystemAdapter::scan(op.key, len, scanOut,
                                                    ctx);
                } else {
                    hits += exec->submit(op.key, len, ctx);
                }
            } else {
                if (exec != nullptr) hits += exec->drain(ctx);
                upsert(op.key, op.key, ctx);
            }
            if (sampleOp) {
                const auto t1 = std::chrono::steady_clock::now();
                hist->add(static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                        .count()));
            }
        }
    }
    if (exec != nullptr) hits += exec->drain(ctx);
    flushWave();
    if (state->dbgReadKeys != keysAtCallStart) {
        // Attribute the call cost to the read phase only when this call
        // actually dispatched read keys (insert-phase calls never do).
        state->dbgCallNs += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - callStart)
                .count());
    }
    return hits;
}

std::uint64_t ChatSystemDelegAdapter::executeOwnedBatch(
    const Op* ops, std::uint64_t count, ThreadCtx& ctx,
    LatencyHistogram* hist) {
    return readBatch(ops, count, ctx, hist, true);
}

std::uint64_t ChatSystemDelegAdapter::readOwnedKeys(
    const std::int64_t* keys, std::uint64_t count, ThreadCtx& ctx,
    LatencyHistogram* hist) {
    if (count != 0 && keys == nullptr) {
        throw std::invalid_argument("owned read requires keys");
    }
    SysThreadState* state = static_cast<SysThreadState*>(ctx.opaque);
    Impl& w = *impl_;
    const auto callStart = std::chrono::steady_clock::now();
    const std::size_t waveCapacity = state->readWindowResults.size();
    std::uint64_t hits = 0;
    for (std::uint64_t first = 0; first < count;) {
        const std::size_t used = static_cast<std::size_t>(
            std::min<std::uint64_t>(waveCapacity, count - first));
        const bool sampleWave =
            hist != nullptr && ((state->readWindowCounter++ & 15) == 0);
        const auto t0 = std::chrono::steady_clock::now();
        w.delegatedReaders[state->team]->lookupBatch(
            *w.nodes[state->team],
            std::span<const chat::Key>(keys + first, used),
            std::span<std::optional<chat::Value>>(
                state->readWindowResults.data(), used),
            *state->context);
        const auto t1 = std::chrono::steady_clock::now();
        const std::uint64_t waveNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        state->dbgDispatchNs += waveNs;
        state->dbgDispatchCount += 1;
        state->dbgReadKeys += used;
        for (std::size_t i = 0; i < used; ++i) {
            if (state->readWindowResults[i].has_value()) ++hits;
            if (sampleWave) hist->add(waveNs);
        }
        first += used;
    }
    if (count != 0) {
        state->dbgCallNs += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - callStart).count());
    }
    return hits;
}

}  // namespace unified_bench
