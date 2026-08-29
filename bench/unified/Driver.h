// Phase engine for the unified benchmark harness: pthread-barrier-aligned
// start, owner-routed batches for capable adapters, dynamic chunk stealing
// for the remaining paths, per-thread
// 1-in-16 CLOCK_MONOTONIC sampling into 10 ns histograms (10 ms clamp),
// throughput from wall clock. The hot loop is a template instantiated once
// per adapter, so every data-plane call binds at compile time and there is
// zero per-op indirection (the IndexAdapter.h contract).
#pragma once

#include <unistd.h>
#include "IndexAdapter.h"
#include "OwnerDispatcher.h"
#include "Workload.h"

#include <pthread.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace unified_bench {

struct PhaseConfig {
    std::uint32_t threads = 1;
    std::uint64_t chunkSize = 1000;
    bool sampleLatency = true;
    std::uint32_t sampleShift = 4;  // samples 1 of every (1 << shift) ops
    bool pureRead = false;
};

struct RunReport {
    std::string phase;
    std::uint64_t ops = 0;
    std::uint64_t hits = 0;
    double elapsedSec = 0.0;
    double throughputMops = 0.0;
    double p50Ns = 0.0;
    double p99Ns = 0.0;
    double avgNs = 0.0;
    std::uint64_t latencySamples = 0;
    std::uint64_t memoryFootprint = 0;

    std::string toJson() const;
};

void pinCurrentThread(int workerIndex);

// One-line placement evidence (stderr): worker count per NUMA node under
// the default table-driven mapping (physical cores first, SMT afterwards).
std::string placementSummary(int threads);

class alignas(64) LatencyHistogram {
public:
    LatencyHistogram();
    void add(std::uint64_t ns) noexcept {
        std::uint64_t bucket = ns / 10;
        if (bucket >= kBuckets) bucket = kBuckets - 1;
        ++buckets_[bucket];
        ++samples_;
        sumNs_ += ns;
    }
    const std::vector<std::uint32_t>& buckets() const { return buckets_; }
    std::uint64_t samples() const { return samples_; }
    std::uint64_t sumNs() const { return sumNs_; }
    static constexpr std::uint64_t kBuckets = 1000000;  // 10 ns x 1e6 = 10 ms

private:
    std::vector<std::uint32_t> buckets_;
    std::uint64_t samples_ = 0;
    std::uint64_t sumNs_ = 0;
};

struct MergedLatency {
    double p50Ns = 0.0;
    double p99Ns = 0.0;
    double avgNs = 0.0;
    std::uint64_t samples = 0;
};

MergedLatency summarizeLatencies(const std::vector<LatencyHistogram>& hists);

// Optional adapter hooks, detected at compile time (same detection idiom
// as IndexAdapter.h; kept here so the contract header stays untouched).
// pinWorker: adapter-controlled worker pinning (system topologies).
// startCooperative: framework consumer startup before the first phase.
// afterLoadPhases: runs between the insert and txn phases (tail drain).
template <typename Adapter, typename = void>
struct HasPinWorker : std::false_type {};
template <typename Adapter>
struct HasPinWorker<Adapter, std::void_t<decltype(
                            std::declval<Adapter>().pinWorker(0))>>
    : std::true_type {};

template <typename Adapter, typename = void>
struct HasStartCooperative : std::false_type {};
template <typename Adapter>
struct HasStartCooperative<Adapter, std::void_t<decltype(
                            std::declval<Adapter>().startCooperative(0))>>
    : std::true_type {};

template <typename Adapter, typename = void>
struct HasAfterLoadPhases : std::false_type {};
template <typename Adapter>
struct HasAfterLoadPhases<Adapter, std::void_t<decltype(
                            std::declval<Adapter>().afterLoadPhases())>>
    : std::true_type {};

// Write teams: adapters whose backend allows one thread to write to only
// one partition (the CHAT system WN/arena binding is monogamous) expose
// teamCount/teamForThread/ownsKey. Adapters with owned execution route each
// request once to its owner; other teamed adapters use the legacy per-team
// filter.
// Bulk read batch: adapters whose read path is batch/coroutine-shaped
// (delegated Base reads) consume each claimed chunk in one readBatch()
// call. The adapter records per-key latency samples into the histogram
// itself (single-key completion = the mailbox wave the key rode in), so
// the latency metric stays comparable to per-op adapters.
template <typename Adapter, typename = void>
struct HasReadBatch : std::false_type {};
template <typename Adapter>
struct HasReadBatch<Adapter, std::void_t<decltype(
                            std::declval<Adapter>().readBatch(
                                static_cast<const Op*>(nullptr),
                                std::uint64_t{0},
                                std::declval<ThreadCtx&>(),
                                static_cast<LatencyHistogram*>(nullptr)))>>
    : std::true_type {};

template <typename Adapter, typename = void>
struct HasOwnedExecution : std::false_type {};
template <typename Adapter>
struct HasOwnedExecution<Adapter, std::void_t<decltype(
    std::declval<Adapter>().readOwnedKeys(
        static_cast<const std::int64_t*>(nullptr), std::uint64_t{0},
        std::declval<ThreadCtx&>(), static_cast<LatencyHistogram*>(nullptr))),
    decltype(std::declval<Adapter>().executeOwnedBatch(
        static_cast<const Op*>(nullptr), std::uint64_t{0},
        std::declval<ThreadCtx&>(), static_cast<LatencyHistogram*>(nullptr)))>>
    : std::true_type {};

// Bulk warm-install: adapters whose LOAD shape bypasses the per-op write
// path for the warmup span (the paired driver installWarmBase shape)
// consume the whole span in one call; runWarmupPhase then skips the
// worker loop entirely.
template <typename Adapter, typename = void>
struct HasWarmupBulk : std::false_type {};
template <typename Adapter>
struct HasWarmupBulk<Adapter, std::void_t<decltype(
                            std::declval<Adapter>().warmupBulk(
                                static_cast<const Op*>(nullptr),
                                std::size_t{0}))>>
    : std::true_type {};

template <typename Adapter, typename = void>
struct HasTeams : std::false_type {};
template <typename Adapter>
struct HasTeams<Adapter, std::void_t<decltype(
                            std::declval<Adapter>().teamCount()),
                        decltype(std::declval<Adapter>().teamForThread(0)),
                        decltype(std::declval<Adapter>().ownsKey(
                            std::uint64_t{0}, std::uint32_t{0}))>>
    : std::true_type {};

class PthreadBarrier {
public:
    explicit PthreadBarrier(unsigned count);
    ~PthreadBarrier();
    PthreadBarrier(const PthreadBarrier&) = delete;
    PthreadBarrier& operator=(const PthreadBarrier&) = delete;
    void wait();

private:
    pthread_barrier_t barrier_;
};

namespace detail {

template <typename Adapter>
inline void runOne(Adapter& adapter, const Op& op, ThreadCtx& ctx,
                   std::uint64_t& hits) {
    switch (op.kind) {
        case OpKind::Insert:
            adapter.insert(op.key, op.key, ctx);
            break;
        case OpKind::Update:
            adapter.upsert(op.key, op.key, ctx);
            break;
        case OpKind::Read: {
            std::uint64_t value = 0;
            if (adapter.read(op.key, value, ctx)) {
                ++hits;
            }
            break;
        }
        case OpKind::Scan: {
            if constexpr (HasScan<Adapter>::value) {
                thread_local std::uint64_t scanOut[1024];
                int len = op.scanLen != 0 ? static_cast<int>(op.scanLen) : 1;
                if (len > 1024) len = 1024;
                hits += adapter.scan(op.key, len, scanOut, ctx);
            }
            break;
        }
    }
}

enum class PhaseMode { Warmup, Timed };

template <typename Adapter>
RunReport runOwnerPhaseEngine(Adapter& adapter, const Op* ops,
                                  std::uint64_t count, const PhaseConfig& cfg,
                                  const char* phaseName, PhaseMode mode,
                                  OwnerPayloadMode payloadMode) {
    RunReport report;
    report.phase = phaseName;
    report.ops = count;
    const bool timed = (mode == PhaseMode::Timed);
    const bool sample = timed && cfg.sampleLatency;
    const std::uint32_t threads = cfg.threads;
    const std::uint32_t teamCount = adapter.teamCount();

    OwnerDispatchConfig dispatchCfg;
    dispatchCfg.teamCount = teamCount;
    dispatchCfg.workerCount = threads;
    dispatchCfg.sourceChunkSize = cfg.chunkSize;
    dispatchCfg.sectionSize = 2048;
    dispatchCfg.mode = payloadMode;
    if (const char* env = std::getenv("CHAT_DISPATCH_QUEUE")) {
        dispatchCfg.queueCapacity = static_cast<std::uint32_t>(std::stoul(env));
    }
    std::vector<int> targetNumaNodes(teamCount);
    for (std::uint32_t team = 0; team < teamCount; ++team) {
        targetNumaNodes[team] = adapter.teamNumaNode(team);
    }
    OwnerDispatcher dispatcher(ops, count, dispatchCfg, std::move(targetNumaNodes));

    PthreadBarrier barrier(threads + 1);
    std::atomic<std::uint32_t> done{0};
    std::vector<LatencyHistogram> hists(threads);
    std::vector<std::uint64_t> hits(threads, 0);
    std::vector<std::string> errors(threads);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (std::uint32_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                if constexpr (HasPinWorker<Adapter>::value) {
                    adapter.pinWorker(static_cast<int>(t));
                } else {
                    pinCurrentThread(static_cast<int>(t));
                }
                const std::uint32_t team = adapter.teamForThread(static_cast<int>(t));
                ThreadCtx ctx;
                ctx.threadId = static_cast<int>(t);
                adapter.threadInit(ctx);
                barrier.wait();
                std::uint64_t localHits = 0;
                dispatcher.run(t, team,
                    [&](std::uint64_t key) { return adapter.teamForKey(key); },
                    [&](const OwnedTaskView& task) {
                        if (payloadMode == OwnerPayloadMode::Keys) {
                            localHits += adapter.readOwnedKeys(
                                task.keys, task.count, ctx,
                                sample ? &hists[t] : nullptr);
                        } else {
                            localHits += adapter.executeOwnedBatch(
                                task.ops, task.count, ctx,
                                sample ? &hists[t] : nullptr);
                        }
                    });
                hits[t] = localHits;
                adapter.threadExit(ctx);
            } catch (const std::exception& e) {
                dispatcher.abort();
                errors[t] = e.what();
            } catch (...) {
                dispatcher.abort();
                errors[t] = "unknown exception";
            }
            done.fetch_add(1, std::memory_order_acq_rel);
        });
    }
    barrier.wait();
    const auto started = std::chrono::steady_clock::now();
    while (done.load(std::memory_order_acquire) != threads) {
        std::this_thread::yield();
    }
    const auto stopped = std::chrono::steady_clock::now();
    for (auto& worker : workers) worker.join();
    for (const auto& error : errors) {
        if (!error.empty()) {
            throw std::runtime_error(std::string(phaseName) +
                                     " phase worker failed: " + error);
        }
    }
    report.elapsedSec =
        std::chrono::duration<double>(stopped - started).count();
    if (report.elapsedSec > 0.0) {
        report.throughputMops =
            static_cast<double>(count) / report.elapsedSec / 1000000.0;
    }
    for (std::uint64_t h : hits) report.hits += h;
    if (sample) {
        const MergedLatency merged = summarizeLatencies(hists);
        report.p50Ns = merged.p50Ns;
        report.p99Ns = merged.p99Ns;
        report.avgNs = merged.avgNs;
        report.latencySamples = merged.samples;
    }
    return report;
}

template <typename Adapter>
RunReport runPhaseEngine(Adapter& adapter, const Op* ops, std::uint64_t count,
                         const PhaseConfig& cfg, const char* phaseName,
                         PhaseMode mode, bool preRouteReads) {
    RunReport report;
    report.phase = phaseName;
    report.ops = count;
    if (count == 0) {
        return report;
    }
    const bool timed = (mode == PhaseMode::Timed);
    const bool sample = timed && cfg.sampleLatency;
    const std::uint32_t threads = cfg.threads;
    PthreadBarrier barrier(threads + 1);
    std::uint32_t teamCount = 1;
    if constexpr (HasTeams<Adapter>::value) {
        teamCount = adapter.teamCount();
    }
    if constexpr (HasOwnedExecution<Adapter>::value) {
        if (teamCount > 1 && threads >= 2 * teamCount) {
            const OwnerPayloadMode payloadMode =
                preRouteReads && cfg.pureRead ? OwnerPayloadMode::Keys
                                               : OwnerPayloadMode::Ops;
            return runOwnerPhaseEngine(adapter, ops, count, cfg, phaseName,
                                       mode, payloadMode);
        }
    }
    std::unique_ptr<std::atomic<std::uint64_t>[]> cursors(
        new std::atomic<std::uint64_t>[teamCount]());
    // Static pre-routing tables for teamed adapters: each worker's index
    // inside its team, computed once on the coordinator thread.
    std::vector<std::uint32_t> teamSizes(teamCount, 0);
    std::vector<std::uint32_t> teamIndexOf(threads, 0);
    if constexpr (HasTeams<Adapter>::value) {
        for (std::uint32_t t = 0; t < threads; ++t) {
            teamIndexOf[t] =
                teamSizes[adapter.teamForThread(static_cast<int>(t))]++;
        }
    }
    std::atomic<std::uint32_t> done{0};
    std::vector<LatencyHistogram> hists(threads);
    std::vector<std::uint64_t> hits(threads, 0);
    std::vector<std::string> errors(threads);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (std::uint32_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            try {
                if constexpr (HasPinWorker<Adapter>::value) {
                    adapter.pinWorker(static_cast<int>(t));
                } else {
                    pinCurrentThread(static_cast<int>(t));
                }
                std::uint32_t team = 0;
                if constexpr (HasTeams<Adapter>::value) {
                    team = adapter.teamForThread(static_cast<int>(t));
                }
                ThreadCtx ctx;
                ctx.threadId = static_cast<int>(t);
                adapter.threadInit(ctx);
                // Untimed static pre-routing (the paired-driver shape):
                // this worker filters its static share of the op range
                // into a dense thread-local vector BEFORE the start
                // barrier, so the timed loop walks the dense vector with
                // zero route checks and zero full-range scans.
                const bool usePreRoute =
                    preRouteReads && HasTeams<Adapter>::value;
                std::vector<Op> myOps;
                if (usePreRoute) {
                    if constexpr (HasTeams<Adapter>::value) {
                        const std::uint32_t teamSize = teamSizes[team];
                        const std::uint32_t workerInTeam = teamIndexOf[t];
                        const std::uint64_t rangeBegin =
                            count * workerInTeam / teamSize;
                        const std::uint64_t rangeEnd =
                            count * (workerInTeam + 1) / teamSize;
                        myOps.reserve((rangeEnd - rangeBegin) / teamCount + 64);
                        for (std::uint64_t i = rangeBegin; i < rangeEnd; ++i) {
                            if (adapter.ownsKey(ops[i].key, team)) {
                                myOps.push_back(ops[i]);
                            }
                        }
                    }
                }
                barrier.wait();
                std::uint64_t localHits = 0;
                std::uint64_t localCounter = 0;
                const std::uint64_t sampleMask =
                    (std::uint64_t{1} << cfg.sampleShift) - 1;
                if (usePreRoute) {
                    if constexpr (HasTeams<Adapter>::value) {
                    if constexpr (HasReadBatch<Adapter>::value) {
                        localHits += adapter.readBatch(
                            myOps.data(), myOps.size(), ctx,
                            sample ? &hists[t] : nullptr);
                    } else {
                        for (const Op op : myOps) {
                            if (sample && ((localCounter & sampleMask) == 0)) {
                                const auto t0 = std::chrono::steady_clock::now();
                                runOne(adapter, op, ctx, localHits);
                                const auto t1 = std::chrono::steady_clock::now();
                                hists[t].add(static_cast<std::uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        t1 - t0)
                                        .count()));
                            } else {
                                runOne(adapter, op, ctx, localHits);
                            }
                            ++localCounter;
                        }
                    }
                    }
                } else {
                    std::atomic<std::uint64_t>& cursor = cursors[team];
                    for (;;) {
                        const std::uint64_t begin =
                            cursor.fetch_add(cfg.chunkSize, std::memory_order_relaxed);
                        if (begin >= count) break;
                        const std::uint64_t end =
                            (begin + cfg.chunkSize < count) ? begin + cfg.chunkSize
                                                            : count;
                        if constexpr (HasReadBatch<Adapter>::value) {
                            localHits += adapter.readBatch(
                                ops + begin, end - begin, ctx,
                                sample ? &hists[t] : nullptr);
                            continue;
                        }
                        for (std::uint64_t i = begin; i < end; ++i) {
                            const Op op = ops[i];
                            if constexpr (HasTeams<Adapter>::value) {
                                if (!adapter.ownsKey(op.key, team)) {
                                    continue;
                                }
                            }
                            if (sample && ((localCounter & sampleMask) == 0)) {
                                const auto t0 = std::chrono::steady_clock::now();
                                runOne(adapter, op, ctx, localHits);
                                const auto t1 = std::chrono::steady_clock::now();
                                hists[t].add(static_cast<std::uint64_t>(
                                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        t1 - t0)
                                        .count()));
                            } else {
                                runOne(adapter, op, ctx, localHits);
                            }
                            ++localCounter;
                        }
                    }
                }
                hits[t] = localHits;
                adapter.threadExit(ctx);
            } catch (const std::exception& e) {
                errors[t] = e.what();
            } catch (...) {
                errors[t] = "unknown exception";
            }
            done.fetch_add(1, std::memory_order_acq_rel);
        });
    }
    barrier.wait();
    const auto started = std::chrono::steady_clock::now();
    while (done.load(std::memory_order_acquire) != threads) {
        std::this_thread::yield();
    }
    const auto stopped = std::chrono::steady_clock::now();
    for (auto& worker : workers) {
        worker.join();
    }
    for (const auto& error : errors) {
        if (!error.empty()) {
            throw std::runtime_error(std::string(phaseName) +
                                     " phase worker failed: " + error);
        }
    }
    report.elapsedSec = std::chrono::duration<double>(stopped - started).count();
    if (report.elapsedSec > 0.0) {
        report.throughputMops =
            static_cast<double>(count) / report.elapsedSec / 1000000.0;
    }
    for (std::uint64_t h : hits) {
        report.hits += h;
    }
    if (sample) {
        const MergedLatency merged = summarizeLatencies(hists);
        report.p50Ns = merged.p50Ns;
        report.p99Ns = merged.p99Ns;
        report.avgNs = merged.avgNs;
        report.latencySamples = merged.samples;
    }
    return report;
}

}  // namespace detail

template <typename Adapter>
RunReport runWarmupPhase(Adapter& idx, const Workload& wl,
                         const PhaseConfig& cfg) {
    if constexpr (HasWarmupBulk<Adapter>::value) {
        RunReport report;
        report.phase = "warmup";
        report.ops = wl.warmupSize();
        if (report.ops == 0) {
            return report;
        }
        const auto started = std::chrono::steady_clock::now();
        idx.warmupBulk(wl.warmupOps(), wl.warmupSize());
        const auto stopped = std::chrono::steady_clock::now();
        report.elapsedSec =
            std::chrono::duration<double>(stopped - started).count();
        if (report.elapsedSec > 0.0) {
            report.throughputMops =
                static_cast<double>(report.ops) / report.elapsedSec / 1000000.0;
        }
        return report;
    }
    return detail::runPhaseEngine(idx, wl.warmupOps(), wl.warmupSize(), cfg,
                                  "warmup", detail::PhaseMode::Warmup,
                                  false);
}

template <typename Adapter>
RunReport runInsertPhase(Adapter& idx, const Workload& wl,
                         const PhaseConfig& cfg) {
    if (std::getenv("CHAT_PERF_GATE") != nullptr) {
        std::fprintf(stderr, "PERFGATE-INSERT-START\n");
        std::fflush(stderr);
    }
    RunReport report = detail::runPhaseEngine(idx, wl.insertOps(), wl.insertSize(),
                                              cfg, "insert",
                                              detail::PhaseMode::Timed, false);
    if (std::getenv("CHAT_PERF_GATE") != nullptr) {
        std::fprintf(stderr, "PERFGATE-INSERT-END\n");
        std::fflush(stderr);
    }
    return report;
}

template <typename Adapter>
RunReport runTxnPhase(Adapter& idx, const Workload& wl,
                      const PhaseConfig& cfg) {
    // perf gating: with CHAT_PERF_GATE set, emit txn-phase markers on
    // stderr; an external watcher forwards enable/disable to perf's
    // --control fd so counters measure only the read window.
    if (std::getenv("CHAT_PERF_GATE") != nullptr) {
        std::fprintf(stderr, "PERFGATE-TXN-START\n");
        std::fflush(stderr);
    }
    PhaseConfig txnCfg = cfg;
    txnCfg.pureRead = wl.txnIsPureRead();
    RunReport report = detail::runPhaseEngine(idx, wl.txnOps(), wl.txnSize(),
                                              txnCfg, "txn",
                                              detail::PhaseMode::Timed, true);
    if (std::getenv("CHAT_PERF_GATE") != nullptr) {
        std::fprintf(stderr, "PERFGATE-TXN-END\n");
        std::fflush(stderr);
    }
    return report;
}

}  // namespace unified_bench
