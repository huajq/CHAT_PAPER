// Task 7B: rotation benchmark for the new WN CacheTable implementation.
//
// Scenarios:
//   quiescent  pre writers stop at a barrier, the main thread rotates, then
//              post writers run. Fairly compares the pure switch cost.
//   concurrent writers stream pre+post keys without stopping; the worker
//              crossing the pre-records count claims the rotation trigger,
//              and rotates inline. Measures generation-closed retries and
//              guards against wrong-generation writes (the table state check
//              rejects stale-generation publication after close).
//
// Only keys owned by WorkingNodeId(0) of the paper ShardMap (high byte in
// [0, 64)) are replayed; ForeignKey records never reach the table. Value =
// key so the checksum is a full content check.

#include "chat/working_node.hpp"
#include "chat/topology.hpp"

#include "rotation_benchmark_common.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <numa.h>

#include <immintrin.h>

namespace {

using rotation_benchmark::Clock;
using rotation_benchmark::Config;
using rotation_benchmark::PhaseGate;
using rotation_benchmark::RuntimeError;
using rotation_benchmark::RotationMetrics;
using rotation_benchmark::UsageError;
using rotation_benchmark::Workload;

const char* kTarget = "chat_working_node";
const char* kUsage =
    "Usage: chat_working_node_benchmark --scenario quiescent|concurrent "
    "--input PATH --output PATH --threads N --numa NODE --pre-records N "
    "--post-records N [--arena-bytes B] [--prebuild-bytes B] [--record-limit N] "
    "[--rotation-threshold N] [--hold-writers N] [--phys-cpus LIST]\n";

struct WorkerResult {
    std::uint64_t inserted = 0;
    std::string error;
};

// Legacy hold-writers metadata retained by the shared benchmark CLI. Rotation
// timing is measured from real ART writers reaching the table lifecycle seam.
bool treeHas(const chat::CacheTable* table, chat::Key key) {
    // B1: the slot's TID is the stored payload value; a nonzero lookup hit
    // proves membership (every admitted put stores a non-null payload).
    return table->tree().lookup(key) != 0;
}

// Inserts keys[begin, end) of this worker's chunk with the borrowed payload
// model: the payload TID is the address of the key itself (the old CHAT
// value = &keys[i] contract). The keys vector is reserved to full size up
// front, so &keys[i] is stable for the whole run.
void insertChunk(chat::WorkingNode& node, std::uint32_t worker,
                 chat::WorkingNode::WorkerContext& ctx,
                 const std::vector<std::uint64_t>& keys, std::size_t begin,
                 std::size_t end, WorkerResult& result) {
    try {
        for (std::size_t i = begin; i < end; ++i) {
            const chat::Key key = static_cast<chat::Key>(keys[i]);
            const chat::PutStatus status = node.put(
                key, reinterpret_cast<chat::Value>(&keys[i]), ctx);
            if (status == chat::PutStatus::OutOfSpace ||
                status == chat::PutStatus::ForeignKey) {
                result.error = "put failed with status " +
                               std::to_string(static_cast<int>(status)) +
                               " at record " + std::to_string(i);
                return;
            }
            ++result.inserted;
        }
    } catch (const std::exception& e) {
        result.error = e.what();
    } catch (...) {
        result.error = "unknown exception";
    }
}

void requireOk(const std::vector<WorkerResult>& results, const char* phase) {
    for (const WorkerResult& result : results) {
        if (!result.error.empty()) {
            throw RuntimeError(std::string(phase) + " worker failed: " + result.error);
        }
    }
}

// Runs one epoch-announced insert phase over keys[first, last) split contiguously
// across the workers and returns the measured seconds (start/stop excluded).
double runInsertPhase(chat::WorkingNode& node, const std::vector<std::uint64_t>& keys,
                      std::uint64_t first, std::uint64_t last, std::uint32_t threads,
                      const char* phaseName) {
    PhaseGate gate(threads);
    std::vector<WorkerResult> results(threads);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    const std::uint64_t n = last - first;
    for (std::uint32_t t = 0; t < threads; ++t) {
        const std::size_t begin = first + n * t / threads;
        const std::size_t end = first + n * (t + 1) / threads;
        workers.emplace_back([&, t, begin, end] {
            // Bind BEFORE the gate opens: worker binding (boundFlags CAS +
            // arena slice setup) is one-time setup, not per-put work, and
            // must not be charged to the timed insert phase.
            auto ctx = node.bindWorker(t);
            gate.workerReadyAndWait();
            insertChunk(node, t, ctx, keys, begin, end, results[t]);
            gate.workerDone();
        });
    }
    const auto [start, finish] = gate.startAndWait();
    for (auto& worker : workers) {
        worker.join();
    }
    requireOk(results, phaseName);
    return std::chrono::duration<double>(finish - start).count();
}

std::vector<std::uint64_t> filterOwnedKeys(const Workload& workload,
                                           const chat::ShardMap& shardMap) {
    std::vector<std::uint64_t> owned;
    // Reserve to the full raw size: the vector must never reallocate, because
    // payload TIDs point into its storage (borrowed payload contract).
    owned.reserve(workload.keys.size());
    for (std::uint64_t key : workload.keys) {
        if (shardMap.route(key).workingNode == chat::WorkingNodeId(0)) {
            owned.push_back(key);
        }
    }
    return owned;
}

int run(int argc, char** argv) {
    try {
        // B1-only CLI contract (b1-cleanup Task 5): the B0/B1 ablation flags
        // were removed with the experimental comparison benchmark; reject
        // them by name before the shared parser reports a generic unknown
        // argument.
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--variant" || arg == "--deref-counter") {
                throw UsageError(arg + " was removed with the B0/B1 ablation: the "
                                       "production benchmark runs the B1 inline-child-slot "
                                       "tree only");
            }
        }
        const Config cfg = rotation_benchmark::parseArgs(argc, argv, kUsage);
        if (cfg.scenario != "quiescent" && cfg.scenario != "concurrent") {
            throw UsageError("--scenario must be quiescent or concurrent, got '" +
                             cfg.scenario + "'");
        }
        if (cfg.scenario == "quiescent" && cfg.holdWriters != 0) {
            throw UsageError("--hold-writers is only valid for the concurrent scenario");
        }
        if (cfg.holdWriters > cfg.threads) {
            throw UsageError("--hold-writers must not exceed --threads");
        }
        if (numa_available() != 0) {
            throw RuntimeError("NUMA is not available on this system");
        }
        if (cfg.numaNode > numa_max_node()) {
            throw UsageError("--numa exceeds the available topology");
        }
        const std::uint32_t hw =
            std::max(1u, std::thread::hardware_concurrency());
        if (cfg.threads > hw) {
            throw UsageError("--threads exceeds hardware concurrency");
        }

        const chat::ShardMap shardMap = chat::makePaperServerShardMap();
        const chat::ShardPlacement& placement =
            shardMap.placement(chat::ShardId(0));
        if (placement.workerNumaNode != static_cast<int>(cfg.numaNode)) {
            throw UsageError("--numa must match the WN0 worker NUMA node (" +
                             std::to_string(placement.workerNumaNode) + ")");
        }

        const Workload workload = rotation_benchmark::parseInsertWorkload(cfg.input);
        const std::vector<std::uint64_t> keys = filterOwnedKeys(workload, shardMap);
        const std::uint64_t total = cfg.preRecords + cfg.postRecords;
        if (keys.size() < total) {
            throw UsageError("owned key stream too small: need " + std::to_string(total) +
                             ", have " + std::to_string(keys.size()));
        }

        RotationMetrics metrics;
        metrics.target = kTarget;
        // B1 source snapshot (b1-cleanup Task 5): identifies the measured
        // production tree representation.
        metrics.treeRepresentation = "b1-inline-child-slot";
        metrics.scenario = cfg.scenario;
        metrics.threads = cfg.threads;
        metrics.numaNode = cfg.numaNode;
        metrics.physCpus = cfg.physCpus;
        metrics.datasetSha256 = workload.sha256;
        metrics.datasetRecords = workload.rawRecords;
        metrics.payloadMode = "borrowed-key-pointer";
        metrics.payloadBytesWritten = 0;  // borrowed mode: no index-side payload write
        metrics.cacheRecordBytes = 0;

        chat::WorkingNodeConfig nodeConfig;
        nodeConfig.node = chat::WorkingNodeId(0);
        nodeConfig.workerCount = cfg.threads;
        nodeConfig.arenaBytes = cfg.arenaBytes;
        nodeConfig.prebuildBytes = cfg.prebuildBytes;
        nodeConfig.generationWriteLimit = cfg.recordLimit;
        nodeConfig.rotationThreshold = cfg.rotationThreshold;
        if (cfg.preRecords >= nodeConfig.generationWriteLimit ||
            cfg.postRecords >= nodeConfig.generationWriteLimit) {
            throw UsageError("pre/post records must stay below --record-limit");
        }

        chat::WorkingNode node(shardMap, nodeConfig);
        chat::FrozenGenerationView view;

        if (cfg.scenario == "quiescent") {
            // pre phase: writers insert the pre chunk through the thin protocol.
            metrics.preInsertSec =
                runInsertPhase(node, keys, 0, cfg.preRecords, cfg.threads, "pre");

            // ---- rotation (quiescent: writers stopped at the barrier) ----
            const auto rotationStart = Clock::now();
            const chat::RotateStatus rotateStatus = node.tryFreezeAndRotate(view);
            const auto rotationEnd = Clock::now();
            if (rotateStatus != chat::RotateStatus::Rotated) {
                throw RuntimeError("quiescent rotation failed with status " +
                                   std::to_string(static_cast<int>(rotateStatus)));
            }
            metrics.rotationSec =
                std::chrono::duration<double>(rotationEnd - rotationStart).count();

            // post phase: writers insert the post chunk through the thin protocol.
            metrics.postInsertSec =
                runInsertPhase(node, keys, cfg.preRecords, total, cfg.threads, "post");
            metrics.preRecords = cfg.preRecords;
            metrics.postRecords = cfg.postRecords;
        } else {
            // ---- concurrent scenario ----
            // Per-worker padded attempt counters: a shared attempt counter
            // would be a contended RMW per put (measured: it halves the
            // scenario's throughput). The global sum is recomputed by each
            // worker every 1024 own inserts, so the trigger fires within
            // threads*1024 records of the crossing point.
            struct alignas(64) AttemptSlot {
                std::atomic<std::uint64_t> value{0};
            };
            AttemptSlot attemptSlots[64];
            static_assert(sizeof(attemptSlots) == 64 * 64);
            if (cfg.threads > 64) {
                throw UsageError("concurrent scenario supports at most 64 threads");
            }
            std::atomic<bool> triggerClaimed{false};
            // Multi-generation trigger: rotate once per preRecords window
            // (re-armed after each rotation); previously one-shot.
            std::atomic<std::uint64_t> nextWindow{cfg.preRecords};
            std::atomic<std::uint64_t> insertedAtTrigger{0};
            Clock::time_point phaseStart, triggerAt{}, rotationDoneAt{};
            std::atomic<int> rotateStatusAtomic{-1};

            PhaseGate gate(cfg.threads);
            std::vector<WorkerResult> results(cfg.threads);
            std::vector<std::thread> workers;
            for (std::uint32_t t = 0; t < cfg.threads; ++t) {
                const std::size_t begin = total * t / cfg.threads;
                const std::size_t end = total * (t + 1) / cfg.threads;
                workers.emplace_back([&, t, begin, end] {
                    gate.workerReadyAndWait();
                    // Interleave chunk iteration with the trigger check.
                    try {
                        auto ctx = node.bindWorker(t);
                        std::uint64_t myAttempts = 0;
                        for (std::size_t i = begin; i < end; ++i) {
                            ++myAttempts;
                            if ((myAttempts & 1023) == 0) {
                                attemptSlots[t].value.store(myAttempts,
                                                            std::memory_order_relaxed);
                                std::uint64_t global = 0;
                                for (std::uint32_t w = 0; w < cfg.threads; ++w) {
                                    global += attemptSlots[w].value.load(
                                        std::memory_order_relaxed);
                                }
                                if (global >= nextWindow.load(
                                        std::memory_order_relaxed) &&
                                    !triggerClaimed.exchange(true,
                                                             std::memory_order_acq_rel)) {
                                    triggerAt = Clock::now();
                                    insertedAtTrigger.store(global,
                                                            std::memory_order_relaxed);
                                    // Block on protocol backpressure: the
                                    // generation cannot proceed until the
                                    // previous frozen is acknowledged.
                                    chat::RotateStatus status =
                                        chat::RotateStatus::RotationInProgress;
                                    for (int spins = 0;
                                         status != chat::RotateStatus::Rotated;
                                         ++spins) {
                                        if (spins > 100000) {
                                            results[t].error =
                                                "rotation backpressure never "
                                                "released";
                                            break;
                                        }
                                        if (spins > 0) _mm_pause();
                                        status = node.tryFreezeAndRotate(view);
                                    }
                                    if (status == chat::RotateStatus::Rotated) {
                                        rotateStatusAtomic.store(
                                            static_cast<int>(status),
                                            std::memory_order_release);
                                        rotationDoneAt = Clock::now();
                                        nextWindow.fetch_add(
                                            cfg.preRecords,
                                            std::memory_order_acq_rel);
                                    }
                                    triggerClaimed.store(false,
                                                         std::memory_order_release);
                                }
                            }
                            const chat::Key key = static_cast<chat::Key>(keys[i]);
                            const chat::PutStatus status = node.put(
                                key, reinterpret_cast<chat::Value>(&keys[i]), ctx);
                            if (status == chat::PutStatus::OutOfSpace ||
                                status == chat::PutStatus::ForeignKey) {
                                results[t].error =
                                    "put failed with status " +
                                    std::to_string(static_cast<int>(status)) +
                                    " at record " + std::to_string(i);
                                break;
                            }
                            ++results[t].inserted;
                        }
                    } catch (const std::exception& e) {
                        results[t].error = e.what();
                    } catch (...) {
                        results[t].error = "unknown exception";
                    }
                    gate.workerDone();
                });
            }
            const auto [start, finish] = gate.startAndWait();
            phaseStart = start;
            for (auto& worker : workers) {
                worker.join();
            }
            requireOk(results, "concurrent");
            const int rotateStatusInt = rotateStatusAtomic.load(std::memory_order_acquire);
            if (rotateStatusInt < 0) {
                throw RuntimeError("rotation trigger never fired");
            }
            if (static_cast<chat::RotateStatus>(rotateStatusInt) !=
                chat::RotateStatus::Rotated) {
                throw RuntimeError("concurrent rotation failed with status " +
                                   std::to_string(rotateStatusInt));
            }
            const double totalSec =
                std::chrono::duration<double>(finish - phaseStart).count();
            const double preSec =
                std::chrono::duration<double>(triggerAt - phaseStart).count();
            const double rotationSec =
                std::chrono::duration<double>(rotationDoneAt - triggerAt).count();
            metrics.preInsertSec = preSec;
            metrics.rotationSec = rotationSec;
            metrics.postInsertSec = std::max(0.0, totalSec - preSec - rotationSec);
            metrics.preRecords = insertedAtTrigger.load(std::memory_order_relaxed);
            metrics.postRecords = total - metrics.preRecords;
            if (cfg.holdWriters > 0) {
                metrics.notes = "hold_writers=" + std::to_string(cfg.holdWriters);
            }
        }

        // ---- shared rotation phase timings ----
        const chat::RotationPhaseTimings phases = node.lastRotationTimings();
        metrics.replacementBuildNs = phases.replacementBuildNs;
        metrics.stateCloseNs = phases.stateCloseNs;
        metrics.activePublishNs = phases.activePublishNs;
        metrics.quiescenceNs = phases.quiescenceNs;
        metrics.quiescenceSpinRounds = phases.quiescenceSpinRounds;
        metrics.serializeStartDelayNs = phases.serializeStartDelayNs;
        metrics.replacementReadyNs = phases.replacementReadyNs;
        metrics.rotationTotalNs = phases.rotationTotalNs;
        metrics.replacementTaskCount = phases.replacementTaskCount;
        metrics.replacementTasksCompleted = phases.replacementTasksCompleted;
        metrics.replacementTasksFailed = phases.replacementTasksFailed;
        metrics.replacementMaxTaskNs = phases.replacementMaxTaskNs;
        metrics.replacementHelperThreads = phases.replacementHelperThreads;
        metrics.writerRetries = node.stats().writerRetries;

        // ---- verification (before acknowledgement) ----
        const chat::CacheTable* frozen = view.table;
        const chat::CacheTable* active = node.activeForTesting();
        bool correctness = true;
        std::uint64_t wrongGeneration = 0;

        auto ctx = node.bindWorker(0);
        std::uint64_t hits = 0;
        std::uint64_t checksum = 0;
        for (std::uint64_t i = 0; i < total; ++i) {
            const chat::Key key = static_cast<chat::Key>(keys[i]);
            const std::optional<chat::Value> value = node.lookupLocal(key, ctx);
            // The borrowed payload must be the key's own address, and the
            // dereferenced payload must rebuild the key (CHAT_OLD contract).
            if (value.has_value() &&
                *value == reinterpret_cast<chat::Value>(&keys[i]) &&
                *reinterpret_cast<const std::uint64_t*>(*value) == keys[i]) {
                ++hits;
                checksum += rotation_benchmark::mix64(keys[i]);
            } else {
                correctness = false;
            }
            if (cfg.scenario == "quiescent") {
                const bool expectFrozen = i < cfg.preRecords;
                const chat::CacheTable* expected = expectFrozen ? frozen : active;
                const chat::CacheTable* other = expectFrozen ? active : frozen;
                if (!treeHas(expected, key) || treeHas(other, key)) {
                    correctness = false;
                    if (!expectFrozen && treeHas(frozen, key)) {
                        ++wrongGeneration;
                    }
                }
            } else {
                const bool inActive = treeHas(active, key);
                const bool inFrozen = treeHas(frozen, key);
                if (inActive == inFrozen) {  // must exist in exactly one
                    correctness = false;
                }
            }
        }
        metrics.hits = hits;
        metrics.checksum = checksum;
        metrics.wrongGenerationWrites = wrongGeneration;
        metrics.correctnessFailure = !correctness;

        metrics.arenaBytesUsed = active->arenaStats().used +
                                 (frozen != nullptr ? frozen->arenaStats().used : 0);

        // The acknowledgement contract requires the calling thread to hold no
        // reader pin; the verification context cached one on the active table.
        node.releasePin(ctx);
        if (!node.acknowledgeFrozen(view.generation)) {
            throw RuntimeError("acknowledgement of the frozen generation failed");
        }

        const std::string json = rotation_benchmark::metricsToJson(metrics);
        rotation_benchmark::writeMetricsFile(cfg.output, json);
        rotation_benchmark::printSummary(metrics, cfg.output);
        return metrics.correctnessFailure ? 1 : 0;
    } catch (const UsageError& e) {
        if (std::strlen(e.what()) > 0) {
            std::cerr << "error: " << e.what() << "\n";
        }
        std::cerr << kUsage << rotation_benchmark::kCommonUsage;
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
    return run(argc, argv);
}
