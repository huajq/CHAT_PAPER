// Shared ARTPOOL OLC YCSB benchmark driver (Task 6D), B1-only since the
// b1-cleanup Task 5: the production ARTPOOL_OLC::Tree stores every {key,
// original TID} pair inline in its 16-byte child slots, so no tree operation
// ever resolves a key from caller payload and the benchmark wires no key
// callback. The only remaining key-callback code is the read-only CHAT_OLD
// comparator branch (CHAT_ARTPOOL_OLD_COMPARATOR, artpool_old_current_benchmark):
// the old ARTOLC tree's fixed API requires loadKey/pool trampolines. That
// branch is compiled solely into the comparator binary and is not a
// production B0 fallback.
//
// Replays the reference rtree workload files against ARTPOOL_OLC::Tree:
//   - mode "load": bulk-insert an INSERT workload file through the pool
//     callback into a NUMA arena, after initDirectNodes + buildBalancedTree.
//   - mode "c": build the same tree from --load-input, then execute a
//     read-only READ workload through the epoch-free direct lookup hot path.
//
// Keys are plain int64 values in [1, INT64_MAX] (the B1 contract; key 0 is
// rejected explicitly). TID is the 1-based line number of the load record;
// the post-load sample verification resolves each probed key's TID back
// against the in-memory key array (TID - 1 index) — harness-side identity
// evidence, never a tree key source.
//
// Metrics are written as JSON to --output; a human-readable summary goes to
// stdout. All malformed input, unsupported operations, pool exhaustion, and
// invalid arguments fail with a non-zero exit code and a clear message.

#include <numa.h>

#include "chat/node_allocator.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <locale>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef CHAT_ARTPOOL_BENCHMARK_NAME
#define CHAT_ARTPOOL_BENCHMARK_NAME "artpool_olc_benchmark"
#endif

namespace artpool_benchmark {

// ---------------------------------------------------------------------------
// Error categories: usage errors exit with code 2, runtime errors with 1.
// ---------------------------------------------------------------------------

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct RuntimeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

enum class Mode { Load, C };

struct Config {
    Mode mode = Mode::Load;
    std::string input;      // INSERT file (load) or READ file (mode c)
    std::string loadInput;  // INSERT file used to build the tree in mode c
    std::string output;
    uint32_t threads = 0;
    long numaNode = -1;
    uint64_t poolBytes = 0;
    bool measureLatency = true;
    uint64_t warmupRecords = 0;
    uint64_t measureRecords = 0;
    bool haveWarmup = false;
    bool haveMeasure = false;
    bool havePhysCpus = false;
    std::string physCpus;
};

const char* kUsage =
    "Usage: " CHAT_ARTPOOL_BENCHMARK_NAME " --mode load|c --input PATH --threads N "
    "--numa NODE --pool-bytes BYTES --output PATH [--load-input PATH] "
    "[--allocator thread-local] [--warmup-records N "
    "--measure-records N] [--phys-cpus LIST] [--no-latency]\n"
    "  --mode        load: insert the --input workload; c: build the tree from\n"
    "                --load-input, then run the read-only --input workload\n"
    "  --input       workload file: 'INSERT <key>' lines for load, 'READ <key>'\n"
    "                lines for mode c\n"
    "  --threads     worker thread count (1..hardware_concurrency)\n"
    "  --numa        NUMA node for the arena and the direct-node table\n"
    "  --pool-bytes  arena size in bytes; must cover the balanced prebuild plus\n"
    "                all inserted nodes\n"
    "  --output      metrics JSON output path\n"
    "  --load-input  INSERT workload used to build the tree in mode c\n"
    "  --no-latency  disable per-operation latency timing in mode c\n"
    "                (throughput mode; mirrors CHAT_DISABLE_LATENCY_TIMING)\n";

uint64_t parseUint(const std::string& flag, const std::string& value) {
    if (value.empty()) {
        throw UsageError(flag + " requires a value");
    }
    uint64_t parsed = 0;
    const char* first = value.data();
    const char* last = first + value.size();
    const auto result = std::from_chars(first, last, parsed);
    if (result.ec != std::errc() || result.ptr != last) {
        throw UsageError(flag + " expects an unsigned integer, got '" + value + "'");
    }
    return parsed;
}

Config parseArgs(int argc, char** argv) {
    Config cfg;
    bool haveMode = false, haveInput = false, haveThreads = false;
    bool haveNuma = false, havePool = false, haveOutput = false;
    bool haveLoadInput = false, haveAllocator = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto takeValue = [&](const char* flag, bool& seen) -> std::string {
            if (seen) {
                throw UsageError(std::string(flag) + " given twice");
            }
            if (i + 1 >= argc) {
                throw UsageError(std::string(flag) + " requires a value");
            }
            seen = true;
            return argv[++i];
        };

        if (arg == "--mode") {
            const std::string value = takeValue("--mode", haveMode);
            if (value == "load") {
                cfg.mode = Mode::Load;
            } else if (value == "c") {
                cfg.mode = Mode::C;
            } else {
                throw UsageError("--mode must be 'load' or 'c', got '" + value + "'");
            }
        } else if (arg == "--input") {
            cfg.input = takeValue("--input", haveInput);
        } else if (arg == "--load-input") {
            cfg.loadInput = takeValue("--load-input", haveLoadInput);
        } else if (arg == "--output") {
            cfg.output = takeValue("--output", haveOutput);
        } else if (arg == "--threads") {
            cfg.threads = static_cast<uint32_t>(
                parseUint("--threads", takeValue("--threads", haveThreads)));
        } else if (arg == "--numa") {
            cfg.numaNode = static_cast<long>(
                parseUint("--numa", takeValue("--numa", haveNuma)));
        } else if (arg == "--pool-bytes") {
            cfg.poolBytes = parseUint("--pool-bytes", takeValue("--pool-bytes", havePool));
        } else if (arg == "--allocator") {
            const std::string value = takeValue("--allocator", haveAllocator);
            if (value == "thread-local") {
                // Compatibility spelling. Task 7A makes worker-local slices
                // the only allocator used by production and benchmarks.
            } else if (value == "global") {
                throw UsageError("--allocator global was removed; use thread-local");
            } else {
                throw UsageError("--allocator must be 'thread-local', got '" + value + "'");
            }
        } else if (arg == "--warmup-records") {
            cfg.warmupRecords = parseUint("--warmup-records", takeValue("--warmup-records", cfg.haveWarmup));
        } else if (arg == "--measure-records") {
            cfg.measureRecords = parseUint("--measure-records", takeValue("--measure-records", cfg.haveMeasure));
        } else if (arg == "--phys-cpus") {
            cfg.physCpus = takeValue("--phys-cpus", cfg.havePhysCpus);
        } else if (arg == "--no-latency") {
            cfg.measureLatency = false;
#ifndef CHAT_ARTPOOL_OLD_COMPARATOR
        } else if (arg == "--variant" || arg == "--deref-counter") {
            // B1-only CLI contract (b1-cleanup Task 5): the B0/B1 ablation
            // flags were removed with the experimental comparison benchmark.
            throw UsageError(arg + " was removed with the B0/B1 ablation: the "
                                   "production benchmark builds the B1 inline-child-slot "
                                   "tree only");
#endif
        } else if (arg == "--help" || arg == "-h") {
            throw UsageError("");
        } else {
            throw UsageError("unknown argument: " + arg);
        }
    }

    if (!haveMode || !haveInput || !haveThreads || !haveNuma || !havePool || !haveOutput) {
        throw UsageError("missing required arguments");
    }
    if (cfg.mode == Mode::C && !haveLoadInput) {
        throw UsageError("mode c requires --load-input PATH");
    }
    if (cfg.mode == Mode::Load && haveLoadInput) {
        throw UsageError("--load-input is only valid together with --mode c");
    }

    uint32_t hw = std::thread::hardware_concurrency();
    if (hw == 0) {
        hw = 1024;
    }
    if (cfg.threads < 1 || cfg.threads > hw) {
        throw UsageError("--threads must be in [1, " + std::to_string(hw) + "], got " +
                         std::to_string(cfg.threads));
    }
    if (cfg.numaNode < 0) {
        throw UsageError("--numa must be >= 0");
    }
    if (cfg.haveWarmup != cfg.haveMeasure) {
        throw UsageError("--warmup-records and --measure-records must be provided together");
    }
    if (cfg.haveWarmup && (cfg.warmupRecords == 0 || cfg.measureRecords == 0)) {
        throw UsageError("warmup and measure records must be positive");
    }
    if (cfg.havePhysCpus && cfg.physCpus.empty()) {
        throw UsageError("--phys-cpus requires a non-empty list");
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// Workload file parsing. Every line must be exactly "<OP> <decimal key>" with
// a single space; bad lines abort the run instead of turning into misses.
// ---------------------------------------------------------------------------

std::vector<uint64_t> parseWorkloadFile(const std::string& path, const char* expectedOp) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw RuntimeError("cannot open workload file: " + path);
    }
    std::vector<uint64_t> keys;
    std::string line;
    uint64_t lineNo = 0;
    auto lineError = [&](const std::string& reason) {
        return RuntimeError(path + ":" + std::to_string(lineNo) + ": " + reason +
                            " (line: '" + line + "')");
    };
    while (std::getline(in, line)) {
        ++lineNo;
        const size_t space = line.find(' ');
        if (space == std::string::npos) {
            throw lineError("malformed record, expected '<op> <key>'");
        }
        const std::string_view op(line.data(), space);
        if (op != expectedOp) {
            throw lineError(std::string("unsupported operation '") + std::string(op) +
                            "', expected '" + expectedOp + "'");
        }
        const std::string_view numText(line.data() + space + 1, line.size() - space - 1);
        if (numText.empty() || numText.find(' ') != std::string_view::npos) {
            throw lineError("malformed key field");
        }
        uint64_t value = 0;
        const auto result =
            std::from_chars(numText.data(), numText.data() + numText.size(), value);
        if (result.ec != std::errc() || result.ptr != numText.data() + numText.size()) {
            throw lineError("malformed uint64 key");
        }
        if (value == 0) {
            throw lineError("key 0 is reserved and not a valid record key");
        }
#ifndef CHAT_ARTPOOL_OLD_COMPARATOR
        if (value > static_cast<uint64_t>(INT64_MAX)) {
            // B1 contract: keys are non-negative int64 (the direct-node table
            // covers first bytes 0..127).
            throw lineError("key exceeds the non-negative int64 contract");
        }
#endif
        keys.push_back(value);
    }
    if (in.bad()) {
        throw RuntimeError("I/O error while reading workload file: " + path);
    }
    if (keys.empty()) {
        throw RuntimeError("workload file has no records: " + path);
    }
    return keys;
}

// ---------------------------------------------------------------------------
// The production NodeAllocator owns the NUMA arena and worker-local slices.
// The benchmark abort flag only coordinates sibling worker shutdown.
// ---------------------------------------------------------------------------

std::atomic<bool> g_abort{false};

// ---------------------------------------------------------------------------
// Tree callbacks. The production B1 Tree owns its keys inline in the child
// slots, so the context carries only the arena allocator. The read-only
// CHAT_OLD comparator additionally needs process-wide trampolines because the
// old ARTOLC API has no callback context — and its B0-era tree resolves leaf
// keys through loadKey. Those trampolines compile only into the comparator
// binary (CHAT_ARTPOOL_OLD_COMPARATOR) and serve that read-only comparator
// exclusively; they are not a production path.
// ---------------------------------------------------------------------------

#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
chat::NodeAllocator* g_arena = nullptr;
const std::vector<uint64_t>* g_loadKeys = nullptr;

void* poolMallocTrampoline(size_t size) {
    if (g_arena == nullptr) {
        throw RuntimeError("pool callback has no active arena");
    }
    return g_arena->allocateNode(size, 64);
}

void loadKeyTrampoline(TID tid, Key& key) {
    if (g_loadKeys == nullptr || tid == 0 || tid > g_loadKeys->size()) {
        throw RuntimeError("loadKey received TID " + std::to_string(tid) +
                           " outside the loaded key array");
    }
    key.setInt((*g_loadKeys)[tid - 1]);
}
#else
struct TreeContext {
    chat::NodeAllocator* allocator;
};

void* allocateFromContext(void* context, size_t size, size_t alignment) {
    if (context == nullptr || static_cast<TreeContext*>(context)->allocator == nullptr) {
        throw RuntimeError("pool callback has no active arena");
    }
    if (alignment > 64) {
        throw RuntimeError("arena cannot satisfy requested node alignment " +
                           std::to_string(alignment));
    }
    return static_cast<TreeContext*>(context)->allocator->allocateNode(size, alignment);
}

void* allocateOwnedFromContext(void* context, size_t size, size_t alignment) {
    if (context == nullptr || static_cast<TreeContext*>(context)->allocator == nullptr) {
        throw RuntimeError("owned allocation callback has no active allocator");
    }
    return static_cast<TreeContext*>(context)->allocator->allocateOwned(size, alignment);
}

void deallocateOwnedFromContext(void* context, void* address, size_t size,
                                size_t alignment) {
    if (context != nullptr && static_cast<TreeContext*>(context)->allocator != nullptr) {
        static_cast<TreeContext*>(context)->allocator->releaseOwned(address, size, alignment);
    }
}
#endif

// ---------------------------------------------------------------------------
// Measured phases
// ---------------------------------------------------------------------------

// Single lookup adapter per build: the production B1 tree takes the int64 key
// directly; the read-only CHAT_OLD comparator tree takes its 8-byte Key.
uint64_t treeLookup(const ARTPOOL_OLC::Tree& tree, uint64_t key) {
#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
    Key k;
    k.setInt(key);
    return tree.lookup(k);
#else
    return tree.lookup(static_cast<std::int64_t>(key));
#endif
}

class PhaseGate {
public:
    explicit PhaseGate(uint32_t workers) : workers_(workers) {}

    void workerReadyAndWait() {
        ready_.fetch_add(1, std::memory_order_release);
        while (!go_.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void workerDone() {
        if (completed_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers_) {
            finishedAt_ = std::chrono::steady_clock::now();
            allDone_.store(true, std::memory_order_release);
            allDone_.notify_one();
        }
    }

    double startAndWait() {
        while (ready_.load(std::memory_order_acquire) != workers_) {
            std::this_thread::yield();
        }
        const auto startedAt = std::chrono::steady_clock::now();
        go_.store(true, std::memory_order_release);
        while (!allDone_.load(std::memory_order_acquire)) {
            allDone_.wait(false, std::memory_order_acquire);
        }
        return std::chrono::duration<double>(finishedAt_ - startedAt).count();
    }

private:
    uint32_t workers_;
    std::atomic<uint32_t> ready_{0};
    std::atomic<uint32_t> completed_{0};
    std::atomic<bool> go_{false};
    std::atomic<bool> allDone_{false};
    std::chrono::steady_clock::time_point finishedAt_{};
};

// Inserts keys[begin, end) of every worker chunk with TID = index + 1. The
// The gate keeps startup out of the measured window. The last worker records
// t1, and joins happen after the measured interval.
double runInsertPhase(ARTPOOL_OLC::Tree& tree, const std::vector<uint64_t>& keys,
                      size_t first, size_t last, uint32_t threads,
                      chat::NodeAllocator& allocator) {
    const size_t n = last - first;
    PhaseGate gate(threads);
    std::vector<std::string> errors(threads);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (uint32_t t = 0; t < threads; ++t) {
        const size_t begin = first + n * t / threads;
        const size_t end = first + n * (t + 1) / threads;
        workers.emplace_back([&, t, begin, end] {
            try {
                auto binding = allocator.bindWorker(t);
#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
                ARTPOOL::ThreadInfo threadInfo = tree.getThreadInfo();
#endif
                gate.workerReadyAndWait();
                for (size_t i = begin; i < end; ++i) {
                    if (g_abort.load(std::memory_order_relaxed)) {
                        break;
                    }
#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
                    Key k;
                    k.setInt(keys[i]);
                    tree.insert(k, static_cast<TID>(i + 1), threadInfo);
#else
                    tree.insert(static_cast<std::int64_t>(keys[i]),
                                static_cast<std::uint64_t>(i + 1));
#endif
                }
            } catch (const std::exception& e) {
                g_abort.store(true, std::memory_order_relaxed);
                errors[t] = e.what();
            } catch (...) {
                g_abort.store(true, std::memory_order_relaxed);
                errors[t] = "unknown exception";
            }
            gate.workerDone();
        });
    }
    const double elapsedSec = gate.startAndWait();
    for (auto& worker : workers) {
        worker.join();
    }
    for (const auto& error : errors) {
        if (!error.empty()) {
            throw RuntimeError("insert worker failed: " + error);
        }
    }
    return elapsedSec;
}

struct ReadPhaseResult {
    double elapsedSec = 0.0;
    uint64_t hits = 0;
    std::vector<uint64_t> latenciesNs;  // empty when timing is disabled
};

ReadPhaseResult runReadPhase(const ARTPOOL_OLC::Tree& tree,
                             const std::vector<uint64_t>& keys, uint32_t threads,
                             bool measureLatency) {
    const size_t n = keys.size();
    PhaseGate gate(threads);
    std::vector<std::string> errors(threads);
    std::vector<uint64_t> hits(threads, 0);
    std::vector<std::vector<uint64_t>> perThreadLatencies(threads);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (uint32_t t = 0; t < threads; ++t) {
        const size_t begin = n * t / threads;
        const size_t end = n * (t + 1) / threads;
        workers.emplace_back([&, t, begin, end] {
            if (measureLatency) {
                perThreadLatencies[t].reserve(end - begin);
            }
            gate.workerReadyAndWait();
            uint64_t localHits = 0;
            try {
                for (size_t i = begin; i < end; ++i) {
                    uint64_t tid;
                    if (measureLatency) {
                        const auto opStart = std::chrono::steady_clock::now();
                        tid = treeLookup(tree, keys[i]);
                        const auto opEnd = std::chrono::steady_clock::now();
                        perThreadLatencies[t].push_back(static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(opEnd -
                                                                                 opStart)
                                .count()));
                    } else {
                        tid = treeLookup(tree, keys[i]);
                    }
                    if (tid != 0) {
                        ++localHits;
                    }
                }
            } catch (const std::exception& e) {
                g_abort.store(true, std::memory_order_relaxed);
                errors[t] = e.what();
            } catch (...) {
                g_abort.store(true, std::memory_order_relaxed);
                errors[t] = "unknown exception";
            }
            hits[t] = localHits;
            gate.workerDone();
        });
    }
    const double elapsedSec = gate.startAndWait();
    for (auto& worker : workers) {
        worker.join();
    }
    for (const auto& error : errors) {
        if (!error.empty()) {
            throw RuntimeError("read worker failed: " + error);
        }
    }

    ReadPhaseResult result;
    result.elapsedSec = elapsedSec;
    result.hits = std::accumulate(hits.begin(), hits.end(), uint64_t{0});
    if (measureLatency) {
        size_t total = 0;
        for (const auto& v : perThreadLatencies) {
            total += v.size();
        }
        result.latenciesNs.reserve(total);
        for (auto& v : perThreadLatencies) {
            result.latenciesNs.insert(result.latenciesNs.end(), v.begin(), v.end());
        }
    }
    return result;
}

// Single-threaded sanity check after the load phase: a bounded sample of keys
// must resolve to a TID whose stored key equals the probed key. The key array
// read is harness-side identity evidence, never a tree key source.
void verifyLoadSample(const ARTPOOL_OLC::Tree& tree, const std::vector<uint64_t>& keys) {
    const size_t n = keys.size();
    const size_t probes = std::min<size_t>(n, 64);
    for (size_t s = 0; s < probes; ++s) {
        const size_t i = (n * s) / probes;
        const uint64_t tid = treeLookup(tree, keys[i]);
        if (tid == 0 || tid > n || keys[tid - 1] != keys[i]) {
            throw RuntimeError("post-load verification failed at record " +
                               std::to_string(i));
        }
    }
}

struct LatencySummary {
    uint64_t count = 0;
    double avgNs = 0.0;
    uint64_t p50Ns = 0;
    uint64_t p95Ns = 0;
    uint64_t p99Ns = 0;
    uint64_t maxNs = 0;
};

LatencySummary summarizeLatencies(std::vector<uint64_t>& samples) {
    LatencySummary summary;
    if (samples.empty()) {
        return summary;
    }
    std::sort(samples.begin(), samples.end());
    summary.count = samples.size();
    const long double sum =
        std::accumulate(samples.begin(), samples.end(), static_cast<long double>(0));
    summary.avgNs = static_cast<double>(sum / samples.size());
    auto percentile = [&](double p) {
        size_t rank = static_cast<size_t>(std::ceil(p / 100.0 * samples.size()));
        if (rank == 0) {
            rank = 1;
        }
        return samples[rank - 1];
    };
    summary.p50Ns = percentile(50.0);
    summary.p95Ns = percentile(95.0);
    summary.p99Ns = percentile(99.0);
    summary.maxNs = samples.back();
    return summary;
}

// ---------------------------------------------------------------------------
// Metrics output
// ---------------------------------------------------------------------------

struct Metrics {
    Mode mode;
    uint64_t records;
    uint64_t totalRecords;
    uint32_t threads;
    long numaNode;
    double elapsedSec;
    uint64_t poolBytes;
    uint64_t poolBytesUsed;
    bool measureLatency;
    uint64_t warmupRecords = 0;
    uint64_t measureRecords = 0;
    std::string physCpus;
    // Mode c extras.
    uint64_t loadRecords = 0;
    double loadElapsedSec = 0.0;
    uint64_t hits = 0;
    LatencySummary latency;
};

double opsPerSec(uint64_t records, double elapsedSec) {
    return records / std::max(elapsedSec, 1e-9);
}

const char* allocatorName() {
#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
    return "old-thread-local";
#else
    return "thread-local";
#endif
}

std::string metricsToJson(const Metrics& m) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\n";
    out << "  \"schema_version\": 2,\n";
#ifndef CHAT_ARTPOOL_OLD_COMPARATOR
    // B1-only CLI contract (b1-cleanup Task 5): identifies the measured
    // source snapshot — the production B1 inline child-slot tree.
    out << "  \"tree_representation\": \"b1-inline-child-slot\",\n";
#endif
    out << "  \"mode\": \"" << (m.mode == Mode::Load ? "load" : "c") << "\",\n";
    out << "  \"allocator\": \"" << allocatorName() << "\",\n";
    out << "  \"total_records\": " << m.totalRecords << ",\n";
    out << "  \"warmup_records\": " << m.warmupRecords << ",\n";
    out << "  \"measured_records\": " << m.measureRecords << ",\n";
    // Compatibility field retained for one schema transition.
    out << "  \"measure_records\": " << m.measureRecords << ",\n";
    if (!m.physCpus.empty()) out << "  \"phys_cpus\": \"" << m.physCpus << "\",\n";
    out << "  \"records\": " << m.records << ",\n";
    out << "  \"threads\": " << m.threads << ",\n";
    out << "  \"numa_node\": " << m.numaNode << ",\n";
    out << std::fixed;
    out.precision(6);
    out << "  \"elapsed_sec\": " << m.elapsedSec << ",\n";
    out.precision(2);
    out << "  \"ops_per_sec\": " << opsPerSec(m.records, m.elapsedSec) << ",\n";
    out << "  \"pool_bytes\": " << m.poolBytes << ",\n";
    out << "  \"pool_bytes_used\": " << m.poolBytesUsed << ",\n";
    if (m.mode == Mode::C) {
        out << "  \"transaction_records\": " << m.records << ",\n";
        out << "  \"load_records\": " << m.loadRecords << ",\n";
        out.precision(6);
        out << "  \"load_elapsed_sec\": " << m.loadElapsedSec << ",\n";
        out.precision(2);
        out << "  \"load_ops_per_sec\": " << opsPerSec(m.measureRecords, m.loadElapsedSec)
            << ",\n";
        out << "  \"hits\": " << m.hits << ",\n";
        out << "  \"misses\": " << (m.records - m.hits) << ",\n";
    }
    if (m.mode == Mode::C && m.measureLatency) {
        out << "  \"latency\": {\n";
        out << "    \"count\": " << m.latency.count << ",\n";
        out.precision(2);
        out << "    \"avg_ns\": " << m.latency.avgNs << ",\n";
        out << "    \"p50_ns\": " << m.latency.p50Ns << ",\n";
        out << "    \"p95_ns\": " << m.latency.p95Ns << ",\n";
        out << "    \"p99_ns\": " << m.latency.p99Ns << ",\n";
        out << "    \"max_ns\": " << m.latency.maxNs << "\n";
        out << "  }\n";
    } else {
        out << "  \"latency\": null\n";
    }
    out << "}\n";
    return out.str();
}

void writeMetricsFile(const std::string& path, const std::string& content) {
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        throw RuntimeError("cannot open metrics output file: " + path);
    }
    out << content;
    out.flush();
    if (!out.good()) {
        throw RuntimeError("failed to write metrics output file: " + path);
    }
}

void printSummary(const Metrics& m, const std::string& outputPath) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
#ifndef CHAT_ARTPOOL_OLD_COMPARATOR
    out << "tree_representation: b1-inline-child-slot\n";
#endif
    out << "mode: " << (m.mode == Mode::Load ? "load" : "c") << "\n";
    out << "allocator: " << allocatorName() << "\n";
    out << "total_records: " << m.totalRecords << "\n";
    out << "warmup_records: " << m.warmupRecords << "\n";
    out << "measured_records: " << m.measureRecords << "\n";
    if (!m.physCpus.empty()) out << "phys_cpus: " << m.physCpus << "\n";
    if (m.mode == Mode::C) {
        out << "load_records: " << m.loadRecords << "\n";
        out << std::fixed;
        out.precision(6);
        out << "load_elapsed_sec: " << m.loadElapsedSec << "\n";
        out.precision(2);
        out << "load_ops_per_sec: " << opsPerSec(m.measureRecords, m.loadElapsedSec) << "\n";
    }
    out << "records: " << m.records << "\n";
    out << "threads: " << m.threads << "\n";
    out << "numa_node: " << m.numaNode << "\n";
    out << std::fixed;
    out.precision(6);
    out << "elapsed_sec: " << m.elapsedSec << "\n";
    out.precision(2);
    out << "ops_per_sec: " << opsPerSec(m.records, m.elapsedSec) << "\n";
    out << "pool_bytes: " << m.poolBytes << "\n";
    out << "pool_bytes_used: " << m.poolBytesUsed << "\n";
    if (m.mode == Mode::C) {
        out << "hits: " << m.hits << "\n";
        out << "misses: " << (m.records - m.hits) << "\n";
        if (m.measureLatency) {
            out.precision(2);
            out << "latency_avg_ns: " << m.latency.avgNs << "\n";
            out << "latency_p50_ns: " << m.latency.p50Ns << "\n";
            out << "latency_p95_ns: " << m.latency.p95Ns << "\n";
            out << "latency_p99_ns: " << m.latency.p99Ns << "\n";
            out << "latency_max_ns: " << m.latency.maxNs << "\n";
        } else {
            out << "latency: disabled (--no-latency)\n";
        }
    }
    out << "output: " << outputPath << "\n";
    std::cout << out.str();
}

// The balanced prebuild (Tree::buildBalancedTree, non-negative first-byte
// half) allocates 128 second-level N256 nodes plus 128 * 256 third-level
// N256 nodes from the pool. kPrebuildPoolBytes covers the 32768 third-level
// nodes; the 128 second-level nodes (128 * align64(sizeof(N256)) < 1 MiB)
// are absorbed by the +1 MiB headroom in kMinPoolBytes below. Fail early
// with a clear message when the arena cannot hold the prebuild.
constexpr uint64_t kPrebuildPoolBytes =
    128ull * 256ull * ((sizeof(ARTPOOL_OLC::N256) + 63) & ~uint64_t{63});

void validateNuma(const Config& cfg) {
    if (numa_available() != 0) {
        throw RuntimeError("NUMA is not available on this system");
    }
    const int maxNode = numa_max_node();
    if (cfg.numaNode > maxNode) {
        throw UsageError("--numa must be in [0, " + std::to_string(maxNode) + "], got " +
                         std::to_string(cfg.numaNode));
    }
}

inline int run(int argc, char** argv) {
    try {
        const Config cfg = parseArgs(argc, argv);
        validateNuma(cfg);
        constexpr uint64_t kMinPoolBytes = kPrebuildPoolBytes + (1ull << 20);
        if (cfg.poolBytes < kMinPoolBytes) {
            throw UsageError("--pool-bytes too small for the balanced prebuild; need at "
                             "least " +
                             std::to_string(kMinPoolBytes) + " bytes");
        }

        const std::string& loadPath = (cfg.mode == Mode::Load) ? cfg.input : cfg.loadInput;
        std::vector<uint64_t> loadKeys = parseWorkloadFile(loadPath, "INSERT");
        std::vector<uint64_t> txnKeys;
        if (cfg.mode == Mode::C) {
            txnKeys = parseWorkloadFile(cfg.input, "READ");
        }
        const uint64_t warmupRecords = cfg.haveWarmup ? cfg.warmupRecords : 0;
        const uint64_t measureRecords = cfg.haveWarmup ? cfg.measureRecords : loadKeys.size();
        if (warmupRecords + measureRecords != loadKeys.size()) {
            throw UsageError("warmup-records + measure-records must equal load workload records");
        }

        Metrics metrics;
        metrics.mode = cfg.mode;
        metrics.totalRecords = loadKeys.size();
        metrics.threads = cfg.threads;
        metrics.numaNode = cfg.numaNode;
        metrics.poolBytes = cfg.poolBytes;
        metrics.measureLatency = cfg.measureLatency;
        metrics.warmupRecords = warmupRecords;
        metrics.measureRecords = measureRecords;
        metrics.physCpus = cfg.physCpus;

        {
            chat::NodeAllocator allocator(chat::NumaArenaConfig{
                static_cast<int>(cfg.numaNode), cfg.poolBytes,
                kPrebuildPoolBytes + (1ull << 20), cfg.threads});
#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
            g_arena = &allocator;
            g_loadKeys = &loadKeys;
#endif
            g_abort.store(false, std::memory_order_relaxed);

#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
            ARTPOOL_OLC::Tree tree(&loadKeyTrampoline, &poolMallocTrampoline);
#else
            TreeContext treeContext{&allocator};
            ARTPOOL_OLC::Tree tree(ARTPOOL_OLC::TreeCallbacks{
                &treeContext, &allocateFromContext, &allocateOwnedFromContext,
                &deallocateOwnedFromContext});
#endif
#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
            tree.initDirectNodes(static_cast<uint64_t>(cfg.numaNode));
#else
            tree.initDirectNodes();
#endif
            {
                auto prebuildBinding = allocator.bindPrebuild();
                tree.buildBalancedTree();
            }

            (void)runInsertPhase(tree, loadKeys, 0, warmupRecords, cfg.threads,
                                 allocator);
            const double loadElapsed =
                runInsertPhase(tree, loadKeys, warmupRecords, loadKeys.size(),
                               cfg.threads, allocator);
            verifyLoadSample(tree, loadKeys);

            if (cfg.mode == Mode::Load) {
                metrics.records = measureRecords;
                metrics.elapsedSec = loadElapsed;
            } else {
                ReadPhaseResult readResult =
                    runReadPhase(tree, txnKeys, cfg.threads, cfg.measureLatency);
                metrics.records = txnKeys.size();
                metrics.elapsedSec = readResult.elapsedSec;
                metrics.loadRecords = loadKeys.size();
                metrics.loadElapsedSec = loadElapsed;
                metrics.hits = readResult.hits;
                if (cfg.measureLatency) {
                    metrics.latency = summarizeLatencies(readResult.latenciesNs);
                }
            }
            metrics.poolBytesUsed = allocator.stats().used;
        }  // Tree is destroyed before its allocator and NUMA arena.

#ifdef CHAT_ARTPOOL_OLD_COMPARATOR
        g_loadKeys = nullptr;
        g_arena = nullptr;
#endif
        const std::string json = metricsToJson(metrics);
        writeMetricsFile(cfg.output, json);
        printSummary(metrics, cfg.output);
        return 0;
    } catch (const UsageError& e) {
        if (std::strlen(e.what()) > 0) {
            std::cerr << "error: " << e.what() << "\n";
        }
        std::cerr << kUsage;
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace artpool_benchmark
