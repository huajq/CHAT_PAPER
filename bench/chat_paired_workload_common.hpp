#ifndef CHAT_PAIRED_WORKLOAD_COMMON_HPP
#define CHAT_PAIRED_WORKLOAD_COMMON_HPP

// Task 8 (变更 2): strictly paired workload driver — shared types, argument
// parsing and JSON emission for BOTH sides (the current binary and the old
// binary are separate executables because both define ARTPOOL_OLC::Tree).
//
// Each side runs the identical two-phase sequence over the same formal
// corpus (loadc_zipf_int_100M.dat), and the checker pairs the two sides'
// outputs round by round:
//
//   LOAD  : warm 80 M (untimed; new: direct-install Base, old:
//           func0_rtree warm_insert) + timed 20 M insert (new: put ->
//           write-path rotation/flush/enqueue/drain/ack; old: rtree::insert
//           inline flush with CN cooperation). The timed window covers the
//           full write path. finishPendingFlush() (new tail drain) runs
//           OUTSIDE the timed window.
//   READ  : sync-vs-sync over the historical-headline corpus (82% base /
//           14% frozen / 4% active, matching the Task 7E formal cell).
//           new: lookupDirect (active -> frozen -> Base); old: sync
//           rtree::lookup (mem -> imm -> base_table_[k[0]*cn/128]). Only
//           hit/miss and throughput are compared — the old TID and the new
//           logicalValue are not byte-comparable by design.
//
// The JSON rows extend the direct-read/3 schema (schema_version 4), adding
// the "paired-workload" / "sync-read" scope fields. Both sides emit the
// SAME formal cell identity (schema, mode, scenario, wn_numa, cn_numa,
// rounds) and the same workload/corpus SHA-256 so the checker can pair them.
//
// Fixed paper topology (mirrors workload.cpp and the Task 7E formal cell):
//   WN  numa {0,4}, 48 threads per WN; CN numa {1,2,3,5,6,7}, 48 threads per
//   CN (288 transport lanes); 5 s settle between LOAD and READ.

#include "rotation_benchmark_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <pthread.h>
#include <sched.h>

namespace paired_workload {

using rotation_benchmark::Sha256;

struct UsageError : std::runtime_error { using std::runtime_error::runtime_error; };
struct RuntimeError : std::runtime_error { using std::runtime_error::runtime_error; };

// Formal load-file offsets (the LOAD file is exactly 100 M INSERT lines).
constexpr std::size_t kWarmRecords = 80'000'000;   // direct to Base (both sides)
constexpr std::size_t kMeasureRecords = 20'000'000;  // timed write-path insert
constexpr std::size_t kTotalRecords = 100'000'000;

// Paper topology / thread counts (mirrors workload.cpp wn_numa/cn_numa and
// the Task 7E formal cell).
constexpr std::array<int, 2> kWorkingNuma{0, 4};
constexpr std::array<int, 6> kCooperativeNuma{1, 2, 3, 5, 6, 7};
constexpr std::size_t kThreadsPerSocket = 48;
constexpr std::size_t kWorkerThreads = kThreadsPerSocket * 2;      // 96 WN writers
constexpr std::size_t kTransportLanes = kThreadsPerSocket * 6;     // 288 CN consumers
constexpr std::size_t kCooperationThreads = kTransportLanes;      // old CN helpers
// The 5 s settle between LOAD and READ (workload.cpp:533-534).
constexpr std::chrono::seconds kSettle{5};

// Historical-headline distribution (Task 7E formal cell): 80 M base +
// 15 M frozen + 5 M active over the 100 M corpus, 50 M READ ops.
constexpr std::size_t kBaseRecords = 80'000'000;
constexpr std::size_t kFrozenRecords = 15'000'000;
constexpr std::size_t kActiveRecords = 5'000'000;

// WN reader threads for the sync READ (Task 7E evidence: 16 readers).
constexpr std::size_t kReaderThreads = 16;
constexpr std::size_t kReaderOpsPerRound = 50'000'000;

enum class Phase : std::uint8_t { Load, Read };
// The legacy paired-workload checker owns the Direct cell.  Delegated/Auto
// use a separate schema/campaign, so adding this switch never changes that
// established sync-vs-sync comparison.
enum class ReadPath : std::uint8_t { Direct, Delegated, Auto, OldCoro };

// The established paired-workload checker owns the 16-reader direct control.
// The delegated-read paper campaign needs an otherwise identical direct
// control on the 96 existing WN workload cores.  Keep this an explicit
// benchmark adapter selection so the historical direct CLI and JSON schema
// remain unchanged by default.
enum class ReadWorkerTopology : std::uint8_t { Sync16, Paper96 };

inline const char* readPathName(ReadPath path) noexcept {
    switch (path) {
    case ReadPath::Direct: return "direct";
    case ReadPath::Delegated: return "delegated";
    case ReadPath::Auto: return "auto";
    case ReadPath::OldCoro: return "coro";
    }
    return "invalid";
}

struct ThreadRange { std::size_t begin{}; std::size_t end{}; };
constexpr ThreadRange rangeFor(std::size_t n, std::size_t threads,
                               std::size_t threadIndex) noexcept {
    return {n * threadIndex / threads, n * (threadIndex + 1) / threads};
}

struct Config {
    bool current = true;
    Phase phase{Phase::Load};
    std::filesystem::path loadInput, readInput, output;
    std::size_t rounds = 1, warmup = 0;
    std::string physCpus, cnCpus, sourceSnapshotId, sourceManifestSha256;
    std::string interferenceState;
    std::size_t retryIndex = 0;
    std::vector<int> wnRequestedCpus, cnRequestedCpus;
    // Current-side sizing.
    std::size_t arenaBytes = 0, prebuildBytes = 0, ringCapacity = 0;
    std::size_t baseWorkerArenaBytes = 0;
    // Old-side sizing (base-table bump arena).
    std::size_t baseTableBytes = 0;
    // Smoke override: 0 disables (full 100 M corpus / 50 M READ).
    std::size_t smokeRecords = 0, smokeReads = 0;
    // Diagnostic ablation: when > 0, overrides the per-WN generation write
    // limit (and rotation threshold), e.g. to suppress rotation entirely.
    std::size_t generationWriteLimit = 0;
    // Diagnostic ablation: when > 0, the timed band is [80M, 80M + N) instead
    // of [80M, 100M), keeping the generation limit unchanged. Used to measure
    // the put rate BEFORE the first flush triggers.
    std::size_t measureRecords = 0;
    // Diagnostic ablation: when true, writers scan and route the band but skip
    // the put() call entirely. Measures driver-loop cost alone.
    bool scanOnly = false;
    // Diagnostic-only per-put protocol counters. Disabled for performance
    // baselines so the counter branches do not contaminate the hot path.
    bool protocolStats = false;
    // Current delegated-read mode. Direct remains the default to preserve the
    // historical sync direct formal cell and its checker unchanged.
    ReadPath readPath = ReadPath::Direct;
    std::size_t delegatedCoroutines = 3;
    std::size_t delegatedBatchCapacity = 32;
    ReadWorkerTopology readWorkerTopology = ReadWorkerTopology::Sync16;
    // Empty means the build's single production adapter default. `auto`
    // builds accept cpp20/boost here only for controlled A/B runs.
    std::string coroutineRuntime;
};

inline std::size_t number(std::string_view value, const char* flag, bool allowZero = false) {
    std::size_t out{};
    const auto result = std::from_chars(value.data(), value.data() + value.size(), out);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
        (!allowZero && out == 0))
        throw UsageError(std::string("invalid value for ") + flag);
    return out;
}

inline std::vector<int> cpuList(std::string_view text, const char* flag) {
    std::vector<int> cpus;
    std::set<int> unique;
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        const std::size_t comma = text.find(',', cursor);
        const std::string_view item = text.substr(
            cursor, comma == std::string_view::npos ? text.size() - cursor
                                                    : comma - cursor);
        if (item.empty()) throw UsageError(std::string("invalid value for ") + flag);
        const std::size_t dash = item.find('-');
        auto parseCpu = [&](std::string_view value) {
            int cpu = -1;
            const auto result = std::from_chars(
                value.data(), value.data() + value.size(), cpu);
            if (result.ec != std::errc{} ||
                result.ptr != value.data() + value.size() || cpu < 0 ||
                cpu >= CPU_SETSIZE)
                throw UsageError(std::string("invalid value for ") + flag);
            return cpu;
        };
        const int first = parseCpu(item.substr(0, dash));
        const int last = dash == std::string_view::npos
                             ? first
                             : parseCpu(item.substr(dash + 1));
        if (last < first) throw UsageError(std::string("invalid range for ") + flag);
        for (int cpu = first; cpu <= last; ++cpu) {
            if (!unique.insert(cpu).second)
                throw UsageError(std::string(flag) + " contains a duplicate CPU");
            cpus.push_back(cpu);
        }
        if (comma == std::string_view::npos) break;
        cursor = comma + 1;
    }
    if (cpus.empty()) throw UsageError(std::string(flag) + " must not be empty");
    return cpus;
}

inline int pinCurrentThread(int cpu, const char* role) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    const int error = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (error != 0)
        throw RuntimeError(std::string("failed to pin ") + role + " to CPU " +
                           std::to_string(cpu) + ": " +
                           std::system_category().message(error));
    const int observed = sched_getcpu();
    if (observed != cpu)
        throw RuntimeError(std::string(role) + " observed CPU " +
                           std::to_string(observed) + " after requesting " +
                           std::to_string(cpu));
    return observed;
}

inline Config parseArgs(int argc, char** argv, bool current) {
    if (argc == 2 && std::string_view(argv[1]) == "--help")
        throw UsageError("help requested");
    Config c;
    c.current = current;
    std::unordered_map<std::string, std::string> values;
    const std::unordered_set<std::string> common{
        "--phase", "--load-input", "--read-input", "--output", "--rounds",
        "--warmup", "--phys-cpus", "--cn-cpus", "--source-snapshot-id",
        "--source-manifest-sha256", "--interference-state", "--retry-index",
        "--smoke-records", "--smoke-reads", "--read-path"};
    const std::unordered_set<std::string> currentOnly{
        "--arena-bytes", "--prebuild-bytes", "--ring-capacity",
        "--base-worker-arena-bytes", "--protocol-stats",
        "--generation-write-limit", "--measure-records", "--scan-only",
        "--delegated-coroutines", "--delegated-batch-capacity",
        "--coroutine-runtime", "--read-worker-topology"};
    const std::unordered_set<std::string> oldOnly{"--base-table-bytes"};
    for (int i = 1; i < argc; i += 2) {
        const std::string flag = argv[i];
        if (i + 1 >= argc || flag.rfind("--", 0) != 0)
            throw UsageError("option requires a value: " + flag);
        if (!common.contains(flag) && !(current && currentOnly.contains(flag)) &&
            !(!current && oldOnly.contains(flag)))
            throw UsageError("unknown option: " + flag);
        if (!values.emplace(flag, argv[i + 1]).second)
            throw UsageError("duplicate option: " + flag);
    }
    auto required = [&](const char* key) -> const std::string& {
        auto it = values.find(key);
        if (it == values.end()) throw UsageError(std::string("missing ") + key);
        return it->second;
    };
    const std::string& phase = required("--phase");
    if (phase == "load") c.phase = Phase::Load;
    else if (phase == "read") c.phase = Phase::Read;
    else throw UsageError("unknown phase");
    c.loadInput = required("--load-input");
    c.output = required("--output");
    c.rounds = number(required("--rounds"), "--rounds");
    c.warmup = number(required("--warmup"), "--warmup", true);
    c.physCpus = required("--phys-cpus");
    c.cnCpus = required("--cn-cpus");
    c.wnRequestedCpus = cpuList(c.physCpus, "--phys-cpus");
    c.cnRequestedCpus = cpuList(c.cnCpus, "--cn-cpus");
    // The write path spawns 96 WN producers (48 per socket) in BOTH phases:
    // LOAD inserts the timed 20 M band, and READ builds the frozen/active
    // read state. The READ phase's 16 reader threads then use the first 16 of
    // those same CPUs. So every phase needs the full 96-CPU WN set.
    if (c.wnRequestedCpus.size() < kWorkerThreads)
        throw UsageError("--phys-cpus must provide one CPU per WN producer (96)");
    std::set<int> wn(c.wnRequestedCpus.begin(), c.wnRequestedCpus.end());
    for (const int cpu : c.cnRequestedCpus) {
        if (wn.contains(cpu))
            throw UsageError("WN and CN physical CPU roles must not overlap");
    }
    c.interferenceState = required("--interference-state");
    c.retryIndex = number(required("--retry-index"), "--retry-index", true);
    c.sourceSnapshotId = required("--source-snapshot-id");
    c.sourceManifestSha256 = required("--source-manifest-sha256");
    if (c.phase == Phase::Read) c.readInput = required("--read-input");
    if (auto it = values.find("--smoke-records"); it != values.end())
        c.smokeRecords = number(it->second, "--smoke-records", true);
    if (auto it = values.find("--smoke-reads"); it != values.end())
        c.smokeReads = number(it->second, "--smoke-reads", true);
    if (current) {
        if (auto it = values.find("--read-path"); it != values.end()) {
            if (it->second == "direct") c.readPath = ReadPath::Direct;
            else if (it->second == "delegated") c.readPath = ReadPath::Delegated;
            else if (it->second == "auto") c.readPath = ReadPath::Auto;
            else throw UsageError("--read-path must be direct, delegated, or auto");
        }
        if (auto it = values.find("--delegated-coroutines"); it != values.end())
            c.delegatedCoroutines = number(it->second, "--delegated-coroutines");
        if (auto it = values.find("--delegated-batch-capacity"); it != values.end())
            c.delegatedBatchCapacity =
                number(it->second, "--delegated-batch-capacity");
        if (auto it = values.find("--read-worker-topology"); it != values.end()) {
            if (it->second == "sync16") {
                c.readWorkerTopology = ReadWorkerTopology::Sync16;
            } else if (it->second == "paper96") {
                c.readWorkerTopology = ReadWorkerTopology::Paper96;
            } else {
                throw UsageError("--read-worker-topology must be sync16 or paper96");
            }
        }
        if (auto it = values.find("--coroutine-runtime"); it != values.end()) {
            if (it->second != "cpp20" && it->second != "boost")
                throw UsageError("--coroutine-runtime must be cpp20 or boost");
            c.coroutineRuntime = it->second;
        }
        if (auto it = values.find("--protocol-stats"); it != values.end()) {
            const std::size_t enabled = number(it->second, "--protocol-stats", true);
            if (enabled > 1) throw UsageError("--protocol-stats must be 0 or 1");
            c.protocolStats = enabled != 0;
        }
        if (auto it = values.find("--generation-write-limit"); it != values.end())
            c.generationWriteLimit =
                number(it->second, "--generation-write-limit");
        if (auto it = values.find("--measure-records"); it != values.end()) {
            c.measureRecords = number(it->second, "--measure-records");
            if (c.measureRecords > kMeasureRecords)
                throw UsageError("--measure-records must not exceed 20000000");
        }
        if (auto it = values.find("--scan-only"); it != values.end()) {
            const std::size_t enabled = number(it->second, "--scan-only", true);
            if (enabled > 1) throw UsageError("--scan-only must be 0 or 1");
            c.scanOnly = enabled != 0;
        }
    } else if (auto it = values.find("--read-path"); it != values.end()) {
        if (it->second == "direct") c.readPath = ReadPath::Direct;
        else if (it->second == "coro") c.readPath = ReadPath::OldCoro;
        else throw UsageError("old --read-path must be direct or coro");
    }
    if (current) {
        c.arenaBytes = number(required("--arena-bytes"), "--arena-bytes");
        c.prebuildBytes = number(required("--prebuild-bytes"), "--prebuild-bytes");
        c.ringCapacity = number(required("--ring-capacity"), "--ring-capacity");
        c.baseWorkerArenaBytes =
            number(required("--base-worker-arena-bytes"), "--base-worker-arena-bytes");
    } else {
        c.baseTableBytes = number(required("--base-table-bytes"), "--base-table-bytes");
    }
    if (c.cnRequestedCpus.size() != kTransportLanes)
        throw UsageError("--cn-cpus must provide exactly 288 CPUs for the paper topology");
    return c;
}

// ---- formal corpus helpers --------------------------------------------------

inline std::vector<std::uint64_t> parseKeys(const std::filesystem::path& path,
                                            std::string_view verb) {
    std::ifstream in(path);
    if (!in) throw RuntimeError("cannot open " + path.string());
    std::vector<std::uint64_t> keys;
    std::string op, extra;
    std::uint64_t key;
    while (in >> op >> key) {
        if (op != verb) throw RuntimeError("unexpected workload operation in " + path.string());
        keys.push_back(key);
    }
    if (!in.eof()) throw RuntimeError("malformed workload: " + path.string());
    return keys;
}

inline std::vector<std::uint64_t> parseKeysPrefix(const std::filesystem::path& path,
                                                  std::string_view verb,
                                                  std::size_t limit) {
    std::ifstream in(path);
    if (!in) throw RuntimeError("cannot open " + path.string());
    std::vector<std::uint64_t> keys;
    keys.reserve(limit);
    std::string op;
    std::uint64_t key;
    while (keys.size() < limit && in >> op >> key) {
        if (op != verb) throw RuntimeError("unexpected workload operation in " + path.string());
        keys.push_back(key);
    }
    if (keys.size() != limit && !in.eof())
        throw RuntimeError("malformed workload: " + path.string());
    return keys;
}

inline std::string sha256File(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw RuntimeError("cannot open " + path.string());
    Sha256 hasher;
    std::array<std::uint8_t, 1 << 20> buffer{};
    while (in) {
        in.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        const std::streamsize bytes = in.gcount();
        if (bytes > 0) hasher.update(buffer.data(), static_cast<std::size_t>(bytes));
    }
    if (!in.eof()) throw RuntimeError("failed reading " + path.string());
    return hasher.hexDigest();
}

inline std::string binarySha256() {
    std::error_code ec;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) throw RuntimeError("cannot resolve /proc/self/exe");
    return sha256File(self);
}

inline std::uint64_t mix64(std::uint64_t value) noexcept {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

// Logical layer of a corpus record (identical on both sides): the first
// kBaseRecords are Base, the next kFrozenRecords are Frozen, the rest are
// Active. Same classification as the Task 7E historical-headline cell.
enum class LogicalLayer : std::uint8_t { Miss, Active, Frozen, Base };
inline LogicalLayer layerOf(std::size_t index) noexcept {
    if (index < kBaseRecords) return LogicalLayer::Base;
    if (index < kBaseRecords + kFrozenRecords) return LogicalLayer::Frozen;
    return LogicalLayer::Active;
}

// A read query: the key plus its authoritative source layer (used for the
// hit/miss and layer distribution only; value equality is NOT compared).
struct Query {
    std::uint64_t key{};
    LogicalLayer layer{LogicalLayer::Miss};
};

// Pre-computed read corpus for the sync READ. `reads` is the formal 50 M
// READ op stream (or the smoke stream). `layerByKey` maps a corpus key to
// its authoritative layer (only for keys that ARE in the 100 M corpus); a
// read key absent from the corpus is a Miss.
struct ReadPlan {
    std::vector<std::uint64_t> reads;
    std::unordered_map<std::uint64_t, LogicalLayer> layerByKey;
    std::uint64_t expectedHits = 0;
    std::uint64_t expectedMisses = 0;
    std::uint64_t activeHits = 0, frozenHits = 0, baseHits = 0;
    std::string readSha256;
};

// Builds the read plan. The formal READ file is the 50 M-line historical-
// headline stream; the smoke path synthesizes one from the corpus prefix.
inline ReadPlan makeReadPlan(const Config& c) {
    ReadPlan plan;
    if (c.readInput.empty() && c.smokeReads == 0)
        throw UsageError("read phase requires --read-input or --smoke-reads");
    const std::size_t corpusLimit = c.smokeRecords > 0 ? c.smokeRecords : kTotalRecords;
    plan.reads = c.smokeReads > 0
                     ? std::vector<std::uint64_t>()
                     : parseKeys(c.readInput, "READ");
    if (c.smokeReads > 0) {
        // Deterministic synthetic read stream over the installed corpus
        // prefix, shaped toward the historical-headline 82/14/4 hit mix when
        // the corpus is large enough. The band offsets clamp to the actual
        // corpus size: a smoke corpus smaller than 80 M installs entirely into
        // Base on both sides (see installWarmBase / runWarmup), so every band
        // falls back to the Base prefix and every hit is a Base hit. The
        // authoritative layer attribution (for the checker) is not part of the
        // hit/miss contract on the old side — the old driver only emits
        // observed_hits and the plan's expected counts; hit/miss and
        // throughput are the compared quantities.
        std::vector<std::uint64_t> corpus = c.smokeRecords > 0
            ? parseKeysPrefix(c.loadInput, "INSERT", corpusLimit)
            : parseKeys(c.loadInput, "INSERT");
        corpus.resize(std::min(corpus.size(), corpusLimit));
        if (corpus.empty()) throw UsageError("smoke corpus is empty");
        std::unordered_set<std::uint64_t> set(corpus.begin(), corpus.end());
        const std::size_t baseN = std::min(kBaseRecords, corpus.size());
        const std::size_t frozenN =
            corpus.size() > kBaseRecords
                ? std::min(kFrozenRecords, corpus.size() - kBaseRecords)
                : 0;
        const std::size_t activeN =
            corpus.size() > kBaseRecords + kFrozenRecords
                ? corpus.size() - kBaseRecords - kFrozenRecords
                : 0;
        std::uint64_t misses = 0;
        plan.reads.reserve(c.smokeReads);
        for (std::size_t i = 0; i < c.smokeReads; ++i) {
            const std::size_t slot = i % 100;
            std::uint64_t key{};
            if (slot < 82) {
                key = corpus[(i * 37) % baseN];
            } else if (slot < 96) {
                key = frozenN ? corpus[kBaseRecords + (i * 29) % frozenN]
                              : corpus[(i * 37) % baseN];
            } else if (slot < 99) {
                key = activeN ? corpus[kBaseRecords + kFrozenRecords + (i * 7) % activeN]
                              : corpus[(i * 37) % baseN];
            } else {
                do {
                    key = mix64(0x4d49535353535555ull + misses++) & 0x7fffffffffffffffull;
                } while (set.contains(key));
            }
            plan.reads.push_back(key);
        }
    }
    if (c.smokeReads == 0 && plan.reads.size() != kReaderOpsPerRound)
        throw RuntimeError("read workload must contain exactly 50,000,000 READ ops");
    if (c.smokeRecords > 0 && c.smokeReads == 0)
        throw RuntimeError("smoke read plan requires --smoke-reads");

    // Map corpus keys to authoritative layers (only the first corpusLimit
    // records are installed by both sides, so any key beyond that is a miss).
    std::vector<std::uint64_t> corpus = c.smokeRecords > 0
        ? parseKeysPrefix(c.loadInput, "INSERT", corpusLimit)
        : parseKeys(c.loadInput, "INSERT");
    corpus.resize(std::min(corpus.size(), corpusLimit));
    plan.layerByKey.reserve(corpus.size());
    for (std::size_t i = 0; i < corpus.size(); ++i)
        plan.layerByKey.emplace(corpus[i], layerOf(i));
    for (const std::uint64_t key : plan.reads) {
        const auto it = plan.layerByKey.find(key);
        if (it == plan.layerByKey.end()) {
            ++plan.expectedMisses;
            continue;
        }
        ++plan.expectedHits;
        switch (it->second) {
        case LogicalLayer::Active: ++plan.activeHits; break;
        case LogicalLayer::Frozen: ++plan.frozenHits; break;
        default: ++plan.baseHits; break;
        }
    }
    plan.readSha256 = c.smokeReads > 0 ? std::string() : sha256File(c.readInput);
    return plan;
}

inline std::string escape(std::string_view s) {
    std::string out;
    for (char ch : s) { if (ch == '\\' || ch == '"') out += '\\'; out += ch; }
    return out;
}

inline std::string jsonInts(const std::vector<int>& values) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out << ',';
        out << values[i];
    }
    out << ']';
    return out.str();
}

inline std::string jsonSizes(const std::vector<std::size_t>& values) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out << ',';
        out << values[i];
    }
    out << ']';
    return out.str();
}

inline std::string jsonPaperBands() {
    return "[[0,22],[22,43],[43,64],[64,86],[86,107],[107,128]]";
}

inline std::string phaseName(Phase p) { return p == Phase::Load ? "load" : "read"; }

// Shared formal cell identity: schema, mode, scenario, wn_numa, cn_numa,
// rounds. Both sides must emit identical values for the checker to pair.
struct CellIdentity {
    std::string schema = "paired-workload/1";
    std::string mode = "throughput";
    std::string scenario = "historical-headline";
    std::array<int, 2> wnNuma{kWorkingNuma};
    std::array<int, 6> cnNuma{kCooperativeNuma};
    std::size_t rounds = 1;
};

}  // namespace paired_workload

#endif  // CHAT_PAIRED_WORKLOAD_COMMON_HPP
