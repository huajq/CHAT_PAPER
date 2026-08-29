#ifndef CHAT_ROTATION_BENCHMARK_COMMON_HPP
#define CHAT_ROTATION_BENCHMARK_COMMON_HPP

// Task 7B: shared infrastructure for the three rotation benchmarks
// (chat_working_node_benchmark, chat_old_cachetable_rotation_benchmark,
// chat_old_rtree_rotation_benchmark). All three targets share:
//   - the workload parser ("INSERT <key>" lines, key 0 reserved),
//   - the dataset hash (SHA-256 over the raw workload file bytes),
//   - timing definitions (steady_clock, nanoseconds),
//   - the JSON schema below.
//
// JSON schema (rotation/1). All fields always present.
//   pre_rotation_mops        preRecords / pre_insert_sec
//   post_rotation_mops       postRecords / post_insert_sec
//   foreground_switched_mops (pre+post) / (pre + rotation + post seconds);
//                            the clock never pauses for rotation
//   drained_switched_mops    (pre+post) / drain window incl. frozen install
//                            (old native only; 0 = not applicable in Task 7B)
//   replacement_build_ns     duration of replacement construct+prebuild
//   state_close_ns           duration of Mutable -> Closing
//   active_publish_ns        duration of replacement active publication
//   quiescence_ns            duration of the worker epoch quiescence wait
//   replacement_ready_ns     offset from rotation start to replacement ready
//   rotation_total_ns        whole rotation window used for the mops figures
//   writer_retries           admission rejections retried by writers
//   pre_records/post_records records inserted before/after the switch point
//   hits                     verification-probe hits over pre+post keys
//   checksum                 sum of mix64(key) over probed hits (uint64 wrap)
//   arena_bytes_used         bump-allocator bytes consumed, summed over the
//                            live generations measured at the end of the run

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace rotation_benchmark {

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct RuntimeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4) over byte ranges; used for the dataset hash.
// ---------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const void* data, std::size_t size) {
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        totalBytes_ += size;
        while (size > 0) {
            const std::size_t take = std::min(size, 64 - bufferSize_);
            std::memcpy(buffer_ + bufferSize_, bytes, take);
            bufferSize_ += take;
            bytes += take;
            size -= take;
            if (bufferSize_ == 64) {
                compress(buffer_);
                bufferSize_ = 0;
            }
        }
    }

    std::string hexDigest() {
        static const char* digits = "0123456789abcdef";
        std::uint8_t tail[72];
        const std::uint64_t bitCount = totalBytes_ * 8;
        std::size_t tailSize = 0;
        tail[tailSize++] = 0x80;
        while ((bufferSize_ + tailSize) % 64 != 56) {
            tail[tailSize++] = 0;
        }
        for (int shift = 56; shift >= 0; shift -= 8) {
            tail[tailSize++] = static_cast<std::uint8_t>(bitCount >> shift);
        }
        updateLengthOnly(tail, tailSize);

        std::string out;
        out.reserve(64);
        for (std::uint32_t word : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(digits[(word >> shift) & 0xF]);
            }
        }
        return out;
    }

private:
    void reset() {
        state_[0] = 0x6a09e667; state_[1] = 0xbb67ae85;
        state_[2] = 0x3c6ef372; state_[3] = 0xa54ff53a;
        state_[4] = 0x510e527f; state_[5] = 0x9b05688c;
        state_[6] = 0x1f83d9ab; state_[7] = 0x5be0cd19;
        bufferSize_ = 0;
        totalBytes_ = 0;
    }

    // Feeds final padding without touching totalBytes_ again.
    void updateLengthOnly(const std::uint8_t* bytes, std::size_t size) {
        while (size > 0) {
            const std::size_t take = std::min(size, 64 - bufferSize_);
            std::memcpy(buffer_ + bufferSize_, bytes, take);
            bufferSize_ += take;
            bytes += take;
            size -= take;
            if (bufferSize_ == 64) {
                compress(buffer_);
                bufferSize_ = 0;
            }
        }
    }

    static std::uint32_t rotateRight(std::uint32_t value, int bits) {
        return (value >> bits) | (value << (32 - bits));
    }

    void compress(const std::uint8_t block[64]) {
        static constexpr std::uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
            0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
            0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
            0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
            0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
            0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
            0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<std::uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 =
                rotateRight(w[i - 15], 7) ^ rotateRight(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 =
                rotateRight(w[i - 2], 17) ^ rotateRight(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        std::uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1 =
                rotateRight(e, 6) ^ rotateRight(e, 11) ^ rotateRight(e, 25);
            const std::uint32_t choose = (e & f) ^ (~e & g);
            const std::uint32_t temp1 = h + s1 + choose + k[i] + w[i];
            const std::uint32_t s0 =
                rotateRight(a, 2) ^ rotateRight(a, 13) ^ rotateRight(a, 22);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + majority;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::uint32_t state_[8];
    std::uint8_t buffer_[64];
    std::size_t bufferSize_ = 0;
    std::uint64_t totalBytes_ = 0;
};

// ---------------------------------------------------------------------------
// Command line (superset of all targets; each target validates its own set)
// ---------------------------------------------------------------------------

struct Config {
    std::string scenario;       // quiescent | concurrent | native
    std::string input;          // INSERT workload file
    std::string output;         // metrics JSON path
    std::uint32_t threads = 0;  // writer threads
    long numaNode = -1;         // WN NUMA node
    std::uint64_t preRecords = 0;
    std::uint64_t postRecords = 0;
    std::uint64_t arenaBytes = 1ull << 30;       // new target, per generation
    std::uint64_t prebuildBytes = 128ull << 20;  // new target, per generation
    std::uint64_t recordLimit = 5000000;         // new target, soft generation write limit
    std::uint64_t rotationThreshold = 4750000;   // new target
    std::uint32_t cooperThreads = 0;             // old native target
    std::uint64_t warmRecords = 0;               // old native target
    std::uint64_t baseTableBytes = 48ull << 30;  // old native target, total
    std::uint32_t holdWriters = 0;               // concurrent scenario
    bool havePhysCpus = false;
    std::string physCpus;
};

const char* kCommonUsage =
    "  --scenario     quiescent | concurrent | native (target-dependent)\n"
    "  --input        INSERT workload file ('INSERT <key>' lines)\n"
    "  --output       metrics JSON output path\n"
    "  --threads      writer thread count\n"
    "  --numa         WN NUMA node\n"
    "  --pre-records  records inserted before the switch point\n"
    "  --post-records records inserted after the switch point\n"
    "  --arena-bytes / --prebuild-bytes / --record-limit /\n"
    "  --rotation-threshold     new-target generation sizing\n"
    "  --cooper-threads N       old-native cooperative helper threads\n"
    "  --warm-records N         old-native base-table warm-up records\n"
    "  --base-table-bytes B     old-native base-table arena total\n"
    "  --hold-writers N         concurrent scenario: admitted writers held\n"
    "                           across the freeze (0 = none)\n"
    "  --phys-cpus LIST         recorded placement evidence\n";

inline std::uint64_t parseUint(const std::string& flag, const std::string& value) {
    if (value.empty()) {
        throw UsageError(flag + " requires a value");
    }
    std::uint64_t parsed = 0;
    const auto result =
        std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc() || result.ptr != value.data() + value.size()) {
        throw UsageError(flag + " expects an unsigned integer, got '" + value + "'");
    }
    return parsed;
}

inline Config parseArgs(int argc, char** argv, const char* targetUsage) {
    Config cfg;
    bool haveScenario = false, haveInput = false, haveOutput = false;
    bool haveThreads = false, haveNuma = false, havePre = false, havePost = false;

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
        bool dummy = false;

        if (arg == "--scenario") {
            cfg.scenario = takeValue("--scenario", haveScenario);
        } else if (arg == "--input") {
            cfg.input = takeValue("--input", haveInput);
        } else if (arg == "--output") {
            cfg.output = takeValue("--output", haveOutput);
        } else if (arg == "--threads") {
            cfg.threads = static_cast<std::uint32_t>(
                parseUint("--threads", takeValue("--threads", haveThreads)));
        } else if (arg == "--numa") {
            cfg.numaNode = static_cast<long>(parseUint("--numa", takeValue("--numa", haveNuma)));
        } else if (arg == "--pre-records") {
            cfg.preRecords = parseUint("--pre-records", takeValue("--pre-records", havePre));
        } else if (arg == "--post-records") {
            cfg.postRecords = parseUint("--post-records", takeValue("--post-records", havePost));
        } else if (arg == "--arena-bytes") {
            cfg.arenaBytes = parseUint("--arena-bytes", takeValue("--arena-bytes", dummy));
        } else if (arg == "--prebuild-bytes") {
            cfg.prebuildBytes = parseUint("--prebuild-bytes", takeValue("--prebuild-bytes", dummy));
        } else if (arg == "--record-limit") {
            cfg.recordLimit = parseUint("--record-limit", takeValue("--record-limit", dummy));
        } else if (arg == "--rotation-threshold") {
            cfg.rotationThreshold =
                parseUint("--rotation-threshold", takeValue("--rotation-threshold", dummy));
        } else if (arg == "--cooper-threads") {
            cfg.cooperThreads = static_cast<std::uint32_t>(
                parseUint("--cooper-threads", takeValue("--cooper-threads", dummy)));
        } else if (arg == "--warm-records") {
            cfg.warmRecords = parseUint("--warm-records", takeValue("--warm-records", dummy));
        } else if (arg == "--base-table-bytes") {
            cfg.baseTableBytes =
                parseUint("--base-table-bytes", takeValue("--base-table-bytes", dummy));
        } else if (arg == "--hold-writers") {
            cfg.holdWriters = static_cast<std::uint32_t>(
                parseUint("--hold-writers", takeValue("--hold-writers", dummy)));
        } else if (arg == "--phys-cpus") {
            cfg.physCpus = takeValue("--phys-cpus", cfg.havePhysCpus);
        } else if (arg == "--help" || arg == "-h") {
            throw UsageError("");
        } else {
            throw UsageError("unknown argument: " + arg);
        }
    }

    if (!haveScenario || !haveInput || !haveOutput || !haveThreads || !haveNuma ||
        !havePre || !havePost) {
        throw UsageError(std::string("missing required arguments\n") + targetUsage +
                         kCommonUsage);
    }
    if (cfg.threads < 1) {
        throw UsageError("--threads must be >= 1");
    }
    if (cfg.numaNode < 0) {
        throw UsageError("--numa must be >= 0");
    }
    if (cfg.preRecords == 0 || cfg.postRecords == 0) {
        throw UsageError("--pre-records and --post-records must be positive");
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// Workload parsing: strict "<OP> <decimal key>" lines, key 0 reserved. The
// raw file bytes are SHA-256 hashed for the dataset identity.
// ---------------------------------------------------------------------------

struct Workload {
    std::vector<std::uint64_t> keys;
    std::string sha256;
    std::uint64_t rawRecords = 0;
};

inline Workload parseInsertWorkload(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw RuntimeError("cannot open workload file: " + path);
    }
    std::ostringstream raw;
    raw << in.rdbuf();
    if (in.bad()) {
        throw RuntimeError("I/O error while reading workload file: " + path);
    }
    const std::string content = raw.str();

    Sha256 hasher;
    hasher.update(content.data(), content.size());

    Workload workload;
    workload.sha256 = hasher.hexDigest();
    std::size_t pos = 0;
    std::uint64_t lineNo = 0;
    auto lineError = [&](const std::string& reason) {
        return RuntimeError(path + ":" + std::to_string(lineNo) + ": " + reason);
    };
    while (pos < content.size()) {
        const std::size_t newline = content.find('\n', pos);
        const std::size_t end = newline == std::string::npos ? content.size() : newline;
        const std::string_view line(content.data() + pos, end - pos);
        pos = end + 1;
        ++lineNo;
        if (line.empty()) {
            if (end == content.size()) {
                break;  // tolerate a trailing newline at EOF
            }
            throw lineError("empty line");
        }
        const std::size_t space = line.find(' ');
        if (space == std::string_view::npos) {
            throw lineError("malformed record, expected 'INSERT <key>'");
        }
        if (line.substr(0, space) != "INSERT") {
            throw lineError("unsupported operation '" + std::string(line.substr(0, space)) +
                            "', expected 'INSERT'");
        }
        const std::string_view numText = line.substr(space + 1);
        if (numText.empty() || numText.find(' ') != std::string_view::npos) {
            throw lineError("malformed key field");
        }
        std::uint64_t value = 0;
        const auto result =
            std::from_chars(numText.data(), numText.data() + numText.size(), value);
        if (result.ec != std::errc() || result.ptr != numText.data() + numText.size()) {
            throw lineError("malformed uint64 key");
        }
        if (value == 0) {
            throw lineError("key 0 is reserved and not a valid record key");
        }
        if (value > static_cast<std::uint64_t>(INT64_MAX)) {
            throw lineError("key exceeds the non-negative int64 contract");
        }
        workload.keys.push_back(value);
    }
    if (workload.keys.empty()) {
        throw RuntimeError("workload file has no records: " + path);
    }
    workload.rawRecords = workload.keys.size();
    return workload;
}

// ---------------------------------------------------------------------------
// Timing + phase gate (same definitions as the Task 6 driver)
// ---------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

inline std::uint64_t nanosBetween(Clock::time_point begin, Clock::time_point end) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}

class PhaseGate {
public:
    explicit PhaseGate(std::uint32_t workers) : workers_(workers) {}

    void workerReadyAndWait() {
        ready_.fetch_add(1, std::memory_order_release);
        while (!go_.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void workerDone() {
        if (completed_.fetch_add(1, std::memory_order_acq_rel) + 1 == workers_) {
            finishedAt_ = Clock::now();
            allDone_.store(true, std::memory_order_release);
            allDone_.notify_one();
        }
    }

    // Releases the workers and returns (start, finish) for the phase.
    std::pair<Clock::time_point, Clock::time_point> startAndWait() {
        while (ready_.load(std::memory_order_acquire) != workers_) {
            std::this_thread::yield();
        }
        const auto startedAt = Clock::now();
        go_.store(true, std::memory_order_release);
        while (!allDone_.load(std::memory_order_acquire)) {
            allDone_.wait(false, std::memory_order_acquire);
        }
        return {startedAt, finishedAt_};
    }

private:
    std::uint32_t workers_;
    std::atomic<std::uint32_t> ready_{0};
    std::atomic<std::uint32_t> completed_{0};
    std::atomic<bool> go_{false};
    std::atomic<bool> allDone_{false};
    Clock::time_point finishedAt_{};
};

// ---------------------------------------------------------------------------
// Checksum + metrics JSON
// ---------------------------------------------------------------------------

inline std::uint64_t mix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

struct RotationMetrics {
    std::string target;
    // Optional B1 source-snapshot identity (b1-cleanup Task 5). Emitted only
    // when set; the old-system comparators leave it empty so their rotation/1
    // output is unchanged.
    std::string treeRepresentation;
    std::string scenario;
    std::uint32_t threads = 0;
    long numaNode = -1;
    std::string physCpus;
    std::string datasetSha256;
    std::uint64_t datasetRecords = 0;

    std::uint64_t preRecords = 0;
    std::uint64_t postRecords = 0;
    double preInsertSec = 0.0;
    double rotationSec = 0.0;
    double postInsertSec = 0.0;
    double drainSec = 0.0;  // old native: start -> frozen install complete

    std::uint64_t replacementBuildNs = 0;
    std::uint64_t stateCloseNs = 0;
    std::uint64_t activePublishNs = 0;
    std::uint64_t quiescenceNs = 0;
    std::uint64_t quiescenceSpinRounds = 0;
    std::uint64_t serializeStartDelayNs = 0;
    std::uint64_t admissionClosedNs = 0;
    std::uint64_t writerDrainNs = 0;
    std::uint64_t publicationNs = 0;
    std::uint64_t replacementReadyNs = 0;
    std::uint64_t rotationTotalNs = 0;
    std::uint64_t replacementTaskCount = 0;
    std::uint64_t replacementTasksCompleted = 0;
    std::uint64_t replacementTasksFailed = 0;
    std::uint64_t replacementMaxTaskNs = 0;
    std::uint64_t replacementHelperThreads = 0;

    std::uint64_t writerRetries = 0;
    std::uint64_t hits = 0;
    std::uint64_t checksum = 0;
    std::uint64_t arenaBytesUsed = 0;
    std::uint64_t wrongGenerationWrites = 0;
    bool correctnessFailure = false;
    std::string payloadMode;               // e.g. "borrowed-key-pointer"
    std::uint64_t payloadBytesWritten = 0; // per-put payload bytes written into the index
    std::uint64_t cacheRecordBytes = 0;    // index-side per-record storage (0 in borrowed mode)
    std::string notes;
};

inline double mops(std::uint64_t records, double seconds) {
    return records / std::max(seconds, 1e-9) / 1e6;
}

inline std::string metricsToJson(const RotationMetrics& m) {
    const double preMops = mops(m.preRecords, m.preInsertSec);
    const double postMops = mops(m.postRecords, m.postInsertSec);
    const double switchedSec = m.preInsertSec + m.rotationSec + m.postInsertSec;
    const double foregroundMops = mops(m.preRecords + m.postRecords, switchedSec);
    const double drainedMops = m.drainSec > 0.0 ? mops(m.preRecords + m.postRecords, m.drainSec) : 0.0;

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\n";
    out << "  \"schema_version\": 1,\n";
    out << "  \"schema\": \"rotation/1\",\n";
    out << "  \"target\": \"" << m.target << "\",\n";
    if (!m.treeRepresentation.empty()) {
        out << "  \"tree_representation\": \"" << m.treeRepresentation << "\",\n";
    }
    out << "  \"scenario\": \"" << m.scenario << "\",\n";
    out << "  \"threads\": " << m.threads << ",\n";
    out << "  \"numa_node\": " << m.numaNode << ",\n";
    out << "  \"phys_cpus\": \"" << m.physCpus << "\",\n";
    out << "  \"dataset_sha256\": \"" << m.datasetSha256 << "\",\n";
    out << "  \"dataset_records\": " << m.datasetRecords << ",\n";
    out << "  \"pre_records\": " << m.preRecords << ",\n";
    out << "  \"post_records\": " << m.postRecords << ",\n";
    out << std::fixed;
    out.precision(6);
    out << "  \"pre_insert_sec\": " << m.preInsertSec << ",\n";
    out << "  \"rotation_sec\": " << m.rotationSec << ",\n";
    out << "  \"post_insert_sec\": " << m.postInsertSec << ",\n";
    out << "  \"drain_sec\": " << m.drainSec << ",\n";
    out.precision(4);
    out << "  \"pre_rotation_mops\": " << preMops << ",\n";
    out << "  \"post_rotation_mops\": " << postMops << ",\n";
    out << "  \"foreground_switched_mops\": " << foregroundMops << ",\n";
    out << "  \"drained_switched_mops\": " << drainedMops << ",\n";
    out << "  \"replacement_build_ns\": " << m.replacementBuildNs << ",\n";
    out << "  \"state_close_ns\": " << m.stateCloseNs << ",\n";
    out << "  \"active_publish_ns\": " << m.activePublishNs << ",\n";
    out << "  \"quiescence_ns\": " << m.quiescenceNs << ",\n";
    out << "  \"quiescence_spin_rounds\": " << m.quiescenceSpinRounds << ",\n";
    out << "  \"serialize_start_delay_ns\": " << m.serializeStartDelayNs << ",\n";
    out << "  \"admission_closed_ns\": " << m.admissionClosedNs << ",\n";
    out << "  \"writer_drain_ns\": " << m.writerDrainNs << ",\n";
    out << "  \"publication_ns\": " << m.publicationNs << ",\n";
    out << "  \"replacement_ready_ns\": " << m.replacementReadyNs << ",\n";
    out << "  \"rotation_total_ns\": " << m.rotationTotalNs << ",\n";
    out << "  \"replacement_task_count\": " << m.replacementTaskCount << ",\n";
    out << "  \"replacement_tasks_completed\": " << m.replacementTasksCompleted << ",\n";
    out << "  \"replacement_tasks_failed\": " << m.replacementTasksFailed << ",\n";
    out << "  \"replacement_max_task_ns\": " << m.replacementMaxTaskNs << ",\n";
    out << "  \"replacement_helper_threads\": " << m.replacementHelperThreads << ",\n";
    out << "  \"writer_retries\": " << m.writerRetries << ",\n";
    out << "  \"hits\": " << m.hits << ",\n";
    out << "  \"checksum\": " << m.checksum << ",\n";
    out << "  \"arena_bytes_used\": " << m.arenaBytesUsed << ",\n";
    out << "  \"wrong_generation_writes\": " << m.wrongGenerationWrites << ",\n";
    out << "  \"correctness_failure\": " << (m.correctnessFailure ? "true" : "false") << ",\n";
    if (!m.payloadMode.empty()) {
        out << "  \"payload_mode\": \"" << m.payloadMode << "\",\n";
        out << "  \"payload_bytes_written_in_put\": " << m.payloadBytesWritten << ",\n";
        out << "  \"cache_record_bytes\": " << m.cacheRecordBytes << ",\n";
    }
    out << "  \"notes\": \"" << m.notes << "\"\n";
    out << "}\n";
    return out.str();
}

inline void writeMetricsFile(const std::string& path, const std::string& content) {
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

inline void printSummary(const RotationMetrics& m, const std::string& outputPath) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "target: " << m.target << "\n";
    if (!m.treeRepresentation.empty()) {
        out << "tree_representation: " << m.treeRepresentation << "\n";
    }
    out << "scenario: " << m.scenario << "\n";
    out << "threads: " << m.threads << " (numa " << m.numaNode << ")\n";
    out << "dataset_sha256: " << m.datasetSha256 << "\n";
    out << "pre_records: " << m.preRecords << "\n";
    out << "post_records: " << m.postRecords << "\n";
    out << std::fixed;
    out.precision(6);
    out << "pre_insert_sec: " << m.preInsertSec << "\n";
    out << "rotation_sec: " << m.rotationSec << "\n";
    out << "post_insert_sec: " << m.postInsertSec << "\n";
    out.precision(4);
    out << "pre_rotation_mops: " << mops(m.preRecords, m.preInsertSec) << "\n";
    out << "post_rotation_mops: " << mops(m.postRecords, m.postInsertSec) << "\n";
    out << "foreground_switched_mops: "
        << mops(m.preRecords + m.postRecords, m.preInsertSec + m.rotationSec + m.postInsertSec)
        << "\n";
    out << "drained_switched_mops: "
        << (m.drainSec > 0.0 ? mops(m.preRecords + m.postRecords, m.drainSec) : 0.0) << "\n";
    out << "rotation_total_ns: " << m.rotationTotalNs << "\n";
    out << "writer_retries: " << m.writerRetries << "\n";
    out << "hits: " << m.hits << "\n";
    out << "checksum: " << m.checksum << "\n";
    out << "arena_bytes_used: " << m.arenaBytesUsed << "\n";
    out << "wrong_generation_writes: " << m.wrongGenerationWrites << "\n";
    out << "correctness_failure: " << (m.correctnessFailure ? "true" : "false") << "\n";
    if (!m.notes.empty()) {
        out << "notes: " << m.notes << "\n";
    }
    out << "output: " << outputPath << "\n";
    std::cout << out.str();
}

}  // namespace rotation_benchmark

#endif  // CHAT_ROTATION_BENCHMARK_COMMON_HPP
