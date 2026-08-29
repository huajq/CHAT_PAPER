// unified_workload: Phase-1 entry point of the unified benchmark harness.
//
//   unified_workload <index> <workload.dat> <threads> [warmupM] [insertM] [txnM]
//                    [--variant V] [--output PATH] [--pool-bytes N] [--numa-node N]
//
// Runs the warmup (untimed) + timed insert spans of the load stream and the
// timed txn span of the sibling txns stream, then emits one self-describing
// result.json (stdout, or --output PATH). A human summary goes to stderr so
// stdout stays pipe-clean.
#include "Driver.h"
#include "Workload.h"
#include "adapters/ArtOlcAdapter.h"
#include "adapters/ChatAdapter.h"
#include "adapters/ChatSystemAdapter.h"
#include "adapters/ChatSystemDelegAdapter.h"
#include "adapters/HydraListAdapter.h"
#include "adapters/HydraListAdapter.h"
#include "adapters/WormholeAdapter.h"
#include "adapters/BTreeOlcAdapter.h"
#include "adapters/MasstreeAdapter.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

#ifndef CHAT_UNIFIED_SOURCE_DIR
#define CHAT_UNIFIED_SOURCE_DIR "."
#endif

namespace {

using unified_bench::PhaseConfig;
using unified_bench::RunReport;
using unified_bench::Workload;
using unified_bench::WorkloadConfig;

const char* kUsage =
    "usage: unified_workload <index> <workload.dat> <threads> [warmupM] [insertM] [txnM]\n"
    "                        [--variant V] [--output PATH] [--pool-bytes N] [--numa-node N]\n"
    "  index: chat | chat-sys | chat-sys-deleg | artolc | hydralist | wormhole | btreeolc | masstree\n  extra: [--wn-nodes N] [--cn-nodes N] [--cn-threads N] [--read-coroutines N] [--read-batch N]\n"
    "  warmupM/insertM/txnM: span sizes in millions of ops (defaults 80 20 50)\n"
    "  flags: [--scan-txn] rewrite txn READs as SCANs, length uniform 1..100 (YCSB E)\n";

struct Cli {
    std::string index;
    std::string datPath;
    std::uint32_t threads = 0;
    std::uint32_t wnNodes = 0;
    std::uint32_t cnNodes = 0;
    std::uint32_t cnThreads = 0;
    std::uint32_t readCoroutines = 0;
    std::uint32_t readBatch = 0;
    std::string variant;
    std::string output;
    std::uint64_t poolBytes = 0;
    WorkloadConfig wcfg;
};

std::uint64_t parseUint(const std::string& flag, const std::string& value) {
    if (value.empty()) {
        throw std::runtime_error(flag + " requires a value");
    }
    std::size_t pos = 0;
    const std::uint64_t v = std::stoull(value, &pos);
    if (pos != value.size()) {
        throw std::runtime_error(flag + " expects an unsigned integer, got " + value);
    }
    return v;
}

Cli parseArgs(int argc, char** argv) {
    if (argc < 4) {
        throw std::runtime_error(std::string("too few arguments\n") + kUsage);
    }
    Cli cli;
    cli.index = argv[1];
    cli.datPath = argv[2];
    cli.threads = static_cast<std::uint32_t>(parseUint("threads", argv[3]));
    if (cli.threads == 0) {
        throw std::runtime_error("threads must be >= 1");
    }
    std::uint64_t spans[3] = {80, 20, 50};
    int i = 4;
    for (int k = 0; k < 3 && i < argc && argv[i][0] != 0x2D; ++k, ++i) {
        spans[k] = parseUint("span", argv[i]);
    }
    while (i < argc) {
        const std::string arg = argv[i];
        auto takeValue = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string(flag) + " requires a value");
            }
            return argv[++i];
        };
        if (arg == "--variant") {
            cli.variant = takeValue("--variant");
        } else if (arg == "--output") {
            cli.output = takeValue("--output");
        } else if (arg == "--pool-bytes") {
            cli.poolBytes = parseUint("--pool-bytes", takeValue("--pool-bytes"));
        } else if (arg == "--wn-nodes") {
            cli.wnNodes = static_cast<std::uint32_t>(
                parseUint("--wn-nodes", takeValue("--wn-nodes")));
        } else if (arg == "--cn-nodes") {
            cli.cnNodes = static_cast<std::uint32_t>(
                parseUint("--cn-nodes", takeValue("--cn-nodes")));
        } else if (arg == "--cn-threads") {
            cli.cnThreads = static_cast<std::uint32_t>(
                parseUint("--cn-threads", takeValue("--cn-threads")));
        } else if (arg == "--read-coroutines") {
            cli.readCoroutines = static_cast<std::uint32_t>(
                parseUint("--read-coroutines", takeValue("--read-coroutines")));
        } else if (arg == "--read-batch") {
            cli.readBatch = static_cast<std::uint32_t>(
                parseUint("--read-batch", takeValue("--read-batch")));
        } else if (arg == "--numa-node") {
            cli.wcfg.numaNode =
                static_cast<int>(parseUint("--numa-node", takeValue("--numa-node")));
        } else if (arg == "--scan-txn") {
            cli.wcfg.scanTxns = true;
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
        ++i;
    }
    cli.wcfg.warmupOps = spans[0] * 1000000;
    cli.wcfg.insertOps = spans[1] * 1000000;
    cli.wcfg.txnOps = spans[2] * 1000000;
    return cli;
}

std::string trim(std::string s) {
    while (!s.empty() &&
           (s.back() == 0x0a || s.back() == 0x0d || s.back() == 0x20 || s.back() == 0x09)) {
        s.pop_back();
    }
    std::size_t i = 0;
    while (i < s.size() && (s[i] == 0x20 || s[i] == 0x09)) {
        ++i;
    }
    return s.substr(i);
}

std::string readSmallFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return {};
    }
    std::string line;
    std::getline(in, line);
    return trim(line);
}

std::string runCommand(const std::string& cmd) {
    std::string out;
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (pipe == nullptr) {
        return out;
    }
    char buffer[256];
    while (::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        out += buffer;
    }
    ::pclose(pipe);
    return trim(out);
}

std::string selfExePath() {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return {};
    }
    buf[n] = 0;
    return std::string(buf, static_cast<std::size_t>(n));
}

std::string binarySha256() {
    const std::string exe = selfExePath();
    if (exe.empty()) {
        return {};
    }
    const std::string out = runCommand("sha256sum " + exe + " 2>/dev/null");
    const std::size_t space = out.find(0x20);
    return space == std::string::npos ? out : out.substr(0, space);
}

std::string worktreeSha() {
    const std::string out = runCommand(std::string("git -C ") +
                                       CHAT_UNIFIED_SOURCE_DIR +
                                       " rev-parse HEAD 2>/dev/null");
    return out.empty() ? "unknown" : out;
}

std::string cpuModel() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("model name", 0) == 0) {
            const std::size_t colon = line.find(0x3A);
            if (colon != std::string::npos) {
                return trim(line.substr(colon + 1));
            }
        }
    }
    return {};
}

std::string machineJson() {
    std::ostringstream out;
    out << "{";
    out << "\"governor\":\""
        << readSmallFile("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        << "\"";
    out << ",\"thp\":\""
        << readSmallFile("/sys/kernel/mm/transparent_hugepage/enabled") << "\"";
    out << ",\"loadavg\":\"" << readSmallFile("/proc/loadavg") << "\"";
    out << ",\"cpu_model\":\"" << cpuModel() << "\"";
    out << ",\"nproc\":" << std::thread::hardware_concurrency();
    out << "}";
    return out.str();
}

const char* buildMacros() {
#if defined(CHAT_RUNTIME_TESTING) && CHAT_RUNTIME_TESTING
    return "tests-ON";
#else
    return "tests-OFF";
#endif
}

std::string nowUtc() {
    const std::time_t t = std::time(nullptr);
    std::tm tmv;
    ::gmtime_r(&t, &tmv);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmv);
    return buf;
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == 0x22 || c == 0x5C) {
            out += static_cast<char>(0x5C);
            out += c;
        } else if (c == 0x0a) {
            out += "\\n";
        } else {
            out += c;
        }
    }
    return out;
}

template <typename Adapter>
int runCell(Adapter& adapter, const Cli& cli, const Workload& wl,
            const std::string& variant) {
    PhaseConfig pc;
    if (const char* env = std::getenv("CHAT_LATENCY_SHIFT")) {
        pc.sampleShift = static_cast<std::uint32_t>(std::atoi(env));
    }
    pc.threads = cli.threads;
    if constexpr (unified_bench::HasReadBatch<Adapter>::value) {
        // Bulk readers drain best with larger claimed chunks.
        pc.chunkSize = 8192;
    }

    if constexpr (unified_bench::HasPinWorker<Adapter>::value) {
        std::cerr << "[unified] placement: adapter-managed WN write teams "
                     "(numa 0/4) + CN consumers (numa 1,2,3,5,6,7)\n";
    } else {
        std::cerr << "[unified] placement: "
                  << unified_bench::placementSummary(static_cast<int>(cli.threads))
                  << "\n";
    }
    if constexpr (unified_bench::HasStartCooperative<Adapter>::value) {
        adapter.startCooperative(0);
    }
    const RunReport warmup = unified_bench::runWarmupPhase(adapter, wl, pc);
    if constexpr (unified_bench::HasAfterLoadPhases<Adapter>::value) {
        // Drain the warmup tail so the timed window starts with an empty
        // pipeline, matching the paired driver window-start state (its
        // warm base is fully installed before the timed band).
        adapter.afterLoadPhases();
    }
    RunReport insert = unified_bench::runInsertPhase(adapter, wl, pc);
    if constexpr (unified_bench::HasAfterLoadPhases<Adapter>::value) {
        adapter.afterLoadPhases();
    }
    insert.memoryFootprint = adapter.memoryFootprint();
    std::this_thread::sleep_for(std::chrono::seconds(5));
    RunReport txn = unified_bench::runTxnPhase(adapter, wl, pc);
    if (std::getenv("CHAT_DRAIN_BEFORE_STATS") != nullptr) {
        if constexpr (unified_bench::HasAfterLoadPhases<Adapter>::value) {
            adapter.afterLoadPhases();
        }
    }
    txn.memoryFootprint = adapter.memoryFootprint();

    const std::string commit = worktreeSha();
    std::ostringstream out;
    out << std::fixed;
    out << "{\n";
    out << "  \"schema\": \"unified-bench/1\",\n";
    out << "  \"run\": {";
    out << "\"index\":\"" << jsonEscape(cli.index) << "\"";
    out << ",\"variant\":\"" << jsonEscape(variant) << "\"";
    out << ",\"workload\":\"" << jsonEscape(wl.workloadName()) << "\"";
    out << ",\"threads\":" << cli.threads;
    out << ",\"warmup_ops\":" << wl.warmupSize();
    out << ",\"insert_ops\":" << wl.insertSize();
    out << ",\"txn_ops\":" << wl.txnSize();
    out << ",\"commit\":\"" << jsonEscape(commit) << "\"";
    if constexpr (unified_bench::HasTeams<Adapter>::value) {
        // Record the actual execution engine selected for this workload.
        const bool useOwner = adapter.teamCount() > 1 &&
                            cli.threads >= 2 * adapter.teamCount();
        std::string writeEngine = "dynamic-chunk";
        std::string readEngine = "pre-routed-dense";
        if constexpr (unified_bench::HasOwnedExecution<Adapter>::value) {
            if (useOwner) {
                writeEngine = "owner-ops";
                readEngine = wl.txnIsPureRead() ? "owner-keys" : "owner-ops";
            }
        }
        out << ",\"write_engine\":\"" << writeEngine << "\"";
        out << ",\"read_engine\":\"" << readEngine << "\"";
    } else {
        out << ",\"write_engine\":\"dynamic-chunk\"";
        out << ",\"read_engine\":\"dynamic-chunk\"";
    }
    out << ",\"latency_sample_shift\":" << pc.sampleShift;
    out << ",\"datetime\":\"" << nowUtc() << "\"";
    out << "},\n";
    out << "  \"phases\": {\"insert\": " << insert.toJson()
        << ", \"txn\": " << txn.toJson() << "},\n";
    out << "  \"throughput_mops\": " << std::setprecision(3)
        << insert.throughputMops << ",\n";
    out << "  \"latency_ns\": {\"p50\":" << std::setprecision(1) << insert.p50Ns
        << ",\"p99\":" << insert.p99Ns << ",\"avg\":" << insert.avgNs << "},\n";
    out << "  \"memory_bytes\": " << txn.memoryFootprint << ",\n";
    if constexpr (unified_bench::HasPipelineStats<Adapter>::value) {
        out << "  \"pipeline\": " << adapter.pipelineStatsJson() << ",\n";
    }
    if constexpr (unified_bench::HasVariantStats<Adapter>::value) {
        out << "  \"variant_stats\": " << adapter.variantStatsJson() << ",\n";
    }
    out << "  \"evidence\": {";
    out << "\"binary_sha256\":\"" << binarySha256() << "\"";
    out << ",\"worktree_sha\":\"" << jsonEscape(commit) << "\"";
    out << ",\"build_macros\":\"" << buildMacros() << "\"";
    out << ",\"machine\":" << machineJson();
    out << "}\n";
    out << "}\n";

    if (cli.output.empty()) {
        std::cout << out.str();
    } else {
        std::ofstream file(cli.output);
        if (!file) {
            std::cerr << "error: cannot write " << cli.output << "\n";
            return 1;
        }
        file << out.str();
    }
    std::cerr << std::fixed;
    std::cerr << "[unified] " << cli.index << "/" << variant
              << " warmup " << std::setprecision(2) << warmup.throughputMops
              << " Mops, insert " << insert.throughputMops
              << " Mops, txn " << txn.throughputMops << " Mops (hits "
              << txn.hits << "/" << txn.ops << ")\n";
    return 0;
}

int runChat(const Cli& cli, const Workload& wl) {
    const std::string variant = cli.variant.empty() ? "cspl" : cli.variant;
    std::uint64_t poolBytes = cli.poolBytes;
    if (poolBytes == 0) {
        // Rough auto-size: 32 B per loaded key plus 1 GiB for the balanced
        // prebuild and interior-node slack; the adapter enforces its floor.
        poolBytes = (wl.warmupSize() + wl.insertSize()) * 32 + (1ull << 30);
    }
    unified_bench::ChatAdapter adapter(variant, poolBytes, cli.wcfg.numaNode,
                                       cli.threads);
    return runCell(adapter, cli, wl, variant);
}

int runArtOlc(const Cli& cli, const Workload& wl) {
    const std::string variant = cli.variant.empty() ? "olc" : cli.variant;
    unified_bench::ArtOlcAdapter adapter;
    return runCell(adapter, cli, wl, variant);
}

int runHydraList(const Cli& cli, const Workload& wl) {
    const std::string variant = cli.variant.empty() ? "combiner" : cli.variant;
    // --wn-nodes doubles as the NUMA-domain count for the scaling sweep
    // (HydraList spawns one per-domain worker group plus the combiner).
    const int numaNodes = cli.wnNodes != 0 ? static_cast<int>(cli.wnNodes) : 8;
    unified_bench::HydraListAdapter adapter(cli.threads, numaNodes);
    return runCell(adapter, cli, wl, variant);
}

int runWormhole(const Cli& cli, const Workload& wl) {
    const std::string variant = cli.variant.empty() ? "whsafe" : cli.variant;
    unified_bench::WormholeAdapter adapter;
    return runCell(adapter, cli, wl, variant);
}

int runBTreeOlc(const Cli& cli, const Workload& wl) {
    const std::string variant = cli.variant.empty() ? "olc" : cli.variant;
    unified_bench::BTreeOlcAdapter adapter;
    return runCell(adapter, cli, wl, variant);
}

int runMasstree(const Cli& cli, const Workload& wl) {
    const std::string variant = cli.variant.empty() ? "beta" : cli.variant;
    unified_bench::MasstreeAdapter adapter;
    return runCell(adapter, cli, wl, variant);
}

int runChatSysDeleg(const Cli& cli, const Workload& wl) {
    const std::string variant =
        cli.variant.empty() ? "cspl-shadow-deleg" : cli.variant;
    unified_bench::ChatSystemConfig scfg;
    scfg.threads = cli.threads;
    scfg.totalLoadKeys = wl.warmupSize() + wl.insertSize();
    if (cli.wnNodes != 0) scfg.wnNodes = cli.wnNodes;
    if (cli.cnNodes != 0) scfg.cnNodes = cli.cnNodes;
    if (cli.cnThreads != 0) scfg.cnThreadsTotal = cli.cnThreads;
    if (cli.readCoroutines != 0) scfg.readCoroutinesPerWorker = cli.readCoroutines;
    if (cli.readBatch != 0) scfg.readBatchCapacity = cli.readBatch;
    unified_bench::ChatSystemDelegAdapter adapter(variant, scfg);
    return runCell(adapter, cli, wl, variant);
}

int runChatSys(const Cli& cli, const Workload& wl) {
    const std::string variant = cli.variant.empty() ? "cspl-shadow" : cli.variant;
    unified_bench::ChatSystemConfig scfg;
    scfg.threads = cli.threads;
    scfg.totalLoadKeys = wl.warmupSize() + wl.insertSize();
    if (cli.wnNodes != 0) scfg.wnNodes = cli.wnNodes;
    if (cli.cnNodes != 0) scfg.cnNodes = cli.cnNodes;
    if (cli.cnThreads != 0) scfg.cnThreadsTotal = cli.cnThreads;
    if (cli.readCoroutines != 0) scfg.readCoroutinesPerWorker = cli.readCoroutines;
    if (cli.readBatch != 0) scfg.readBatchCapacity = cli.readBatch;
    unified_bench::ChatSystemAdapter adapter(variant, scfg);
    return runCell(adapter, cli, wl, variant);
}

using RunFn = int (*)(const Cli&, const Workload&);
struct RegistryEntry {
    const char* name;
    RunFn run;
};

// Compile-time registry: the selected adapter type is resolved once at
// startup; every phase hot loop is a template instantiation of that type.
const RegistryEntry kRegistry[] = {
    {"chat", &runChat},
    {"chat-sys", &runChatSys},
    {"chat-sys-deleg", &runChatSysDeleg},
    {"artolc", &runArtOlc},
    {"hydralist", &runHydraList},
    {"wormhole", &runWormhole},
    {"btreeolc", &runBTreeOlc},
    {"masstree", &runMasstree},
};

}  // namespace

int main(int argc, char** argv) {
    try {
        const Cli cli = parseArgs(argc, argv);
        Workload wl = Workload::load(cli.datPath, cli.wcfg);
        for (const auto& entry : kRegistry) {
            if (cli.index == entry.name) {
                return entry.run(cli, wl);
            }
        }
        std::cerr << "error: unknown index " << cli.index << "\n" << kUsage;
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
