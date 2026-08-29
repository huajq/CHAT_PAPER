#include "Driver.h"

#include <sched.h>

#include <iomanip>
#include <sstream>

#if defined(__has_include)
#if __has_include("numa-config.h")
#include "numa-config.h"
#define UNIFIED_BENCH_HAVE_NUMA_CONFIG 1
#endif
#endif

namespace unified_bench {

namespace {

int cpuForThread(int workerIndex) {
#ifdef UNIFIED_BENCH_HAVE_NUMA_CONFIG
    const int physCount = NUM_SOCKET * NUM_PHYSICAL_CPU_PER_SOCKET;
    const int v = workerIndex % physCount;
    const int smt = (workerIndex / physCount) % SMT_LEVEL;
    return OS_CPU_ID[v / NUM_PHYSICAL_CPU_PER_SOCKET]
                    [v % NUM_PHYSICAL_CPU_PER_SOCKET][smt];
#else
    return workerIndex % 384;
#endif
}

}  // namespace

void pinCurrentThread(int workerIndex) {
    const int cpu = cpuForThread(workerIndex);
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

std::string placementSummary(int threads) {
    int perNode[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int smt = 0;
    for (int t = 0; t < threads; ++t) {
        const int cpu = cpuForThread(t);
        ++perNode[(cpu % 384) / 48];
        if (cpu >= 384) {
            ++smt;
        }
    }
    std::ostringstream out;
    out << "threads=" << threads << " ->";
    for (int n = 0; n < 8; ++n) {
        if (perNode[n] == 0) continue;
        out << " numa" << n << ":" << perNode[n];
    }
    if (smt > 0) {
        out << " (smt_threads=" << smt << ")";
    }
    return out.str();
}

LatencyHistogram::LatencyHistogram() : buckets_(kBuckets, 0) {}

MergedLatency summarizeLatencies(const std::vector<LatencyHistogram>& hists) {
    MergedLatency result;
    std::vector<std::uint64_t> merged(LatencyHistogram::kBuckets, 0);
    std::uint64_t samples = 0;
    std::uint64_t sumNs = 0;
    for (const auto& hist : hists) {
        samples += hist.samples();
        sumNs += hist.sumNs();
        const auto& buckets = hist.buckets();
        for (std::uint64_t i = 0; i < LatencyHistogram::kBuckets; ++i) {
            merged[i] += buckets[i];
        }
    }
    result.samples = samples;
    if (samples == 0) {
        return result;
    }
    result.avgNs = static_cast<double>(sumNs) / static_cast<double>(samples);
    const std::uint64_t p50Target = (samples + 1) / 2;
    const std::uint64_t p99Target = (samples * 99 + 99) / 100;
    std::uint64_t cumulative = 0;
    bool have50 = false;
    for (std::uint64_t i = 0; i < LatencyHistogram::kBuckets; ++i) {
        cumulative += merged[i];
        if (!have50 && cumulative >= p50Target) {
            result.p50Ns = static_cast<double>(i * 10 + 5);
            have50 = true;
        }
        if (cumulative >= p99Target) {
            result.p99Ns = static_cast<double>(i * 10 + 5);
            break;
        }
    }
    return result;
}

PthreadBarrier::PthreadBarrier(unsigned count) {
    pthread_barrier_init(&barrier_, nullptr, count);
}

PthreadBarrier::~PthreadBarrier() {
    pthread_barrier_destroy(&barrier_);
}

void PthreadBarrier::wait() {
    pthread_barrier_wait(&barrier_);
}

std::string RunReport::toJson() const {
    std::ostringstream out;
    out << std::fixed;
    out << "{\"ops\":" << ops;
    out << ",\"hits\":" << hits;
    out << ",\"elapsed_sec\":" << std::setprecision(6) << elapsedSec;
    out << ",\"throughput_mops\":" << std::setprecision(3) << throughputMops;
    out << ",\"latency_ns\":{\"p50\":" << std::setprecision(1) << p50Ns
        << ",\"p99\":" << p99Ns << ",\"avg\":" << avgNs
        << ",\"samples\":" << latencySamples << "}";
    out << ",\"memory_footprint\":" << memoryFootprint;
    out << "}";
    return out.str();
}

}  // namespace unified_bench
