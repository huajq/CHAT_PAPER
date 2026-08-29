// Workload loading and phase spans for the unified benchmark harness.
// Format: one "INSERT|READ|UPDATE <key>" record per line, keys are uint64
// in [1, 2^63). Buffers are allocated on one NUMA node (numa_alloc_onnode)
// so the measured index never reads the workload array across nodes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace unified_bench {

enum class OpKind : std::uint8_t { Insert = 0, Read = 1, Update = 2, Scan = 3 };

struct Op {
    std::uint64_t key = 0;
    OpKind kind = OpKind::Insert;
    std::uint16_t scanLen = 0;  // OpKind::Scan: page length, 1..100 (YCSB E)
};
static_assert(sizeof(Op) == 16, "Op must stay 16 bytes");

struct WorkloadConfig {
    std::uint64_t warmupOps = 80000000;
    std::uint64_t insertOps = 20000000;
    std::uint64_t txnOps = 50000000;
    int numaNode = 0;
    // YCSB E: rewrite txn READs as SCANs (length uniform in 1..100).
    bool scanTxns = false;
};

class Workload {
public:
    Workload() = default;
    Workload(const Workload&) = delete;
    Workload& operator=(const Workload&) = delete;
    Workload(Workload&& other) noexcept;
    Workload& operator=(Workload&& other) noexcept;
    ~Workload();

    // Loads datPath. When its first record is INSERT it supplies the
    // warmup/timed-insert spans, and the sibling file formed by replacing
    // the leading "load" of the basename with "txns" (when it exists)
    // supplies the txn span. Otherwise the file itself is the txn span
    // (a txns file passed directly).
    static Workload load(const std::string& datPath, const WorkloadConfig& cfg);

    const Op* warmupOps() const { return loadOps_; }
    std::uint64_t warmupSize() const { return warmupSize_; }
    const Op* insertOps() const { return loadOps_ + warmupSize_; }
    std::uint64_t insertSize() const { return insertSize_; }
    const Op* txnOps() const { return txnOps_; }
    std::uint64_t txnSize() const { return txnSize_; }

    const std::string& workloadName() const { return workloadName_; }
    const std::string& loadPath() const { return loadPath_; }
    const std::string& txnPath() const { return txnPath_; }
    bool txnIsPureRead() const { return txnPureRead_; }

private:
    Op* loadOps_ = nullptr;
    Op* txnOps_ = nullptr;
    std::uint64_t loadCapacity_ = 0;
    std::uint64_t txnCapacity_ = 0;
    std::uint64_t warmupSize_ = 0;
    std::uint64_t insertSize_ = 0;
    std::uint64_t txnSize_ = 0;
    bool txnPureRead_ = true;
    std::string workloadName_;
    std::string loadPath_;
    std::string txnPath_;
};

}  // namespace unified_bench
