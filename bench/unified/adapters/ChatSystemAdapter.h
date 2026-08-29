// System-level CHAT adapter: the full stack measured end to end. insert()
// goes through the WorkingNode write path (active fill, threshold-driven
// rotation, collaborative shadow serialize/enqueue, CN install + drain);
// read() goes through the production three-source direct read (active ->
// frozen -> BaseLane via the configure-once read registry). Assembly
// mirrors bench/chat_paired_workload_driver_current.cpp (same ShardMap,
// same FlushTargetConfig wiring, same NUMA placement); only the driver
// loop differs (the unified dynamic-chunk engine).
//
// Key routing: the framework write path allows one thread to write to
// exactly one WN (the per-thread NUMA arena binding is monogamous), so the
// engine partitions workers into WN write teams (teamForThread) and every
// team claims the same op range from its own chunk cursor but executes
// only the keys routed to its WN (ownsKey). Each key is written by exactly
// one thread, and a ForeignKey status can never occur (any occurrence is
// an assembly bug and aborts the run). Reads take the same team partition,
// mirroring the paired driver readOwners split.
#pragma once

#include "../IndexAdapter.h"
#include "../Workload.h"

#include <cstdint>
#include <memory>
#include <string>

namespace unified_bench {

struct ChatSystemConfig {
    std::uint32_t wnNodes = 2;             // working nodes (max = working NUMA map size)
    std::uint32_t cnNodes = 6;             // cooperative nodes / shards (max = cooperative NUMA map size)
    std::uint32_t threads = 48;            // unified worker threads
    std::uint64_t totalLoadKeys = 0;       // warmup + insert, sizes generations
    std::uint64_t arenaBytes = 0;          // per generation; 0 -> auto by load
    std::uint64_t prebuildBytes = 256ull << 20;
    std::uint64_t ringCapacity = 1024;
    std::uint64_t baseWorkerArenaBytes = 128ull << 20;
    // Delegated Base read (Task 1.8 shape): one DelegatedReader per WN,
    // coroutinesPerWorker x batchCapacity mailboxes per worker, served by
    // the same persistent CN consumers that run installs/merges.
    bool delegatedRead = false;
    // 2 readSlots/lane (cooperative_node kReadSlotsPerLane) lets 6
    // coroutines per worker run 576 mailboxes on the stock 288 lanes:
    // b32 1024 -> 1220, b128 1236 -> 1353 MOPS (2026-08-22 sweeps).
    std::uint32_t readCoroutinesPerWorker = 6;
    // Scanned optimum on the paper 96+288 shape (2026-08-22 ratio/batch
    // sweeps): 128-key mailboxes cut handoffs 4x vs 32 and lift delegated
    // read ~25% (1000 -> 1250 MOPS); 64 is the next best, C4/SMT-consumers
    // only marginally higher and off the paper topology.
    std::uint32_t readBatchCapacity = 128;
    // Total CN consumer threads across all shards (0 -> 48 x cnNodes).
    // Distributed as evenly as possible; the mailbox protocol requires
    // threads x readCoroutinesPerWorker slots <= cnThreadsTotal.
    std::uint32_t cnThreadsTotal = 0;
};

class ChatSystemAdapter {
public:
    static constexpr const char* kName = "chat-sys";
    static constexpr bool kSupportsScan = true;
    static constexpr bool kSupportsDelegatedRead = false;
    static constexpr bool kSupportsUpsert = true;

    ChatSystemAdapter(std::string variant, ChatSystemConfig config);
    ~ChatSystemAdapter();
    ChatSystemAdapter(const ChatSystemAdapter&) = delete;
    ChatSystemAdapter& operator=(const ChatSystemAdapter&) = delete;

    // Framework lifecycle hooks (detected by the driver at compile time).
    void startCooperative(int cnThreads);  // starts the CN consumer loops
    void afterLoadPhases();                // finishPendingFlush on every WN
    void pinWorker(int threadId);          // WN-team NUMA placement
    // Warm span consumed as a direct CN Base install (the paired driver
    // installWarmBase shape: 5M chunks, CN+anchor grouped and sorted,
    // StableSpec batches, open->enqueue->close->drain, ids from 2000),
    // bypassing the WN write path. Stored value is the key itself.
    void warmupBulk(const Op* ops, std::size_t count);

    // Write-team hooks (detected by the engine at compile time).
    std::uint32_t teamCount() const;  // == wnNodes
    std::uint32_t teamForThread(int threadId) const;
    std::uint32_t teamForKey(std::uint64_t key) const;
    int teamNumaNode(std::uint32_t team) const;
    bool ownsKey(std::uint64_t key, std::uint32_t team) const;

    void threadInit(ThreadCtx& ctx);
    void threadExit(ThreadCtx& ctx);

    bool insert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);
    bool read(std::uint64_t key, std::uint64_t& valueOut, ThreadCtx& ctx);
    // Ordered range scan: up to `count` keys >= lowKey in ascending order,
    // merged across Active > Frozen > Base with that recency priority. The
    // generation view (active pin + frozen lease) is captured and released
    // per materialized page, so it never holds back rotation or the ack
    // grace period. Returns the number of keys written to out (less than
    // count at the end of the key space; the caller resumes at
    // lastKey + 1).
    std::uint64_t scan(std::uint64_t lowKey, int count, std::uint64_t* out,
                       ThreadCtx& ctx);
    bool upsert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx) {
        return insert(key, value, ctx);
    }

    std::uint64_t memoryFootprint() const;
    std::string pipelineStatsJson() const;
    std::string variantStatsJson() const;
    const std::string& variant() const { return variant_; }

protected:
    // ChatSystemDelegAdapter extends this adapter with the bulk coroutine
    // read path; it needs the framework internals below.
    struct Impl;
    std::unique_ptr<Impl> impl_;
private:
    std::string variant_;
};

}  // namespace unified_bench
