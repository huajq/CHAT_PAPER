// Vendored HydraList (CHAT_OLD/hydralist) typed adapter.
//
// Threading: the data layer dereferences thread-local ThreadData on every
// operation, so worker threads registerThread() in threadInit and
// unregisterThread() in threadExit. The index spawns its own per-NUMA
// worker threads plus one combiner thread at construction (8 NUMA nodes,
// mirroring CHAT_OLD usage).
//
// Allocation: vendored ListNode operator new bumps out of per-thread
// basetable arenas (memory_alloc.h bt_data_alloc) whose storage CHAT_OLD
// used to provide from workload.cpp. This adapter provides the same
// contract: process globals defined here, one NUMA-node-0 pool sliced per
// unified worker thread, and bump cursors that persist across phases (a
// fresh thread of a later phase resumes its slice cursor instead of
// resetting it, which would corrupt the persistent data layer).
// dl.initialize() runs once in the constructor with the thread-0 slice.
//
// Miss semantics: lookup is normalized to 0-on-miss by a one-line
// vendored patch (the stock code returns an uninitialized Val_t on a
// miss); stored values are the keys themselves (>= 1), so 0 means miss.
#pragma once

#include "../IndexAdapter.h"

#include <cstdint>
#include <string>

namespace unified_bench {

class HydraListAdapter {
public:
    static constexpr const char* kName = "hydralist";
    static constexpr bool kSupportsScan = true;
    static constexpr bool kSupportsDelegatedRead = false;
    static constexpr bool kSupportsUpsert = true;

    explicit HydraListAdapter(std::uint32_t threads, int numaNodes = 8);
    ~HydraListAdapter();
    HydraListAdapter(const HydraListAdapter&) = delete;
    HydraListAdapter& operator=(const HydraListAdapter&) = delete;

    void threadInit(ThreadCtx& ctx);
    void threadExit(ThreadCtx& ctx);

    bool insert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);
    bool read(std::uint64_t key, std::uint64_t& valueOut, ThreadCtx& ctx);
    bool upsert(std::uint64_t key, std::uint64_t value, ThreadCtx& ctx);

    // Leaf-level linked-list range scan: up to `count` ascending entries
    // starting at lowKey, written to out; returns the count written.
    std::uint64_t scan(std::uint64_t lowKey, int count, std::uint64_t* out,
                       ThreadCtx& ctx);

    std::uint64_t memoryFootprint() const;
    std::string pipelineStatsJson() const { return "{}"; }
    std::string variantStatsJson() const;
    std::string variant() const { return "combiner"; }

private:
    struct Impl;
    Impl* impl_ = nullptr;  // raw pointer: destructor order is explicit
};

}  // namespace unified_bench
