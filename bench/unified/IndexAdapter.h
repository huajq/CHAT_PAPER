// Typed adapter contract for the unified benchmark harness (see
// CHAT_RESEARCH/2026-08-22-unified-benchmark-framework-plan.md §3).
// NO per-operation virtual calls: adapters expose the data plane as plain
// (inlinable) member functions and capability bits as compile-time
// constants; the driver only ever calls them through runPhase<Adapter>().
#pragma once
#include <cstdint>
#include <string>

namespace unified_bench {

// Per-thread binding context handed to every data-plane call. Adapters may
// subclass/extend it inside their own translation unit; the driver only
// ever passes it through.
struct ThreadCtx {
    int threadId = -1;
    void* opaque = nullptr;  // adapter-owned per-thread state (arena pin etc.)
};

// Compile-time run identity of one (index, variant) cell.
struct CellId {
    std::string index;    // "chat" | "artolc" | "hydralist" | "masstree" | ...
    std::string variant;  // adapter-defined, e.g. "cspl", "p3-nodrain"
};

// Contract every adapter must satisfy (concept-checked at the call site):
//
//   struct FooAdapter {
//       static constexpr const char* kName = "foo";
//       static constexpr bool kSupportsScan = false;
//       static constexpr bool kSupportsDelegatedRead = false;
//       static constexpr bool kSupportsUpsert = true;
//
//       void threadInit(ThreadCtx&);
//       void threadExit(ThreadCtx&);
//       bool insert(uint64_t key, uint64_t value, ThreadCtx&);
//       bool read(uint64_t key, uint64_t& valueOut, ThreadCtx&);
//       bool upsert(uint64_t key, uint64_t value, ThreadCtx&);
//       uint64_t scan(uint64_t lowKey, int count, uint64_t* out, ThreadCtx&);
//
//       uint64_t memoryFootprint() const;
//       void startCooperative(int cnThreads);
//       std::string pipelineStatsJson() const;  // cold path, free form
//       std::string variantStatsJson() const;
//   };
//
// Optional members may be omitted; runPhase uses if constexpr + detection
// below, so missing pieces degrade to empty/zero instead of linking.

template <typename Adapter, typename = void>
struct HasScan : std::false_type {};
template <typename Adapter>
struct HasScan<Adapter, std::void_t<decltype(std::declval<Adapter>().scan(
                            std::uint64_t{0}, 0, static_cast<std::uint64_t*>(nullptr),
                            std::declval<ThreadCtx&>()))>> : std::true_type {};

template <typename Adapter, typename = void>
struct HasPipelineStats : std::false_type {};
template <typename Adapter>
struct HasPipelineStats<Adapter, std::void_t<decltype(
                            std::declval<const Adapter>().pipelineStatsJson())>>
    : std::true_type {};

template <typename Adapter, typename = void>
struct HasVariantStats : std::false_type {};
template <typename Adapter>
struct HasVariantStats<Adapter, std::void_t<decltype(
                            std::declval<const Adapter>().variantStatsJson())>>
    : std::true_type {};

}  // namespace unified_bench
