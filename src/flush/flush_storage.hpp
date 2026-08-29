#ifndef CHAT_FLUSH_STORAGE_HPP
#define CHAT_FLUSH_STORAGE_HPP

// Internal (src/) header for Task 7C: NUMA-owned contiguous flush storage and
// the FlushBatch builder shared by the serialization pipeline (Task 4) and
// the focused tests. This header is NOT part of the public API; consumers
// only see include/chat/stable.hpp and hold std::shared_ptr<const FlushBatch>.
//
// Per the 2026-08-05 decision the serialization path has NO checksum and NO
// content revalidation step (matching the old CHAT system): ordering and
// anchor alignment are guaranteed by construction (ordered DFS over the
// frozen ART), and identity is established by replay-side digests in the
// benchmark. The builder's finalize() therefore performs only the structural
// O(#stables) bounds contract documented on the builder below.

#include "chat/stable.hpp"
#include "chat/flush_slab_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace chat {

// Entry byte size per format; C shares the ordered-TID layout (8 B/entry).
// Throws std::invalid_argument for an unknown format. Shared by the builder
// (reserve/finalize) and the Task 4 pipeline (prefix sum).
std::size_t entrySizeFor(StablePayloadFormat format);

// Validates a NUMA node against the platform topology: std::runtime_error
// when libnuma reports NUMA unavailable, std::invalid_argument for a node
// outside [0, numa_max_node()]. Shared by the storage/builder constructors
// and the Task 4 pipeline's early placement validation.
void validateNumaNode(int numaNode);

// RAII owner of one exact-sized, NUMA-local, page-aligned contiguous range
// (numa_alloc_onnode / numa_free). Move-only; release happens exactly once.
// The constructor validates size arithmetic, explicit alignment and the NUMA
// node, and throws std::invalid_argument / std::runtime_error /
// std::bad_alloc without publishing anything on failure.
//
// Task 4 adds a borrowed variant (format C): the storage aliases a
// caller-provided ordered TID buffer, never allocates or frees, and keeps the
// caller's owner tokens alive so the region outlives every consumer of the
// published batch. The lifetime counters only track OWNED regions.
// Per-WorkingNode slab pool for generational reuse: a slab that is released
// when its FlushBatch is fully consumed (every InstallTask dropped) goes back
// to the pool instead of numa_free, so the next generation's producer skips
// both the mmap and the first-touch page faults on an already-warm region.
// Thread-safe: acquisition happens on the flush owner thread, release can
// happen on any thread that drops the batch's last reference.
class FlushStorage {
public:
    struct MaterializedAllocation {
        std::uint32_t slabIndex = 0;
        std::uint64_t byteOffset = 0;
        std::span<MaterializedEntry> entries;
    };
    struct Segment {
        std::uint64_t byteOffset = 0;
        std::uint32_t entryCount = 0;
        std::uint32_t next = Stable::kInvalidSegment;
        std::uint32_t slabIndex = 0;
        std::uint32_t capacity = 0;
    };
    // `bytes == 0` is legal and allocates nothing (data() stays nullptr).
    // `alignment` must be a power of two in [8, 4096]; numa_alloc_onnode
    // returns page-aligned memory, which covers the whole range.
    FlushStorage(std::size_t bytes, int numaNode, std::size_t alignment);
    // Empty, growable storage. Materialized segments are carved from one or
    // a small number of geometrically growing NUMA slabs.
    FlushStorage(int numaNode, std::size_t alignment);
    // Borrowed (never owning): `data`/`bytes` describe the caller region
    // (nullptr iff bytes == 0); `owners` are retained until destruction.
    // The NUMA node is descriptive metadata and is validated like the owning
    // path. Throws std::invalid_argument on inconsistent data/bytes or an
    // invalid node.
    FlushStorage(const std::byte* data, std::size_t bytes, int numaNode,
                 std::vector<std::shared_ptr<const void>> owners);
    FlushStorage(const FlushStorage&) = delete;
    FlushStorage& operator=(const FlushStorage&) = delete;
    FlushStorage(FlushStorage&& other) noexcept;
    FlushStorage& operator=(FlushStorage&& other) noexcept;
    ~FlushStorage();

    const std::byte* data() const noexcept { return base_; }
    // Writable access exists ONLY for owned regions (the producer's fill
    // path); a borrowed region is read-only by contract and returns nullptr
    // here, so the caller-region const_cast can never be used to write.
    std::byte* writableData() noexcept { return owned_ ? base_ : nullptr; }
    std::size_t size() const noexcept { return bytes_; }
    int numaNode() const noexcept { return numaNode_; }
    bool isDynamic() const noexcept { return dynamic_; }
    std::span<const Segment> segments() const noexcept { return segments_; }
    MaterializedAllocation allocateMaterializedSegment(std::size_t capacity);
    void reserveDynamicSlab(std::size_t bytes);
    // Attaches a slab pool: new slabs are acquired from it and owned dynamic
    // slabs are returned to it at destruction instead of numa_free.
    void setSlabPool(FlushSlabPool* pool) noexcept { slabPool_ = pool; }
    std::span<const MaterializedEntry> materializedSegment(
        const Segment& segment) const;

    // Diagnostics for the lifetime tests (mirrors CacheTable::LifetimeCounts).
    struct LifetimeCounts {
        std::uint64_t regionsAllocated = 0;
        std::uint64_t regionsReleased = 0;
        std::uint64_t bytesAllocated = 0;
        std::uint64_t bytesReleased = 0;
    };
    static LifetimeCounts lifetimeCountsForTesting() noexcept;

private:
    friend class FlushBatchBuilder;
    std::byte* base_ = nullptr;
    std::size_t bytes_ = 0;
    int numaNode_ = -1;
    bool owned_ = true;
    bool dynamic_ = false;
    std::vector<std::shared_ptr<const void>> owners_;
    struct Slab {
        std::byte* base = nullptr;
        std::size_t bytes = 0;
        bool owned = true;
        bool pooled = false;  // return to slabPool_ at destruction, not numa_free
    };
    std::vector<Slab> slabs_;
    std::vector<std::size_t> slabUsed_;
    FlushSlabPool* slabPool_ = nullptr;  // non-owning; outlives this storage
    std::size_t alignment_ = 64;
    // Dynamic Format-A batches amortize NUMA allocation across many immutable
    // segments. The slab grows geometrically after this initial 64 MiB region.
    std::size_t nextSlabBytes_ = 64 * 1024 * 1024;
    std::vector<Segment> segments_;
};


// Sole producer of FlushBatch. Construction reserves the descriptor array
// (`stableCount` zero-initialized Stable records) and, when `payloadBytes` is
// non-zero, one NUMA-local payload region; the producer then fills both
// through descriptors()/payload() and publishes with finalize().
//
// finalize() performs ONLY the structural bounds contract that keeps the
// batch accessors memory-safe (any failure throws std::runtime_error and
// nothing is published; the builder stays reusable/destructible):
//   - every byteOffset is aligned to the entry size;
//   - the stables tile the payload region exactly: each byteOffset equals the
//     running cursor and the regions end exactly at payloadBytes
//     (overflow-checked).
// There is deliberately NO checksum, key-order, anchor/shard or generation
// revalidation: content correctness is a construction invariant of the
// pipeline (ordered DFS over the frozen ART), and duplicate (shard, anchor)
// descriptors are impossible because the pipeline's catalog enumerates each
// owned anchor exactly once.
// A zero-entry batch (no stables, no payload bytes) and zero-entry stables
// are legal. The copying constructor rejects format C (BorrowedOrderedSpan)
// with std::invalid_argument; format C is produced through the borrowing
// constructor below, which aliases caller storage instead of copying it.
class FlushBatchBuilder {
public:
    FlushBatchBuilder(StablePayloadFormat format, GenerationId generation,
                      std::size_t stableCount, std::size_t payloadBytes,
                      int numaNode, std::size_t alignment = 64);
    // Task 4 format C borrowing path: the batch's payload region aliases
    // `borrowedPayload` (exactly `payloadBytes`, a whole number of Value
    // entries; nullptr iff zero) and retains every owner token so the region
    // outlives all consumers. Descriptors are filled through descriptors()
    // exactly like the copying path; payload() stays empty (the borrowed
    // region is never writable through the builder). finalize() runs the same
    // structural bounds check (OrderedTid layout: 8 B/entry).
    FlushBatchBuilder(GenerationId generation, std::size_t stableCount,
                      const void* borrowedPayload, std::size_t payloadBytes,
                      int numaNode, std::vector<std::shared_ptr<const void>> owners);
    FlushBatchBuilder(const FlushBatchBuilder&) = delete;
    FlushBatchBuilder& operator=(const FlushBatchBuilder&) = delete;
    // Forwards a per-WorkingNode slab pool to the dynamic Format-A storage
    // created by enableMaterializedSegments(); must be called before it.
    void setSlabPool(FlushSlabPool* pool) noexcept { slabPool_ = pool; }
    FlushBatchBuilder(FlushBatchBuilder&&) = delete;
    FlushBatchBuilder& operator=(FlushBatchBuilder&&) = delete;
    ~FlushBatchBuilder();

    // Writable views of the reserved storage, valid until finalize() or
    // destruction. The producer fills each Stable's generation/shard/anchor/
    // entryCount/byteOffset and the payload bytes. payload() is empty for the
    // borrowing (format C) path.
    std::span<Stable> descriptors() noexcept { return {stables_.get(), stableCount_}; }
    std::span<std::byte> payload() noexcept {
        return (storage_ && !borrowed_ && !dynamicSegments_)
                   ? std::span<std::byte>(storage_->writableData(), storage_->size())
                   : std::span<std::byte>();
    }

    struct MaterializedSegmentAllocation {
        std::uint32_t index = 0;
        std::span<MaterializedEntry> entries;
    };

    struct MaterializedSegmentDiagnostics {
        std::uint64_t allocationNs = 0;
        std::uint64_t payloadTouchedPages = 0;
        std::uint64_t reservedEntries = 0;
        std::uint64_t usedEntries = 0;
    };

    // Switch an owned Format-A builder into direct segment mode. This is
    // additive to the legacy exact-payload constructor so existing callers
    // retain the contiguous contract while the production serializer can grow
    // slabs without a count pass.
    void enableMaterializedSegments(std::size_t initialCapacity = 256);
    void reserveMaterializedSegments(std::size_t capacity);
    void reserveMaterializedSegments(std::size_t capacity,
                                     std::size_t segmentCapacity);
    void reserveMaterializedSlab(std::size_t bytes);
    void setStableCount(std::size_t stableCount);
    MaterializedSegmentAllocation allocateMaterializedSegment(
        std::size_t minimumCapacity);
    void commitMaterializedSegment(std::uint32_t segment,
                                   std::size_t initialized);
    void linkMaterializedSegments(std::uint32_t segment, std::uint32_t next);
    std::uint32_t materializedSegmentNext(std::uint32_t segment) const;
    MaterializedSegmentDiagnostics materializedSegmentDiagnostics() const;

    // Segment metadata is written before finalize(). The bytes themselves are
    // still filled through payload(), so this additive API preserves the
    // existing builder while allowing immutable non-migrating chains.
    std::uint32_t addMaterializedSegment(std::uint64_t byteOffset,
                                         std::uint32_t entryCount,
                                         std::uint32_t next = Stable::kInvalidSegment);
    void setMaterializedSegmentNext(std::uint32_t segment,
                                    std::uint32_t next);
    void setMaterializedSegmentChain(std::size_t stableIndex,
                                     std::uint32_t head,
                                     std::uint32_t segmentCount);

    // Runs the structural bounds check and publishes the immutable batch.
    // Throws std::runtime_error on any bounds violation and std::logic_error
    // when called twice.
    std::shared_ptr<const FlushBatch> finalize();

private:
    StablePayloadFormat format_;
    GenerationId generation_;
    int numaNode_;
    std::unique_ptr<Stable[]> stables_;
    std::size_t stableCount_ = 0;
    std::size_t descriptorCapacity_ = 0;
    std::unique_ptr<FlushStorage> storage_;
    FlushSlabPool* slabPool_ = nullptr;  // non-owning; forwarded to dynamic storage
    bool borrowed_ = false;
    bool dynamicSegments_ = false;
    bool finalized_ = false;
    // The primary metadata array has one address-stable slot per catalog
    // anchor. Overflow metadata is separate because it may grow while helpers
    // are filling primary slots.
    std::vector<FlushStorage::Segment> segments_;
    std::vector<FlushStorage::Segment> overflowSegments_;
    mutable std::mutex segmentMutex_;
    std::atomic<std::uint32_t> nextMaterializedSegment_{0};
    std::atomic<std::uint64_t> materializedSegmentAllocationNs_{0};
    std::size_t initialMaterializedSegmentCapacity_ = 0;
    std::size_t reservedSegmentCapacity_ = 0;  // primary metadata slots
    std::size_t reservedSegmentEntryCapacity_ = 0;
    std::uint32_t reservedPrimarySlabIndex_ = 0;
    std::size_t reservedPrimaryByteOffset_ = 0;
    // The backing NUMA allocation outlives this builder. Keep the primary
    // payload base here so concurrent overflow slab-vector growth cannot
    // invalidate a primary allocation's vector element reference.
    std::byte* reservedPrimaryBase_ = nullptr;
};

}  // namespace chat

#endif  // CHAT_FLUSH_STORAGE_HPP
