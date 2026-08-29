#include "flush/flush_storage.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

#include <numa.h>

namespace chat {
namespace {

void validateAlignment(std::size_t alignment) {
    // numa_alloc_onnode returns page-aligned memory, so every power-of-two
    // alignment up to the page size is honored without over-allocation.
    constexpr std::size_t kPageAlignment = 4096;
    if (!std::has_single_bit(alignment) || alignment < alignof(std::uint64_t) ||
        alignment > kPageAlignment) {
        throw std::invalid_argument(
            "flush storage alignment must be a power of two in [8, 4096]");
    }
}

std::atomic<std::uint64_t> gRegionsAllocated{0};
std::atomic<std::uint64_t> gRegionsReleased{0};
std::atomic<std::uint64_t> gBytesAllocated{0};
std::atomic<std::uint64_t> gBytesReleased{0};

}  // namespace

FlushSlabPool::SlabBlock FlushSlabPool::acquire(std::size_t bytes, int numaNode) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t best = free_.size();
        for (std::size_t i = 0; i < free_.size(); ++i) {
            if (free_[i].bytes >= bytes &&
                (best == free_.size() || free_[i].bytes < free_[best].bytes)) {
                best = i;
            }
        }
        if (best != free_.size()) {
            const SlabBlock block = free_[best];
            free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(best));
            ++hits_;
            return block;
        }
    }
    ++misses_;
    auto* base = static_cast<std::byte*>(numa_alloc_onnode(bytes, numaNode));
    if (base == nullptr) throw std::bad_alloc();
    gRegionsAllocated.fetch_add(1, std::memory_order_relaxed);
    gBytesAllocated.fetch_add(bytes, std::memory_order_relaxed);
    return SlabBlock{base, bytes};
}

void FlushSlabPool::release(SlabBlock block) {
    if (block.base == nullptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_.size() < maxBlocks_) {
        free_.push_back(block);
        return;
    }
    numa_free(block.base, block.bytes);
    gRegionsReleased.fetch_add(1, std::memory_order_relaxed);
    gBytesReleased.fetch_add(block.bytes, std::memory_order_relaxed);
}

void FlushSlabPool::drain() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const SlabBlock& block : free_) {
        numa_free(block.base, block.bytes);
        gRegionsReleased.fetch_add(1, std::memory_order_relaxed);
        gBytesReleased.fetch_add(block.bytes, std::memory_order_relaxed);
    }
    free_.clear();
}

std::size_t entrySizeFor(StablePayloadFormat format) {
    switch (format) {
        case StablePayloadFormat::MaterializedKeyTid:
            return sizeof(MaterializedEntry);
        case StablePayloadFormat::OrderedTid:
        case StablePayloadFormat::BorrowedOrderedSpan:
            // C shares the ordered-TID layout (8 B/entry); only the storage
            // ownership differs (borrowed, never copied).
            return sizeof(Value);
    }
    throw std::invalid_argument("unknown stable payload format");
}

void validateNumaNode(int numaNode) {
    if (numa_available() < 0) {
        throw std::runtime_error("libnuma reports that NUMA is unavailable");
    }
    if (numaNode < 0 || numaNode > numa_max_node()) {
        throw std::invalid_argument(
            "flush storage NUMA node is outside the available topology");
    }
}

FlushStorage::FlushStorage(std::size_t bytes, int numaNode, std::size_t alignment)
    : bytes_(bytes), numaNode_(numaNode), alignment_(alignment) {
    validateNumaNode(numaNode);
    validateAlignment(alignment);
    if (bytes == 0) {
        return;
    }
    base_ = static_cast<std::byte*>(numa_alloc_onnode(bytes, numaNode));
    if (base_ == nullptr) {
        throw std::bad_alloc();
    }
    gRegionsAllocated.fetch_add(1, std::memory_order_relaxed);
    gBytesAllocated.fetch_add(bytes, std::memory_order_relaxed);
}

FlushStorage::FlushStorage(int numaNode, std::size_t alignment)
    : numaNode_(numaNode), dynamic_(true), alignment_(alignment) {
    validateNumaNode(numaNode);
    validateAlignment(alignment);
}

FlushStorage::FlushStorage(const std::byte* data, std::size_t bytes, int numaNode,
                           std::vector<std::shared_ptr<const void>> owners)
    : base_(const_cast<std::byte*>(data)),
      bytes_(bytes),
      numaNode_(numaNode),
      owned_(false),
      owners_(std::move(owners)) {
    validateNumaNode(numaNode);
    if ((data == nullptr) != (bytes == 0)) {
        throw std::invalid_argument(
            "borrowed flush storage requires data == nullptr iff bytes == 0");
    }
    if (bytes % sizeof(Value) != 0) {
        throw std::invalid_argument(
            "borrowed flush storage must hold a whole number of Value entries");
    }
    // The base_ const_cast is never used to write: the borrowing builder
    // hands out an empty payload() span, and FlushBatch exposes only const
    // accessors. Borrowed regions never touch the lifetime counters.
}

FlushStorage::FlushStorage(FlushStorage&& other) noexcept
    : base_(std::exchange(other.base_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      numaNode_(std::exchange(other.numaNode_, -1)),
      owned_(std::exchange(other.owned_, true)),
      dynamic_(std::exchange(other.dynamic_, false)),
      owners_(std::move(other.owners_)),
      slabs_(std::move(other.slabs_)),
      slabUsed_(std::move(other.slabUsed_)),
      alignment_(std::exchange(other.alignment_, 64)),
      nextSlabBytes_(std::exchange(other.nextSlabBytes_, 64 * 1024 * 1024)),
      segments_(std::move(other.segments_)) {}

FlushStorage& FlushStorage::operator=(FlushStorage&& other) noexcept {
    if (this != &other) {
        if (owned_ && base_ != nullptr) {
            numa_free(base_, bytes_);
            gRegionsReleased.fetch_add(1, std::memory_order_relaxed);
            gBytesReleased.fetch_add(bytes_, std::memory_order_relaxed);
        }
        base_ = std::exchange(other.base_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        numaNode_ = std::exchange(other.numaNode_, -1);
        owned_ = std::exchange(other.owned_, true);
        dynamic_ = std::exchange(other.dynamic_, false);
        owners_ = std::move(other.owners_);
        slabs_ = std::move(other.slabs_);
        slabUsed_ = std::move(other.slabUsed_);
        alignment_ = std::exchange(other.alignment_, 64);
        nextSlabBytes_ = std::exchange(other.nextSlabBytes_, 64 * 1024 * 1024);
        segments_ = std::move(other.segments_);
    }
    return *this;
}

FlushStorage::~FlushStorage() {
    for (const Slab& slab : slabs_) {
        if (slab.owned && slab.base != nullptr) {
            if (slab.pooled && slabPool_ != nullptr) {
                slabPool_->release(FlushSlabPool::SlabBlock{slab.base, slab.bytes});
                continue;
            }
            numa_free(slab.base, slab.bytes);
            gRegionsReleased.fetch_add(1, std::memory_order_relaxed);
            gBytesReleased.fetch_add(slab.bytes, std::memory_order_relaxed);
        }
    }
    if (owned_ && base_ != nullptr) {
        numa_free(base_, bytes_);
        gRegionsReleased.fetch_add(1, std::memory_order_relaxed);
        gBytesReleased.fetch_add(bytes_, std::memory_order_relaxed);
    }
}

FlushStorage::MaterializedAllocation
FlushStorage::allocateMaterializedSegment(std::size_t capacity) {
    if (!dynamic_ || !owned_) {
        throw std::logic_error("materialized segment allocation requires dynamic owned storage");
    }
    if (capacity == 0 || capacity > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("materialized segment capacity is invalid");
    }
    const std::size_t bytes = capacity * sizeof(MaterializedEntry);
    std::size_t slab = slabs_.empty() ? 0 : slabs_.size() - 1;
    if (slabs_.empty() || bytes > slabs_[slab].bytes - slabUsed_[slab]) {
        slab = slabs_.size();
    }
    if (slab == slabs_.size()) {
        const std::size_t slabBytes = std::max<std::size_t>(bytes, nextSlabBytes_);
        if (slabPool_ != nullptr) {
            const auto block = slabPool_->acquire(slabBytes, numaNode_);
            slabs_.push_back(Slab{block.base, block.bytes, true, true});
            slabUsed_.push_back(0);
            bytes_ += block.bytes;
        } else {
            auto* base = static_cast<std::byte*>(numa_alloc_onnode(slabBytes, numaNode_));
            if (base == nullptr) throw std::bad_alloc();
            slabs_.push_back(Slab{base, slabBytes, true, false});
            slabUsed_.push_back(0);
            bytes_ += slabBytes;
            gRegionsAllocated.fetch_add(1, std::memory_order_relaxed);
            gBytesAllocated.fetch_add(slabBytes, std::memory_order_relaxed);
        }
        nextSlabBytes_ = std::min<std::size_t>(
            std::max(nextSlabBytes_ * 2, slabBytes),
            std::numeric_limits<std::size_t>::max() / 2);
    }
    const std::size_t offset = slabUsed_[slab];
    slabUsed_[slab] += bytes;
    segments_.push_back(Segment{static_cast<std::uint64_t>(offset), 0,
                                Stable::kInvalidSegment,
                                static_cast<std::uint32_t>(slab),
                                static_cast<std::uint32_t>(capacity)});
    return MaterializedAllocation{
        static_cast<std::uint32_t>(slab), static_cast<std::uint64_t>(offset),
        {reinterpret_cast<MaterializedEntry*>(slabs_[slab].base + offset), capacity}};
}

void FlushStorage::reserveDynamicSlab(std::size_t bytes) {
    if (!dynamic_ || !owned_ || bytes == 0) {
        throw std::logic_error("dynamic slab reservation requires owned storage");
    }
    if (!slabs_.empty() && slabs_.back().bytes - slabUsed_.back() >= bytes) return;
    const std::size_t slabBytes = std::max(bytes, nextSlabBytes_);
    if (slabPool_ != nullptr) {
        // The 167.8 MiB primary reservation is the dominant per-cycle
        // allocation; reuse pooled (already first-touched) slabs for it.
        const auto block = slabPool_->acquire(slabBytes, numaNode_);
        slabs_.push_back(Slab{block.base, block.bytes, true, true});
        slabUsed_.push_back(0);
        bytes_ += block.bytes;
    } else {
        auto* base = static_cast<std::byte*>(numa_alloc_onnode(slabBytes, numaNode_));
        if (base == nullptr) throw std::bad_alloc();
        slabs_.push_back(Slab{base, slabBytes, true, false});
        slabUsed_.push_back(0);
        bytes_ += slabBytes;
        gRegionsAllocated.fetch_add(1, std::memory_order_relaxed);
        gBytesAllocated.fetch_add(slabBytes, std::memory_order_relaxed);
    }
    nextSlabBytes_ = std::min<std::size_t>(
        std::max(nextSlabBytes_ * 2, slabBytes),
        std::numeric_limits<std::size_t>::max() / 2);
}

std::span<const MaterializedEntry> FlushStorage::materializedSegment(
    const Segment& segment) const {
    if (!dynamic_ || segment.slabIndex >= slabs_.size() ||
        segment.entryCount > segment.capacity) {
        throw std::logic_error("invalid dynamic materialized segment");
    }
    const Slab& slab = slabs_[segment.slabIndex];
    const std::size_t bytes = static_cast<std::size_t>(segment.entryCount) *
                              sizeof(MaterializedEntry);
    if (segment.byteOffset > slab.bytes || bytes > slab.bytes - segment.byteOffset) {
        throw std::logic_error("dynamic materialized segment is outside its slab");
    }
    return {reinterpret_cast<const MaterializedEntry*>(slab.base + segment.byteOffset),
            segment.entryCount};
}

FlushStorage::LifetimeCounts FlushStorage::lifetimeCountsForTesting() noexcept {
    return {gRegionsAllocated.load(std::memory_order_relaxed),
            gRegionsReleased.load(std::memory_order_relaxed),
            gBytesAllocated.load(std::memory_order_relaxed),
            gBytesReleased.load(std::memory_order_relaxed)};
}

FlushBatchBuilder::FlushBatchBuilder(StablePayloadFormat format, GenerationId generation,
                                     std::size_t stableCount, std::size_t payloadBytes,
                                     int numaNode, std::size_t alignment)
    : format_(format), generation_(generation), numaNode_(numaNode) {
    if (format == StablePayloadFormat::BorrowedOrderedSpan) {
        // This builder only produces batches from copied payload storage;
        // format C uses the borrowing constructor.
        throw std::invalid_argument(
            "BorrowedOrderedSpan batches are not built from copied payload storage");
    }
    (void)entrySizeFor(format);
    validateNumaNode(numaNode);
    validateAlignment(alignment);
    if (stableCount > std::numeric_limits<std::size_t>::max() / sizeof(Stable)) {
        throw std::invalid_argument("flush batch descriptor array size overflows");
    }
    if (stableCount > 0) {
        stables_ = std::make_unique<Stable[]>(stableCount);
    }
    stableCount_ = stableCount;
    descriptorCapacity_ = stableCount;
    // Any allocation failure here (std::bad_alloc) frees the descriptor array
    // through stables_'s RAII and publishes nothing.
    if (payloadBytes > 0) {
        storage_ = std::make_unique<FlushStorage>(payloadBytes, numaNode, alignment);
    }
}

FlushBatchBuilder::FlushBatchBuilder(GenerationId generation, std::size_t stableCount,
                                     const void* borrowedPayload,
                                     std::size_t payloadBytes, int numaNode,
                                     std::vector<std::shared_ptr<const void>> owners)
    : format_(StablePayloadFormat::BorrowedOrderedSpan),
      generation_(generation),
      numaNode_(numaNode),
      borrowed_(true) {
    validateNumaNode(numaNode);
    if (stableCount > std::numeric_limits<std::size_t>::max() / sizeof(Stable)) {
        throw std::invalid_argument("flush batch descriptor array size overflows");
    }
    if (stableCount > 0) {
        stables_ = std::make_unique<Stable[]>(stableCount);
    }
    stableCount_ = stableCount;
    descriptorCapacity_ = stableCount;
    if (payloadBytes > 0 || borrowedPayload != nullptr) {
        storage_ = std::make_unique<FlushStorage>(
            static_cast<const std::byte*>(borrowedPayload), payloadBytes, numaNode,
            std::move(owners));
    }
}

FlushBatchBuilder::~FlushBatchBuilder() = default;

void FlushBatchBuilder::enableMaterializedSegments(std::size_t initialCapacity) {
    if (finalized_ || borrowed_ || format_ != StablePayloadFormat::MaterializedKeyTid) {
        throw std::logic_error("dynamic segments require an owned Format-A builder");
    }
    if (dynamicSegments_) return;
    if (storage_ != nullptr && storage_->size() != 0) {
        throw std::logic_error("dynamic segments cannot reuse reserved contiguous payload");
    }
    if (initialCapacity == 0) {
        throw std::invalid_argument("initial materialized segment capacity is zero");
    }
    storage_ = std::make_unique<FlushStorage>(numaNode_, 64);
    if (slabPool_ != nullptr) {
        storage_->setSlabPool(slabPool_);
    }
    initialMaterializedSegmentCapacity_ = initialCapacity;
    dynamicSegments_ = true;
}

void FlushBatchBuilder::reserveMaterializedSegments(std::size_t capacity) {
    if (!dynamicSegments_ || finalized_ || capacity == 0) {
        throw std::logic_error("invalid materialized segment reservation");
    }
    std::lock_guard<std::mutex> lock(segmentMutex_);
    segments_.resize(capacity);
    reservedSegmentCapacity_ = capacity;
}

void FlushBatchBuilder::reserveMaterializedSegments(std::size_t capacity,
                                                    std::size_t segmentCapacity) {
    reserveMaterializedSegments(capacity);
    if (segmentCapacity == 0 || capacity > std::numeric_limits<std::size_t>::max() /
                                      segmentCapacity) {
        throw std::invalid_argument("materialized segment reservation overflows");
    }
    reservedSegmentEntryCapacity_ = segmentCapacity;
    const std::size_t bytes = capacity * segmentCapacity * sizeof(MaterializedEntry);
    std::lock_guard<std::mutex> lock(segmentMutex_);
    storage_->reserveDynamicSlab(bytes);
    reservedPrimarySlabIndex_ = static_cast<std::uint32_t>(storage_->slabs_.size() - 1);
    reservedPrimaryByteOffset_ = storage_->slabUsed_.back();
    reservedPrimaryBase_ = storage_->slabs_.back().base;
    if (bytes > storage_->slabs_.back().bytes - reservedPrimaryByteOffset_) {
        throw std::bad_alloc();
    }
    // ReserveDynamicSlab only ensures capacity. Advance the bump cursor so a
    // dynamic overflow allocation cannot reuse any fixed primary payload.
    storage_->slabUsed_.back() += bytes;
}

void FlushBatchBuilder::reserveMaterializedSlab(std::size_t bytes) {
    if (!dynamicSegments_ || finalized_ || bytes == 0 || storage_ == nullptr) {
        throw std::logic_error("invalid materialized slab reservation");
    }
    std::lock_guard<std::mutex> lock(segmentMutex_);
    storage_->reserveDynamicSlab(bytes);

}

void FlushBatchBuilder::setStableCount(std::size_t stableCount) {
    if (finalized_ || descriptorCapacity_ != 0 || stables_ != nullptr) {
        throw std::logic_error("stable count can only be set on an empty builder");
    }
    if (stableCount > std::numeric_limits<std::size_t>::max() / sizeof(Stable)) {
        throw std::invalid_argument("flush batch descriptor array size overflows");
    }
    if (stableCount != 0) stables_ = std::make_unique<Stable[]>(stableCount);
    stableCount_ = stableCount;
    descriptorCapacity_ = stableCount;
}

FlushBatchBuilder::MaterializedSegmentAllocation
FlushBatchBuilder::allocateMaterializedSegment(std::size_t minimumCapacity) {
    if (!dynamicSegments_ || storage_ == nullptr) {
        throw std::logic_error("dynamic materialized segments are not enabled");
    }
    const auto started = std::chrono::steady_clock::now();
    std::size_t capacity = std::max(minimumCapacity,
                                    initialMaterializedSegmentCapacity_);
    MaterializedSegmentAllocation result;
    // Clamp to the reserved entry capacity while the reserved pool has
    // segments left: a doubling-growth ask (> reserved entry capacity)
    // would otherwise force every overflowing anchor onto the
    // mutex-guarded overflow path (~24us per allocation measured in
    // deployment). A smaller reserved segment just makes the walk commit
    // and ask again; the overflow path remains as the exhaustion fallback.
    const std::uint32_t nextReserved =
        nextMaterializedSegment_.load(std::memory_order_acquire);
    const bool reservedAvailable =
        reservedSegmentEntryCapacity_ != 0 && nextReserved < reservedSegmentCapacity_;
    if (reservedAvailable && capacity > reservedSegmentEntryCapacity_) {
        capacity = reservedSegmentEntryCapacity_;
    }
    if (reservedAvailable && capacity <= reservedSegmentEntryCapacity_) {
        const std::uint32_t index = nextMaterializedSegment_.fetch_add(1, std::memory_order_acq_rel);
        if (index < reservedSegmentCapacity_) {
            const std::size_t bytes = reservedSegmentEntryCapacity_ * sizeof(MaterializedEntry);
            const std::size_t offset = reservedPrimaryByteOffset_ + index * bytes;
            segments_[index] = FlushStorage::Segment{
                static_cast<std::uint64_t>(offset), 0, Stable::kInvalidSegment,
                reservedPrimarySlabIndex_,
                static_cast<std::uint32_t>(reservedSegmentEntryCapacity_)};
            result = {index, {reinterpret_cast<MaterializedEntry*>(reservedPrimaryBase_ + offset),
                              reservedSegmentEntryCapacity_}};
        }
    }
    if (result.entries.empty()) {
        // The slab bump and metadata slot reservation are serialized, but the
        // overflow metadata is separate from fixed primary slots so a helper
        // can never invalidate primary metadata another helper is publishing.
        std::lock_guard<std::mutex> lock(segmentMutex_);
        const auto allocation = storage_->allocateMaterializedSegment(capacity);
        const auto stored = storage_->segments();
        if (stored.empty()) {
            throw std::logic_error("dynamic segment allocation produced no metadata");
        }
        const std::uint32_t index = static_cast<std::uint32_t>(
            reservedSegmentCapacity_ == 0
                ? segments_.size()
                : reservedSegmentCapacity_ + overflowSegments_.size());
        if (reservedSegmentCapacity_ == 0) {
            segments_.push_back(stored.back());
        } else {
            overflowSegments_.push_back(stored.back());
        }
        result = {index, allocation.entries};
    }
    materializedSegmentAllocationNs_.fetch_add(
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count()),
        std::memory_order_relaxed);
    return result;
}

void FlushBatchBuilder::commitMaterializedSegment(std::uint32_t segment,
                                                  std::size_t initialized) {
    if (!dynamicSegments_) {
        throw std::logic_error("invalid materialized segment commit");
    }
    if (segment < reservedSegmentCapacity_) {
        if (segment >= nextMaterializedSegment_.load(std::memory_order_acquire) ||
            initialized > segments_[segment].capacity) {
            throw std::logic_error("invalid materialized segment commit");
        }
        segments_[segment].entryCount = static_cast<std::uint32_t>(initialized);
        return;
    }
    std::lock_guard<std::mutex> lock(segmentMutex_);
    if (reservedSegmentCapacity_ == 0) {
        if (segment >= segments_.size() || initialized > segments_[segment].capacity) {
            throw std::logic_error("invalid materialized segment commit");
        }
        segments_[segment].entryCount = static_cast<std::uint32_t>(initialized);
        return;
    }
    const std::size_t overflow = segment - reservedSegmentCapacity_;
    if (overflow >= overflowSegments_.size() ||
        initialized > overflowSegments_[overflow].capacity) {
        throw std::logic_error("invalid materialized segment commit");
    }
    overflowSegments_[overflow].entryCount = static_cast<std::uint32_t>(initialized);
}

void FlushBatchBuilder::linkMaterializedSegments(std::uint32_t segment,
                                                std::uint32_t next) {
    if (!dynamicSegments_) {
        throw std::logic_error("invalid materialized segment link");
    }
    if (segment < reservedSegmentCapacity_) {
        if (segment >= nextMaterializedSegment_.load(std::memory_order_acquire)) {
            throw std::logic_error("invalid materialized segment link");
        }
        segments_[segment].next = next;
        return;
    }
    std::lock_guard<std::mutex> lock(segmentMutex_);
    if (reservedSegmentCapacity_ == 0) {
        if (segment >= segments_.size() ||
            (next != Stable::kInvalidSegment && next >= segments_.size())) {
            throw std::logic_error("invalid materialized segment link");
        }
        segments_[segment].next = next;
        return;
    }
    const std::size_t overflow = segment - reservedSegmentCapacity_;
    if (overflow >= overflowSegments_.size() ||
        (next != Stable::kInvalidSegment &&
         next >= reservedSegmentCapacity_ + overflowSegments_.size())) {
        throw std::logic_error("invalid materialized segment link");
    }
    overflowSegments_[overflow].next = next;
}

std::uint32_t FlushBatchBuilder::materializedSegmentNext(
    std::uint32_t segment) const {
    if (!dynamicSegments_) {
        throw std::logic_error("invalid materialized segment index");
    }
    if (segment < reservedSegmentCapacity_) {
        if (segment >= nextMaterializedSegment_.load(std::memory_order_acquire)) {
            throw std::logic_error("invalid materialized segment index");
        }
        return segments_[segment].next;
    }
    std::lock_guard<std::mutex> lock(segmentMutex_);
    if (reservedSegmentCapacity_ == 0) {
        if (segment >= segments_.size()) {
            throw std::logic_error("invalid materialized segment index");
        }
        return segments_[segment].next;
    }
    const std::size_t overflow = segment - reservedSegmentCapacity_;
    if (overflow >= overflowSegments_.size()) {
        throw std::logic_error("invalid materialized segment index");
    }
    return overflowSegments_[overflow].next;
}

FlushBatchBuilder::MaterializedSegmentDiagnostics
FlushBatchBuilder::materializedSegmentDiagnostics() const {
    MaterializedSegmentDiagnostics result;
    result.allocationNs = materializedSegmentAllocationNs_.load(std::memory_order_relaxed);
    constexpr std::size_t kPageBytes = 4096;
    struct PageRange {
        std::uint32_t slab = 0;
        std::uint64_t first = 0;
        std::uint64_t last = 0;
    };
    std::vector<PageRange> ranges;
    std::lock_guard<std::mutex> lock(segmentMutex_);
    const auto addRange = [&ranges](std::uint32_t slab, std::uint64_t offset,
                                    std::uint64_t entries) {
        if (entries == 0) return;
        const std::uint64_t bytes = entries * sizeof(MaterializedEntry);
        ranges.push_back({slab, offset / kPageBytes,
                          (offset + bytes - 1) / kPageBytes});
    };
    if (reservedSegmentCapacity_ != 0) {
        result.reservedEntries = reservedSegmentCapacity_ * reservedSegmentEntryCapacity_;
    }
    const auto account = [&result, &addRange](const FlushStorage::Segment& segment) {
        result.reservedEntries += segment.capacity;
        result.usedEntries += segment.entryCount;
        addRange(segment.slabIndex, segment.byteOffset, segment.entryCount);
    };
    if (reservedSegmentCapacity_ == 0) {
        for (const auto& segment : segments_) account(segment);
    } else {
        for (const auto& segment : segments_) {
            result.usedEntries += segment.entryCount;
            addRange(segment.slabIndex, segment.byteOffset, segment.entryCount);
        }
        for (const auto& segment : overflowSegments_) account(segment);
    }
    std::sort(ranges.begin(), ranges.end(), [](const PageRange& left,
                                               const PageRange& right) {
        return left.slab == right.slab ? left.first < right.first
                                       : left.slab < right.slab;
    });
    std::uint32_t slab = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t last = 0;
    for (const PageRange& range : ranges) {
        if (range.slab != slab || range.first > last + 1) {
            result.payloadTouchedPages += range.last - range.first + 1;
            slab = range.slab;
            last = range.last;
        } else if (range.last > last) {
            result.payloadTouchedPages += range.last - last;
            last = range.last;
        }
    }
    return result;
}

std::uint32_t FlushBatchBuilder::addMaterializedSegment(
    std::uint64_t byteOffset, std::uint32_t entryCount, std::uint32_t next) {
    if (finalized_) {
        throw std::logic_error("cannot append a segment after finalize");
    }
    if (format_ != StablePayloadFormat::MaterializedKeyTid || borrowed_) {
        throw std::logic_error("segments require an owned Format-A builder");
    }
    if (byteOffset % sizeof(MaterializedEntry) != 0) {
        throw std::invalid_argument("materialized segment offset is misaligned");
    }
    segments_.push_back(FlushStorage::Segment{byteOffset, entryCount, next, 0,
                                               entryCount});
    return static_cast<std::uint32_t>(segments_.size() - 1);
}

void FlushBatchBuilder::setMaterializedSegmentChain(
    std::size_t stableIndex, std::uint32_t head, std::uint32_t segmentCount) {
    if (finalized_ || stableIndex >= stableCount_) {
        throw std::logic_error("invalid stable segment-chain update");
    }
    if (format_ != StablePayloadFormat::MaterializedKeyTid || borrowed_) {
        throw std::logic_error("segments require an owned Format-A builder");
    }
    stables_[stableIndex].segmentHead = head;
    stables_[stableIndex].segmentCount = segmentCount;
}

void FlushBatchBuilder::setMaterializedSegmentNext(std::uint32_t segment,
                                                   std::uint32_t next) {
    if (finalized_ || segment >= segments_.size() ||
        (next != Stable::kInvalidSegment && next >= segments_.size())) {
        throw std::logic_error("invalid materialized segment link");
    }
    if (segment < reservedSegmentCapacity_) {
        segments_[segment].next = next;
    } else if (reservedSegmentCapacity_ != 0) {
        const std::size_t overflow = segment - reservedSegmentCapacity_;
        if (overflow >= overflowSegments_.size()) {
            throw std::logic_error("invalid materialized segment link");
        }
        overflowSegments_[overflow].next = next;
    } else {
        segments_[segment].next = next;
    }
}

std::shared_ptr<const FlushBatch> FlushBatchBuilder::finalize() {
    if (finalized_) {
        throw std::logic_error("FlushBatchBuilder::finalize called twice");
    }
    if (reservedSegmentCapacity_ != 0 && !overflowSegments_.empty()) {
        segments_.insert(segments_.end(), overflowSegments_.begin(), overflowSegments_.end());
    }
    const std::size_t entrySize = entrySizeFor(format_);
    const std::uint64_t totalBytes = storage_ ? storage_->size() : 0;

    // Structural bounds only (O(#stables)): aligned offsets, in-region spans
    // and exact gapless tiling keep every accessor span memory-safe. There is
    // no content revalidation here by design (see the header contract).
    const bool segmentMode = !segments_.empty();
    std::uint64_t cursor = 0;
    for (std::size_t index = 0; index < stableCount_; ++index) {
        const Stable& stable = stables_[index];
        if (stable.byteOffset > totalBytes) {
            throw std::runtime_error("stable byte offset is outside the payload region");
        }
        if (stable.byteOffset % entrySize != 0) {
            throw std::runtime_error("stable byte offset is misaligned");
        }
        if (!segmentMode && stable.byteOffset != cursor) {
            throw std::runtime_error("stable byte offset does not tile the payload region");
        }
        const std::uint64_t available =
            totalBytes - (segmentMode ? stable.byteOffset : cursor);
        if (stable.entryCount > available / entrySize) {
            throw std::runtime_error("stable entry count exceeds the payload region");
        }
        if (!segmentMode) cursor += stable.entryCount * entrySize;
    }
    if (!segmentMode && cursor != totalBytes) {
        throw std::runtime_error("stables do not exactly cover the payload region");
    }

    if (!segments_.empty()) {
        if (format_ != StablePayloadFormat::MaterializedKeyTid || borrowed_ ||
            storage_ == nullptr) {
            throw std::runtime_error("invalid segment-chain storage");
        }
        const std::size_t segmentBytes = sizeof(MaterializedEntry);
        std::vector<std::uint8_t> referenced(segments_.size(), 0);
        for (std::size_t stableIndex = 0; stableIndex < stableCount_; ++stableIndex) {
            const Stable& stable = stables_[stableIndex];
            if (stable.segmentHead == Stable::kInvalidSegment) {
                if (stable.segmentCount != 0 || stable.entryCount != 0) {
                    throw std::runtime_error("stable has no head for non-empty segment chain");
                }
                continue;
            }
            std::uint32_t current = stable.segmentHead;
            std::uint64_t logical = 0;
            for (std::uint32_t visited = 0; visited < stable.segmentCount; ++visited) {
                if (current >= segments_.size() || referenced[current] != 0) {
                    throw std::runtime_error("segment chain is cyclic or out of range");
                }
                referenced[current] = 1;
                const auto& segment = segments_[current];
                if (segment.byteOffset % segmentBytes != 0 ||
                    (!storage_->isDynamic() &&
                     (segment.byteOffset > totalBytes ||
                      segment.entryCount >
                          (totalBytes - segment.byteOffset) / segmentBytes)) ||
                    (storage_->isDynamic() &&
                     (segment.slabIndex >= storage_->slabs_.size() ||
                      segment.entryCount > segment.capacity))) {
                    throw std::runtime_error("segment is outside the payload region");
                }
                logical += segment.entryCount;
                current = segment.next;
            }
            if (current != Stable::kInvalidSegment || logical != stable.entryCount) {
                throw std::runtime_error("segment chain count or termination mismatch");
            }
        }
        storage_->segments_ = std::move(segments_);
    }

    finalized_ = true;
    return std::shared_ptr<const FlushBatch>(
        new FlushBatch(format_, generation_, std::move(stables_), stableCount_,
                       std::move(storage_), numaNode_));
}

}  // namespace chat
