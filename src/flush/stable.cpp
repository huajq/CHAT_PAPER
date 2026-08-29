#include "chat/stable.hpp"

#include "flush/flush_storage.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace chat {

FlushBatch::FlushBatch(StablePayloadFormat format, GenerationId generation,
                       std::unique_ptr<Stable[]> stables, std::size_t stableCount,
                       std::unique_ptr<FlushStorage> storage, int numaNode) noexcept
    : format_(format),
      generation_(generation),
      stables_(std::move(stables)),
      stableCount_(stableCount),
      storage_(std::move(storage)),
      numaNode_(numaNode),
      storageBytes_(storage_ ? storage_->size() : 0) {}

// Defined here where FlushStorage is complete; destruction releases the
// NUMA-owned payload region exactly once via ~FlushStorage().
FlushBatch::~FlushBatch() = default;

std::span<const MaterializedEntry> FlushBatch::materialized(const Stable& stable) const {
    if (format_ != StablePayloadFormat::MaterializedKeyTid) {
        throw std::logic_error(
            "FlushBatch::materialized requires a MaterializedKeyTid batch");
    }
    const std::uint64_t entryBytes =
        static_cast<std::uint64_t>(stable.entryCount) * sizeof(MaterializedEntry);
    if (stable.byteOffset > storageBytes_ ||
        entryBytes > static_cast<std::uint64_t>(storageBytes_) - stable.byteOffset) {
        throw std::logic_error("Stable span is outside the batch payload region");
    }
    if (stable.byteOffset % sizeof(MaterializedEntry) != 0) {
        throw std::logic_error("Stable span is misaligned for MaterializedEntry");
    }
    if (stable.entryCount == 0) {
        // No payload bytes are touched; return the empty span directly so no
        // pointer arithmetic is ever performed on a null base (zero-byte
        // payload region).
        return {};
    }
    const std::byte* base = storage_ ? storage_->data() : nullptr;
    return {reinterpret_cast<const MaterializedEntry*>(base + stable.byteOffset),
            stable.entryCount};
}

bool FlushBatch::visitMaterializedSegments(
    const Stable& stable, MaterializedSegmentVisitor visitor, void* context) const {
    if (format_ != StablePayloadFormat::MaterializedKeyTid) {
        throw std::logic_error(
            "FlushBatch::visitMaterializedSegments requires a MaterializedKeyTid batch");
    }
    if (visitor == nullptr) {
        throw std::invalid_argument("materialized segment visitor is null");
    }
    if (stable.segmentHead == Stable::kInvalidSegment) {
        const auto span = materialized(stable);
        return span.empty() || visitor(span, context);
    }
    if (storage_ == nullptr) {
        throw std::logic_error("segment-chain batch has no storage");
    }
    const auto segments = storage_->segments();
    std::vector<std::uint8_t> seen(segments.size(), 0);
    std::uint32_t current = stable.segmentHead;
    std::uint64_t logical = 0;
    for (std::uint32_t index = 0; index < stable.segmentCount; ++index) {
        if (current >= segments.size() || seen[current] != 0) {
            throw std::logic_error("materialized segment chain is cyclic or out of range");
        }
        seen[current] = 1;
        const auto& segment = segments[current];
        if (storage_->isDynamic()) {
            const auto entries = storage_->materializedSegment(segment);
            logical += segment.entryCount;
            if (!entries.empty() && !visitor(entries, context)) return false;
            current = segment.next;
            continue;
        }
        if (segment.byteOffset > storageBytes_ ||
            segment.entryCount >
                (storageBytes_ - segment.byteOffset) / sizeof(MaterializedEntry)) {
            throw std::logic_error("materialized segment is outside the batch storage");
        }
        logical += segment.entryCount;
        const auto* base = storage_->data();
        const auto entries = std::span<const MaterializedEntry>(
            reinterpret_cast<const MaterializedEntry*>(base + segment.byteOffset),
            segment.entryCount);
        if (!entries.empty() && !visitor(entries, context)) return false;
        current = segment.next;
    }
    if (current != Stable::kInvalidSegment || logical != stable.entryCount) {
        throw std::logic_error("materialized segment chain count or termination mismatch");
    }
    return true;
}

std::span<const Value> FlushBatch::tids(const Stable& stable) const {
    if (format_ != StablePayloadFormat::OrderedTid &&
        format_ != StablePayloadFormat::BorrowedOrderedSpan) {
        throw std::logic_error(
            "FlushBatch::tids requires an OrderedTid or BorrowedOrderedSpan batch");
    }
    const std::uint64_t entryBytes =
        static_cast<std::uint64_t>(stable.entryCount) * sizeof(Value);
    if (stable.byteOffset > storageBytes_ ||
        entryBytes > static_cast<std::uint64_t>(storageBytes_) - stable.byteOffset) {
        throw std::logic_error("Stable span is outside the batch payload region");
    }
    if (stable.byteOffset % sizeof(Value) != 0) {
        throw std::logic_error("Stable span is misaligned for Value");
    }
    if (stable.entryCount == 0) {
        // No payload bytes are touched; return the empty span directly so no
        // pointer arithmetic is ever performed on a null base (zero-byte
        // payload region).
        return {};
    }
    const std::byte* base = storage_ ? storage_->data() : nullptr;
    return {reinterpret_cast<const Value*>(base + stable.byteOffset), stable.entryCount};
}

}  // namespace chat
