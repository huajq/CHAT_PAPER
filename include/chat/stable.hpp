#ifndef CHAT_STABLE_HPP
#define CHAT_STABLE_HPP

// Task 7C: immutable Stable descriptors and the owned FlushBatch type.
//
// A FlushBatch is the serialized form of one frozen CacheTable generation: a
// descriptor array of Stable records plus a single contiguous payload region
// whose lifetime the batch holds (NUMA-owned for formats A/B; borrowed with
// retained owner tokens for format C, whose eligibility is proven by the
// serialization pipeline). Stable records are plain metadata (generation,
// shard, two-byte ART anchor, entry count, byte offset into the payload
// region); they never own storage and never point outside their batch.
// Payload spans handed out by materialized()/tids() are valid exactly as long
// as the FlushBatch is alive; only a std::shared_ptr<const FlushBatch>
// extends that lifetime.
//
// FlushBatch is immutable and cannot be constructed directly: the internal
// FlushBatchBuilder (src/flush/flush_storage.hpp, used by the serialization
// pipeline and tests) reserves the storage, lets the producer fill it, and
// publishes a structurally sound batch. Per the 2026-08-05 decision the
// serialization path carries NO checksum and NO content revalidation (the
// old CHAT system has none either): entry order and anchor alignment are
// guaranteed by construction (ordered DFS over the frozen ART). finalize()
// only checks the O(#stables) structural contract the accessors need for
// memory-safe span construction: per-stable offset alignment and bounds, and
// exact gapless tiling of the payload region. Cross-executable identity is
// established by replay-side digests in the benchmark, never by the index
// path.

#include "artpool_olc/Tree.h"
#include "chat/cache_table.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>

namespace chat {

struct ArtAnchor {
    std::uint8_t high = 0;
    std::uint8_t second = 0;
    friend bool operator==(ArtAnchor, ArtAnchor) = default;
};

enum class StablePayloadFormat : std::uint8_t {
    MaterializedKeyTid,   // A: 16 B/entry
    OrderedTid,           // B: 8 B/entry
    BorrowedOrderedSpan   // C: only after explicit eligibility proof
};

// Format A's 16 B/entry materialized record IS the ART leaf entry: one
// trivially copyable {key, value} POD shared by Tree::collectLeaves/merge
// and this batch's materialized() output, so the serialization pipeline
// collects directly into the final payload region with no type punning.
// (b1-cleanup Task 5: the two used to be distinct layout-compatible
// aggregates bridged by reinterpret_cast — strict-aliasing/lifetime UB.)
using MaterializedEntry = ARTPOOL_OLC::LeafEntry;
static_assert(sizeof(MaterializedEntry) == 16);
static_assert(std::is_trivially_copyable_v<MaterializedEntry>);

struct Stable {
    static constexpr std::uint32_t kInvalidSegment =
        std::numeric_limits<std::uint32_t>::max();
    GenerationId generation;
    ShardId shard;
    ArtAnchor anchor;
    std::uint32_t entryCount;
    std::uint64_t byteOffset;
    // Segment-chain representation used by the production Format-A path.
    // Legacy contiguous batches leave these fields at their defaults.
    std::uint32_t segmentHead = kInvalidSegment;
    std::uint32_t segmentCount = 0;
};

using MaterializedSegmentVisitor =
    bool (*)(std::span<const MaterializedEntry>, void* context);

// NUMA-owned or borrowed contiguous payload storage. Defined in the internal
// header src/flush/flush_storage.hpp; consumers only observe it through
// accessors.
class FlushStorage;

class FlushBatch {
public:
    ~FlushBatch();
    FlushBatch(const FlushBatch&) = delete;
    FlushBatch& operator=(const FlushBatch&) = delete;

    StablePayloadFormat format() const noexcept { return format_; }
    GenerationId generation() const noexcept { return generation_; }
    std::span<const Stable> stables() const noexcept { return {stables_.get(), stableCount_}; }

    // Payload accessors. Chosen failure mode (documented contract): misuse
    // throws std::logic_error. Each accessor verifies that the batch format
    // matches (materialized() requires MaterializedKeyTid; tids() requires
    // OrderedTid or BorrowedOrderedSpan — C shares the ordered-TID layout and
    // its borrowed region is kept alive by the batch's retained owner
    // tokens) and that stable.byteOffset/entryCount describe an aligned
    // in-region span; any violation throws. Passing a Stable that was not
    // obtained from this batch is a contract violation; only format and span
    // bounds are validated, not descriptor identity.
    std::span<const MaterializedEntry> materialized(const Stable& stable) const;
    // Visits the stable's logical entries in order, one immutable segment at
    // a time. A legacy contiguous stable is exposed as one segment. Returning
    // false stops the walk and is reported as false.
    bool visitMaterializedSegments(const Stable& stable,
                                   MaterializedSegmentVisitor visitor,
                                   void* context) const;
    std::span<const Value> tids(const Stable& stable) const;

    int numaNode() const noexcept { return numaNode_; }
    // Bytes of the contiguous payload region (descriptor array not included).
    std::size_t storageBytes() const noexcept { return storageBytes_; }

private:
    // The internal builder (src/flush/flush_storage.hpp) is the only
    // producer; it publishes through this constructor after the structural
    // bounds check.
    friend class FlushBatchBuilder;

    FlushBatch(StablePayloadFormat format, GenerationId generation,
               std::unique_ptr<Stable[]> stables, std::size_t stableCount,
               std::unique_ptr<FlushStorage> storage, int numaNode) noexcept;

    StablePayloadFormat format_;
    GenerationId generation_;
    std::unique_ptr<Stable[]> stables_;
    std::size_t stableCount_;
    std::unique_ptr<FlushStorage> storage_;
    int numaNode_;
    std::size_t storageBytes_;
};

}  // namespace chat

#endif  // CHAT_STABLE_HPP
