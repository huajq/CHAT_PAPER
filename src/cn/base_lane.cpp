#include <xmmintrin.h>
// Task 7D-2: BaseAnchorCatalog build/find and the B1 BaseLane two-phase
// install. See include/chat/base_lane.hpp for the contract and the exact
// InstallCounters provenance.

#include <chrono>
#include "chat/base_lane.hpp"

#include "artpool_olc/N.h"
#include "artpool_olc/MergeBreakdown.h"

#include <cstddef>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace chat {

namespace {

// Allocation accounting belongs to one worker's current install call, not
// to the shared BaseLane. Tree allocator callbacks execute synchronously on
// the installing thread, so this TLS window is exact and race-free.
thread_local BaseLane* activeInstallLane = nullptr;
thread_local InstallCounters* activeInstallCounters = nullptr;

class InstallAllocationWindow {
public:
    InstallAllocationWindow(BaseLane& lane, InstallCounters& counters) {
        if (activeInstallLane != nullptr || activeInstallCounters != nullptr) {
            throw std::logic_error("nested BaseLane install allocation window");
        }
        activeInstallLane = &lane;
        activeInstallCounters = &counters;
    }
    ~InstallAllocationWindow() {
        activeInstallCounters = nullptr;
        activeInstallLane = nullptr;
    }
};

struct SegmentValidation {
    ArtAnchor anchor{};
    std::uint64_t previousKey = 0;
    std::uint64_t entries = 0;
    bool first = true;
};

bool validateMaterializedSegment(std::span<const MaterializedEntry> entries,
                                 void* context) {
    auto& state = *static_cast<SegmentValidation*>(context);
    for (const MaterializedEntry& entry : entries) {
        const std::uint64_t key = entry.key;
        if (key > static_cast<std::uint64_t>(INT64_MAX)) {
            throw std::invalid_argument("Stable entry key is outside the key domain");
        }
        if (static_cast<std::uint8_t>(key >> 56) != state.anchor.high ||
            static_cast<std::uint8_t>(key >> 48) != state.anchor.second) {
            throw std::invalid_argument("Stable entry key is outside the stable anchor");
        }
        if (!state.first && key <= state.previousKey) {
            throw std::invalid_argument("Stable entries are not strictly ascending");
        }
        state.first = false;
        state.previousKey = key;
        ++state.entries;
    }
    return true;
}

struct SegmentOrderCheck {
    std::uint64_t previousKey = 0;
    bool first = true;
    bool ordered = true;
};

bool checkMaterializedOrder(std::span<const MaterializedEntry> entries,
                            void* context) {
    auto& state = *static_cast<SegmentOrderCheck*>(context);
    for (const MaterializedEntry& entry : entries) {
        if (!state.first && entry.key <= state.previousKey) {
            state.ordered = false;
            return false;
        }
        state.first = false;
        state.previousKey = entry.key;
    }
    return true;
}

bool gatherMaterializedSegment(std::span<const MaterializedEntry> entries,
                               void* context) {
    auto* out = static_cast<std::vector<MaterializedEntry>*>(context);
    out->insert(out->end(), entries.begin(), entries.end());
    return true;
}

struct SegmentMerge {
    ARTPOOL_OLC::Tree* tree = nullptr;
};

bool mergeMaterializedSegment(std::span<const MaterializedEntry> entries,
                              void* context) {
    auto& state = *static_cast<SegmentMerge*>(context);
    state.tree->merge(entries);
    return true;
}

constexpr std::size_t kArenaSliceAlignment = 128;

std::size_t alignUp(std::size_t value, std::size_t alignment) {
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::invalid_argument("BaseLane prebuild size overflow");
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace

// ---------------------------------------------------------------------------
// BaseAnchorCatalog
// ---------------------------------------------------------------------------

BaseAnchorCatalog BaseAnchorCatalog::build(const ShardMap& shardMap, ShardId shard) {
    // placement() validates that the shard exists in this map.
    (void)shardMap.placement(shard);
    BaseAnchorCatalog catalog;
    for (std::uint32_t highByte = 0; highByte < 128; ++highByte) {
        const ShardPlacement& placement =
            shardMap.route(static_cast<std::uint64_t>(highByte) << 56);
        if (placement.shard != shard) {
            continue;
        }
        // ShardMap shards are unique and contiguous from zero, so this is the
        // same placement record that placement(shard) returned; the
        // cooperative node cannot disagree within one shard's catalog.
        for (std::uint32_t second = 0; second < 256; ++second) {
            catalog.entries_.push_back(
                {shard, placement.cooperativeNode,
                 ArtAnchor{static_cast<std::uint8_t>(highByte),
                           static_cast<std::uint8_t>(second)}});
        }
    }
    return catalog;
}

const BaseAnchorCatalogEntry& BaseAnchorCatalog::find(ArtAnchor anchor) const {
    const std::uint32_t target =
        (static_cast<std::uint32_t>(anchor.high) << 8) | anchor.second;
    std::size_t lo = 0;
    std::size_t hi = entries_.size();
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        const BaseAnchorCatalogEntry& entry = entries_[mid];
        const std::uint32_t key =
            (static_cast<std::uint32_t>(entry.anchor.high) << 8) | entry.anchor.second;
        if (key < target) {
            lo = mid + 1;
        } else if (key > target) {
            hi = mid;
        } else {
            return entry;
        }
    }
    throw std::out_of_range("anchor is outside this shard's base anchor catalog");
}

// ---------------------------------------------------------------------------
// BaseLane
// ---------------------------------------------------------------------------

NumaArenaConfig BaseLane::validateAndMakeArenaConfig(ShardId shard,
                                                     CooperativeNodeId cn,
                                                     const ShardMap& map,
                                                     const BaseAnchorCatalog& catalog,
                                                     BaseLaneConfig config) {
    const ShardPlacement& placement = map.placement(shard);  // out_of_range if absent
    if (placement.cooperativeNode != cn) {
        throw std::invalid_argument(
            "BaseLane cooperative node disagrees with the shard's routed placement");
    }
    // 257 N256 nodes (4160 B each) per owned high byte of skeleton.
    const std::uint64_t ownedHighBytes = catalog.size() / 256;
    const std::uint64_t prebuildBytes = ownedHighBytes * 257 * 4160;
    const std::size_t alignedPrebuild =
        alignUp(static_cast<std::size_t>(prebuildBytes), kArenaSliceAlignment);
    if (config.workerArenaBytes < kArenaSliceAlignment) {
        throw std::invalid_argument(
            "BaseLane requires at least 128 bytes per CN worker arena slice");
    }
    const std::size_t workers = placement.cooperativeThreadCount;
    if (workers > (std::numeric_limits<std::size_t>::max() - alignedPrebuild) /
                      config.workerArenaBytes) {
        throw std::invalid_argument("BaseLane arena size overflow");
    }
    const std::size_t capacity =
        alignedPrebuild + workers * config.workerArenaBytes;
    NumaArenaConfig arenaConfig{placement.baseNumaNode, capacity, alignedPrebuild,
                                placement.cooperativeThreadCount};
    // CN/Base allocator slices are padded to one cache line each (WN
    // CacheTable arenas keep packed 24 B). Ablation control:
    // CHAT_ABL_NO_PAD_CN_SLICES restores the packed layout.
    arenaConfig.padWorkerSlicesToCacheLine =
        std::getenv("CHAT_ABL_NO_PAD_CN_SLICES") == nullptr;
    return arenaConfig;
}

BaseLane::BaseLane(ShardId shard, CooperativeNodeId cooperativeNode,
                   const ShardMap& shardMap, BaseLaneConfig config)
    : shardMap_(&shardMap),
      shard_(shard),
      cooperativeNode_(cooperativeNode),
      workerCount_(shardMap.placement(shard).cooperativeThreadCount),
      catalog_(BaseAnchorCatalog::build(shardMap, shard)),
      allocator_(validateAndMakeArenaConfig(shard, cooperativeNode, shardMap,
                                            catalog_, config)),
      tree_(ARTPOOL_OLC::TreeCallbacks{this, &BaseLane::allocateCallback,
                                       &BaseLane::allocateOwnedCallback,
                                       &BaseLane::deallocateOwnedCallback,
                                       true}) {
    // Direct-node table goes through the owned channel so it is released
    // individually at Tree destruction; the skeleton is bump-allocated from
    // the prebuild slice (same shape as CacheTable's constructor).
    tree_.initDirectNodes();
    NodeAllocator::unbindCurrent();
    auto prebuildBinding = allocator_.bindPrebuild();
    std::uint8_t builtHighByte = 0;
    bool haveBuilt = false;
    for (const BaseAnchorCatalogEntry& entry : catalog_.entries()) {
        if (!haveBuilt || entry.anchor.high != builtHighByte) {
            tree_.buildBalancedTree(static_cast<std::uint64_t>(entry.anchor.high));
            builtHighByte = entry.anchor.high;
            haveBuilt = true;
        }
    }
    // An empty catalog (the shard owns no high byte) is impossible: every
    // shard of a valid ShardMap owns at least one of the 128 high bytes.
}

void* BaseLane::allocateCallback(void* context, std::size_t size, std::size_t alignment) {
    auto* self = static_cast<BaseLane*>(context);
    // Every arena node allocation is a node the merge publishes. The ART
    // node sizes are distinct, so the size class identifies the node type
    // exactly; growth replacements (N16/N48/N256) count as structural
    // transitions, N4-sized allocations are new-level creations.
    if (activeInstallLane == self && activeInstallCounters != nullptr) {
        ++activeInstallCounters->node_publications;
        activeInstallCounters->cache_lines_touched += (size + 63) / 64;
        if (size > sizeof(ARTPOOL_OLC::N4)) {
            ++activeInstallCounters->structural_transitions;
        }
    }
    return self->allocator_.allocateNode(size, alignment);
}

void* BaseLane::allocateOwnedCallback(void* context, std::size_t size,
                                      std::size_t alignment) {
    auto* self = static_cast<BaseLane*>(context);
    return self->allocator_.allocateOwned(size, alignment);
}

void BaseLane::deallocateOwnedCallback(void* context, void* address, std::size_t size,
                                       std::size_t alignment) {
    auto* self = static_cast<BaseLane*>(context);
    self->allocator_.releaseOwned(address, size, alignment);
}

namespace {

// Delta-translating leaf walk over a verbatim arena replica: every internal
// child pointer stored in the replica still carries the source arena
// address, so it is translated by the replica delta before dereference.
// Inline leaves are values and need no translation. Merge does not need key
// order, but reusing getChildren keeps the node-layout handling identical
// to the ordered traversal.
// Frozen-tree enumerator (default; CHAT_ABL_NO_FROZEN_WALK restores the generic walk). Emits children in exactly
// the order N::getChildren(0..255) produces (N4/N16: ascending key order
// with slot-position tie-break, i.e. stable by mint order -- the
// authoritative order for duplicate keys; N48/N256: ascending byte
// order), but skips the optimistic-read restart protocol and the 256-slot
// staging buffer. The walked tree is a frozen shadow replica (or a
// drained frozen generation): publication completes before CNs may read
// it, and it stays immutable until merge completion plus ack (the
// single-shadow lifecycle), so no concurrent mutation can exist and the
// version guard can never fire.
bool frozenWalkEnabled() {
    static const bool off =
        std::getenv("CHAT_ABL_NO_FROZEN_WALK") != nullptr;
    return !off;
}

bool walkShadowLeaves(const ARTPOOL_OLC::InlineChildSlot &slot,
                      const std::ptrdiff_t delta,
                      bool (*emit)(const ARTPOOL_OLC::InlineLeaf &, void *),
                      void *context);

bool walkShadowChildren(const ARTPOOL_OLC::InlineChildSlot &childIn,
                        const std::ptrdiff_t delta,
                        bool (*emit)(const ARTPOOL_OLC::InlineLeaf &, void *),
                        void *context) {
    ARTPOOL_OLC::InlineChildSlot child = childIn;
    if (child.kind() == ARTPOOL_OLC::SlotKind::Internal) {
        const ARTPOOL_OLC::N *translated =
            reinterpret_cast<const ARTPOOL_OLC::N *>(
                reinterpret_cast<const char *>(child.decodeInternal()) +
                delta);
        child = ARTPOOL_OLC::InlineChildSlot::encodeInternal(
            const_cast<ARTPOOL_OLC::N *>(translated));
    }
    return walkShadowLeaves(child, delta, emit, context);
}

bool walkShadowLeaves(const ARTPOOL_OLC::InlineChildSlot &slot,
                      const std::ptrdiff_t delta,
                      bool (*emit)(const ARTPOOL_OLC::InlineLeaf &, void *),
                      void *context) {
    if (slot.kind() == ARTPOOL_OLC::SlotKind::InlineLeaf) {
        return emit(slot.decodeInlineLeaf(), context);
    }
    if (slot.kind() != ARTPOOL_OLC::SlotKind::Internal) {
        return true;
    }
    const ARTPOOL_OLC::N *node =
        static_cast<const ARTPOOL_OLC::N *>(slot.decodeInternal());
    if (frozenWalkEnabled()) {
        switch (node->getType()) {
            case ARTPOOL_OLC::NTypes::N4: {
                const auto *n = static_cast<const ARTPOOL_OLC::N4 *>(node);
                unsigned c = n->countLoadRelaxed();
                if (c > 4) c = 4;  // active-path over-bump (same as generic)
                std::uint8_t idx[4] = {0, 1, 2, 3};
                for (unsigned i = 1; i < c; ++i) {
                    const std::uint8_t v = idx[i];
                    unsigned j = i;
                    while (j > 0 && n->keys[idx[j - 1]] > n->keys[v]) {
                        idx[j] = idx[j - 1];
                        --j;
                    }
                    idx[j] = v;
                }
                for (unsigned i = 0; i < c; ++i) {
                    if (!walkShadowChildren(
                            ARTPOOL_OLC::loadSlotRelaxed(n->children[idx[i]]),
                            delta, emit, context)) {
                        return false;
                    }
                }
                return true;
            }
            case ARTPOOL_OLC::NTypes::N16: {
                const auto *n = static_cast<const ARTPOOL_OLC::N16 *>(node);
                unsigned c = n->countLoadRelaxed();
                if (c > 16) c = 16;
                std::uint8_t idx[16];
                for (unsigned i = 0; i < 16; ++i) idx[i] = i;
                for (unsigned i = 1; i < c; ++i) {
                    const std::uint8_t v = idx[i];
                    unsigned j = i;
                    while (j > 0 &&
                           ARTPOOL_OLC::N16::flipSign(n->keys[idx[j - 1]]) >
                               ARTPOOL_OLC::N16::flipSign(n->keys[v])) {
                        idx[j] = idx[j - 1];
                        --j;
                    }
                    idx[j] = v;
                }
                for (unsigned i = 0; i < c; ++i) {
                    if (!walkShadowChildren(
                            ARTPOOL_OLC::loadSlotRelaxed(n->children[idx[i]]),
                            delta, emit, context)) {
                        return false;
                    }
                }
                return true;
            }
            case ARTPOOL_OLC::NTypes::N48: {
                const auto *n = static_cast<const ARTPOOL_OLC::N48 *>(node);
                for (unsigned i = 0; i < 256; ++i) {
                    const std::uint8_t ci = n->childIndex[i];
                    if (ci == ARTPOOL_OLC::N48::emptyMarker) continue;
                    if (!walkShadowChildren(
                            ARTPOOL_OLC::loadSlotRelaxed(n->children[ci]),
                            delta, emit, context)) {
                        return false;
                    }
                }
                return true;
            }
            case ARTPOOL_OLC::NTypes::N256: {
                const auto *n = static_cast<const ARTPOOL_OLC::N256 *>(node);
                for (unsigned i = 0; i < 256; ++i) {
                    const ARTPOOL_OLC::InlineChildSlot child =
                        ARTPOOL_OLC::loadSlotRelaxed(n->children[i]);
                    if (child == ARTPOOL_OLC::InlineChildSlot::null()) {
                        continue;
                    }
                    if (!walkShadowChildren(child, delta, emit, context)) {
                        return false;
                    }
                }
                return true;
            }
        }
    }
    std::tuple<std::uint8_t, ARTPOOL_OLC::InlineChildSlot> children[256];
    std::uint32_t childrenCount = 0;
    ARTPOOL_OLC::N::getChildren(node, 0, 255, children, childrenCount);
    for (std::uint32_t i = 0; i < childrenCount; ++i) {
        ARTPOOL_OLC::InlineChildSlot child = std::get<1>(children[i]);
        if (child.kind() == ARTPOOL_OLC::SlotKind::Internal) {
            const ARTPOOL_OLC::N *translated =
                reinterpret_cast<const ARTPOOL_OLC::N *>(
                    reinterpret_cast<const char *>(child.decodeInternal()) +
                    delta);
            child = ARTPOOL_OLC::InlineChildSlot::encodeInternal(
                const_cast<ARTPOOL_OLC::N *>(translated));
        }
        if (!walkShadowLeaves(child, delta, emit, context)) {
            return false;
        }
    }
    return true;
}

}  // namespace

namespace {

// Merge-side dedup: the active tree tolerates same-key duplicates from
// racing appends (positional leaf copies, and split-child vs stray
// copies). Emission order within a node follows slot position, and
// appends mint duplicates at increasing positions, so among equal keys
// the LATEST emitted copy is authoritative (the reader's
// last-full-key-leaf rule). The structural merge requires a
// strictly-unique sorted run: stable-sort by key and keep the last copy
// of each.
// Merge run-length histogram (diagnostic; dumped at process exit when
// CHAT_ABL_GEN_RAWART_LOG is set). Bins: 1,2,3,4,5-8,9-16,17-64,65-512,>512.
std::atomic<std::uint64_t> gMergeRunLenHist[9] = {};
struct MergeRunLenHistDump {
    ~MergeRunLenHistDump() {
        if (std::getenv("CHAT_ABL_GEN_RAWART_LOG") == nullptr) return;
        std::fprintf(stderr, "RUNLEN");
        for (int i = 0; i < 9; ++i) {
            std::fprintf(stderr, " %llu",
                         static_cast<unsigned long long>(
                             gMergeRunLenHist[i].load()));
        }
        std::fprintf(stderr, "\n");
    }
};
MergeRunLenHistDump gMergeRunLenHistDump;

void noteMergeRunLen(std::size_t len) {
    static const bool on = std::getenv("CHAT_ABL_GEN_RAWART_LOG") != nullptr;
    if (!on) return;
    std::size_t bin = 8;
    if (len <= 4) bin = len - 1;
    else if (len <= 8) bin = 4;
    else if (len <= 16) bin = 5;
    else if (len <= 64) bin = 6;
    else if (len <= 512) bin = 7;
    gMergeRunLenHist[bin].fetch_add(1, std::memory_order_relaxed);
}

// CHAT_ABL_NO_RUN_TIMING disables the two steady_clock calls bracketing
// every grafted run; the run_graft_ns metrics then report ~0. A/B control
// for the measurement hook itself.
bool runTimingEnabled() {
    static const bool off = std::getenv("CHAT_ABL_NO_RUN_TIMING") != nullptr;
    return !off;
}

// Small-run sort fast path (default; CHAT_ABL_NO_SMALLRUN_SORT disables): single forward pass detects "already sorted and
// duplicate-free" (the common case: runs stream off the ordered walk) and
// skips all writes; short out-of-order runs take a stable insertion sort
// instead of the generic mergesort machinery. The duplicate rule below is
// unchanged either way: stable order, last copy wins.
bool smallRunSortEnabled() {
    static const bool off =
        std::getenv("CHAT_ABL_NO_SMALLRUN_SORT") != nullptr;
    return !off;
}

std::size_t sortDedupMergeRun(ARTPOOL_OLC::LeafEntry *buf, std::size_t len) {
    noteMergeRunLen(len);
    if (len > 1) {
        if (smallRunSortEnabled()) {
            bool sorted = true;
            bool hasDup = false;
            for (std::size_t i = 1; i < len; ++i) {
                if (buf[i].key < buf[i - 1].key) {
                    sorted = false;
                    break;
                }
                hasDup = hasDup || (buf[i].key == buf[i - 1].key);
            }
            if (sorted && !hasDup) return len;
            if (!sorted) {
                if (len <= 8) {
                    for (std::size_t i = 1; i < len; ++i) {
                        const ARTPOOL_OLC::LeafEntry v = buf[i];
                        std::size_t j = i;
                        while (j > 0 && buf[j - 1].key > v.key) {
                            buf[j] = buf[j - 1];
                            --j;
                        }
                        buf[j] = v;
                    }
                } else {
                    std::stable_sort(buf, buf + len,
                                     [](const ARTPOOL_OLC::LeafEntry &a,
                                        const ARTPOOL_OLC::LeafEntry &b) {
                                         return a.key < b.key;
                                     });
                }
            }
        } else {
            std::stable_sort(buf, buf + len,
                             [](const ARTPOOL_OLC::LeafEntry &a,
                                const ARTPOOL_OLC::LeafEntry &b) {
                                 return a.key < b.key;
                             });
        }
    }
    std::size_t w = 0;
    for (std::size_t i = 0; i < len;) {
        std::size_t j = i + 1;
        while (j < len && buf[j].key == buf[i].key) ++j;
        buf[w++] = buf[j - 1];
        i = j;
    }
    return w;
}

// Density gate for the structural graft (M3): the k2-run streaming graft
// pays a fixed per-run descent into the base anchor; at the current key
// density (~76 entries per two-byte anchor) runs average ~1.1-1.5 entries
// and the per-run overhead exceeds the per-key install it replaces.
// Anchors below the gate take the same per-key install path as the flat
// pipeline; dense anchors keep the structural graft.
// CHAT_ABL_GRAFT_MIN_ENTRIES overrides the gate (a huge value disables
// the structural graft entirely, the merge-engineering-off ablation cell).
std::size_t structuralGraftMinEntries() {
    static const std::size_t v = [] {
        const char* e = std::getenv("CHAT_ABL_GRAFT_MIN_ENTRIES");
        if (e == nullptr || *e == 0) return static_cast<std::size_t>(128);
        return static_cast<std::size_t>(std::stoull(e));
    }();
    return v;
}

}  // namespace

std::uint64_t BaseLane::liveBytesForTesting() const {
    std::uint64_t total = 0;
    std::vector<const ARTPOOL_OLC::N *> stack{tree_.rootNode()};
    std::tuple<uint8_t, ARTPOOL_OLC::InlineChildSlot> children[256];
    while (!stack.empty()) {
        const ARTPOOL_OLC::N *node = stack.back();
        stack.pop_back();
        if (node == nullptr) continue;
        switch (node->getType()) {
            case ARTPOOL_OLC::NTypes::N4:
                total += sizeof(ARTPOOL_OLC::N4);
                break;
            case ARTPOOL_OLC::NTypes::N16:
                total += sizeof(ARTPOOL_OLC::N16);
                break;
            case ARTPOOL_OLC::NTypes::N48:
                total += sizeof(ARTPOOL_OLC::N48);
                break;
            case ARTPOOL_OLC::NTypes::N256:
                total += sizeof(ARTPOOL_OLC::N256);
                break;
        }
        uint32_t count = 0;
        ARTPOOL_OLC::N::getChildren(node, 0, 255, children, count);
        for (uint32_t i = 0; i < count; ++i) {
            const auto &slot = std::get<1>(children[i]);
            if (slot.kind() == ARTPOOL_OLC::SlotKind::Internal) {
                stack.push_back(
                    static_cast<const ARTPOOL_OLC::N *>(
                        slot.decodeInternal()));
            }
        }
    }
    return total;
}

std::uint64_t BaseLane::mergeShadowAnchor(const ARTPOOL_OLC::N *shadowAnchor,
                                          std::ptrdiff_t replicaDelta,
                                          const chat::ArtAnchor &anchor,
                                          std::uint32_t worker) {
    if (!allocator_.isBoundWorker(worker)) {
        chat::NumaArena::unbindCurrent();
        allocator_.bindWorkerPersistent(worker);
    }
    if (shadowAnchor->getCount() == 0) {
        return 0;  // prebuilt-but-empty anchor: nothing below
    }
    const std::uint64_t l0 = ARTPOOL_OLC::gMergeBreakdown.lockedOps.load(std::memory_order_relaxed);
    const std::uint64_t n0 = ARTPOOL_OLC::gMergeBreakdown.newNodes.load(std::memory_order_relaxed);
    const std::uint64_t s0 = ARTPOOL_OLC::gMergeBreakdown.splitTransitions.load(std::memory_order_relaxed);
    const std::uint64_t r0 = ARTPOOL_OLC::gMergeBreakdown.casRetries.load(std::memory_order_relaxed);
    const std::uint64_t q0 = ARTPOOL_OLC::gMergeBreakdown.restarts.load(std::memory_order_relaxed);
    const std::uint64_t c0 = ARTPOOL_OLC::gMergeBreakdown.lockSlotCas.load(std::memory_order_relaxed);
    const std::uint64_t u0 = ARTPOOL_OLC::gMergeBreakdown.lockUpgrade.load(std::memory_order_relaxed);
    const std::uint64_t e0 = ARTPOOL_OLC::gMergeBreakdown.lockExactCount.load(std::memory_order_relaxed);
    const std::uint64_t g40 = ARTPOOL_OLC::gMergeBreakdown.nodesN4.load(std::memory_order_relaxed);
    const std::uint64_t g160 = ARTPOOL_OLC::gMergeBreakdown.nodesN16.load(std::memory_order_relaxed);
    const std::uint64_t g480 = ARTPOOL_OLC::gMergeBreakdown.nodesN48.load(std::memory_order_relaxed);
    struct ScopeGuard {
        ~ScopeGuard() { ARTPOOL_OLC::gMergeBreakdownActive = false; }
    } guard;
    std::uint64_t merged = 0;
    // Resolve the Base anchor subtree once: the sorted-run structural merge
    // needs the N256 anchor root; anything else keeps the per-key path.
    const auto baseHandle = tree_.subtreeForPrefix(
        ARTPOOL_OLC::TwoBytePrefix{anchor.high, anchor.second});
    const bool structural =
        baseHandle.slot().kind() == ARTPOOL_OLC::SlotKind::Internal &&
        static_cast<const ARTPOOL_OLC::N *>(baseHandle.slot().decodeInternal())
                ->getType() == ARTPOOL_OLC::NTypes::N256 &&
        shadowAnchor->getCount() >= structuralGraftMinEntries();
    if (structural) {
        // Per-op breakdown counters stay off the per-key install path: they
        // are global atomics and would otherwise be ticked per inserted key.
        ARTPOOL_OLC::gMergeBreakdownActive = true;
        ARTPOOL_OLC::N256 *anchorRoot =
            static_cast<ARTPOOL_OLC::N256 *>(const_cast<ARTPOOL_OLC::N *>(
                static_cast<const ARTPOOL_OLC::N *>(
                    baseHandle.slot().decodeInternal())));
        ARTPOOL_OLC::Tree::MergeRunStats st{};
        // First-level prefetch: issue T0 prefetches for every k[2] slot
        // child subtree before the walk. Key order is not physical
        // locality -- Base nodes are scattered across arena generations --
        // so merging would otherwise serialize one cache miss per slot.
        // The anchor root itself is contiguous (hardware-prefetcher
        // friendly), the 244-ish decoded children land in the LLC long
        // before their run is merged (the whole batch is ~16 KB).
        for (std::uint32_t b = 0; b < 256; ++b) {
            const ARTPOOL_OLC::InlineChildSlot cur =
                ARTPOOL_OLC::loadSlotRelaxed(anchorRoot->children[b]);
            if (cur.kind() == ARTPOOL_OLC::SlotKind::Internal) {
                _mm_prefetch(
                    static_cast<const char *>(cur.decodeInternal()),
                    _MM_HINT_T0);
            }
        }
        // Streaming run flush: the walk is ordered, so k[2]-runs are
        // contiguous; graft each run as it emerges (no whole-anchor buffer).
        // (Anchor-level batch graft measured 2026-10-19: small regression
        // at sparse density; per-run frame is not the cost, slot-level
        // merge work is. Kept streaming.)
        std::uint64_t runGraftNs = 0;
        const auto walkT0 = std::chrono::steady_clock::now();
        {
            struct StreamCtx {
                ARTPOOL_OLC::Tree *tree;
                ARTPOOL_OLC::N256 *anchorRoot;
                ARTPOOL_OLC::Tree::MergeRunStats *st;
                ARTPOOL_OLC::LeafEntry runBuf[512];
                std::size_t runLen = 0;
                std::uint64_t total = 0;
                std::uint8_t curK2 = 0;
                std::uint64_t graftNs = 0;
            } sctx{&tree_, anchorRoot, &st};
            auto flushRun = [](StreamCtx *c) {
                if (c->runLen == 0) return;
                c->runLen = sortDedupMergeRun(c->runBuf, c->runLen);
                if (runTimingEnabled()) {
                    const auto t0 = std::chrono::steady_clock::now();
                    c->tree->graftOneShadowRun(c->anchorRoot, c->curK2,
                                               c->runBuf,
                                               c->runBuf + c->runLen, *c->st);
                    c->graftNs += static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0).count());
                } else {
                    c->tree->graftOneShadowRun(c->anchorRoot, c->curK2,
                                               c->runBuf,
                                               c->runBuf + c->runLen, *c->st);
                }
                c->runLen = 0;
            };
            walkShadowLeaves(
                ARTPOOL_OLC::InlineChildSlot::encodeInternal(
                    const_cast<ARTPOOL_OLC::N *>(shadowAnchor)),
                replicaDelta,
                [](const ARTPOOL_OLC::InlineLeaf &leaf, void *opaque) {
                    auto *c = static_cast<StreamCtx *>(opaque);
                    const std::uint8_t k2 =
                        static_cast<std::uint8_t>(leaf.key >> 40);
                    if (c->runLen == 512 ||
                        (c->runLen != 0 && k2 != c->curK2)) {
                        c->runLen = sortDedupMergeRun(c->runBuf, c->runLen);
                        if (runTimingEnabled()) {
                            const auto t0 = std::chrono::steady_clock::now();
                            c->tree->graftOneShadowRun(
                                c->anchorRoot, c->curK2, c->runBuf,
                                c->runBuf + c->runLen, *c->st);
                            c->graftNs += static_cast<std::uint64_t>(
                                std::chrono::duration_cast<
                                    std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count());
                        } else {
                            c->tree->graftOneShadowRun(
                                c->anchorRoot, c->curK2, c->runBuf,
                                c->runBuf + c->runLen, *c->st);
                        }
                        c->runLen = 0;
                    }
                    if (c->runLen == 0) c->curK2 = k2;
                    c->runBuf[c->runLen++] =
                        ARTPOOL_OLC::LeafEntry{leaf.key, leaf.value};
                    ++c->total;
                    return true;
                },
                &sctx);
            flushRun(&sctx);
            merged = sctx.total;
            runGraftNs = sctx.graftNs;
        }
        if (st.newLeaves != 0) {
            anchorRoot->exactCount.fetch_add(
                static_cast<std::uint16_t>(st.newLeaves),
                std::memory_order_relaxed);
        }
        const std::uint64_t anchorMergeNs = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - walkT0).count());
        dbgGraftNs_.fetch_add(anchorMergeNs, std::memory_order_relaxed);
        dbgRunGraftNs_.fetch_add(runGraftNs, std::memory_order_relaxed);
        dbgRunRuns_.fetch_add(st.runs, std::memory_order_relaxed);
        dbgRunBuiltNodes_.fetch_add(st.builtNodes, std::memory_order_relaxed);
        dbgRunGraftedKeys_.fetch_add(st.graftedKeys, std::memory_order_relaxed);
        dbgRunFallbackKeys_.fetch_add(st.fallbackKeys, std::memory_order_relaxed);
    } else {
        struct VisitCtx {
            ARTPOOL_OLC::Tree *tree;
            std::uint64_t *count;
        } ctx{&tree_, &merged};
        walkShadowLeaves(
            ARTPOOL_OLC::InlineChildSlot::encodeInternal(
                const_cast<ARTPOOL_OLC::N *>(shadowAnchor)),
            replicaDelta,
            [](const ARTPOOL_OLC::InlineLeaf &leaf, void *opaque) {
                auto *c = static_cast<VisitCtx *>(opaque);
                c->tree->insertActive(leaf.key, leaf.value);
                ++(*c->count);
                return true;
            },
            &ctx);
    }
    const std::uint64_t lk = ARTPOOL_OLC::gMergeBreakdown.lockedOps.load(std::memory_order_relaxed) - l0;
    const std::uint64_t nn = ARTPOOL_OLC::gMergeBreakdown.newNodes.load(std::memory_order_relaxed) - n0;
    const std::uint64_t sp = ARTPOOL_OLC::gMergeBreakdown.splitTransitions.load(std::memory_order_relaxed) - s0;
        dbgMbdLocked_.fetch_add(lk, std::memory_order_relaxed);
        dbgMbdNew_.fetch_add(nn, std::memory_order_relaxed);
        dbgMbdSplit_.fetch_add(sp, std::memory_order_relaxed);
        dbgMbdCas_.fetch_add(ARTPOOL_OLC::gMergeBreakdown.lockSlotCas.load(std::memory_order_relaxed) - c0, std::memory_order_relaxed);
        dbgMbdUpg_.fetch_add(ARTPOOL_OLC::gMergeBreakdown.lockUpgrade.load(std::memory_order_relaxed) - u0, std::memory_order_relaxed);
        dbgMbdExc_.fetch_add(ARTPOOL_OLC::gMergeBreakdown.lockExactCount.load(std::memory_order_relaxed) - e0, std::memory_order_relaxed);
        dbgMbdN4_.fetch_add(ARTPOOL_OLC::gMergeBreakdown.nodesN4.load(std::memory_order_relaxed) - g40, std::memory_order_relaxed);
        dbgMbdN16_.fetch_add(ARTPOOL_OLC::gMergeBreakdown.nodesN16.load(std::memory_order_relaxed) - g160, std::memory_order_relaxed);
        dbgMbdN48_.fetch_add(ARTPOOL_OLC::gMergeBreakdown.nodesN48.load(std::memory_order_relaxed) - g480, std::memory_order_relaxed);
    return merged;
}

InstallCounters BaseLane::install(const InstallTask& task, std::uint32_t worker) {
    // ---- Phase 1: validation. No tree mutation may happen before every
    // check below has passed (the publication phase starts at merge()).
    if (task.batch == nullptr) {
        throw std::invalid_argument("InstallTask carries no FlushBatch handle");
    }
    const std::span<const Stable> stables = task.batch->stables();
    if (task.stable_index >= stables.size()) {
        throw std::invalid_argument("InstallTask stable_index is outside the batch");
    }
    const Stable& stable = stables[task.stable_index];
    if (task.generation != stable.generation ||
        task.generation != task.batch->generation()) {
        throw std::invalid_argument("InstallTask generation disagrees with the batch");
    }
    if (task.shard != stable.shard) {
        throw std::invalid_argument("InstallTask shard disagrees with the Stable");
    }
    if (task.shard != shard_) {
        throw std::invalid_argument("InstallTask targets a shard this lane does not own");
    }
    if (task.cooperative_node != cooperativeNode_) {
        throw std::invalid_argument(
            "InstallTask targets a different cooperative node");
    }
    if (!(task.anchor == stable.anchor)) {
        throw std::invalid_argument("InstallTask anchor disagrees with the Stable");
    }
    try {
        // Catalog membership IS ShardMap::route ownership of the anchor.
        (void)catalog_.find(task.anchor);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument("InstallTask anchor is outside this lane's catalog");
    }
    // Validate every segment before publication. The visitor presents a
    // legacy contiguous stable as one segment and a production chain as
    // multiple immutable spans, preserving global ordering across boundaries.
    // The production (shadow + ordered-run) collect emits a globally sorted,
    // duplicate-free stream per anchor, so the probe below never fails there.
    // The flat primitive collect is append-only and emits leaves in slot
    // order: racing same-key appends can surface as out-of-order duplicates,
    // possibly across segment boundaries. Probe order with a read-only pass;
    // only on violation pay for a full copy + stable sort + keep-last dedup
    // (the latest emitted copy is authoritative, matching the reader rule).
    SegmentOrderCheck orderCheck;
    std::span<const MaterializedEntry> contiguousEntries;
    if (stable.segmentHead == Stable::kInvalidSegment) {
        contiguousEntries = task.batch->materialized(stable);
        (void)checkMaterializedOrder(contiguousEntries, &orderCheck);
    } else {
        task.batch->visitMaterializedSegments(stable, &checkMaterializedOrder,
                                              &orderCheck);
    }
    const bool ordered = orderCheck.ordered;
    std::vector<MaterializedEntry> repairedEntries;
    if (!ordered) {
        repairedEntries.reserve(stable.entryCount);
        if (stable.segmentHead == Stable::kInvalidSegment) {
            repairedEntries.insert(repairedEntries.end(), contiguousEntries.begin(),
                                   contiguousEntries.end());
        } else {
            task.batch->visitMaterializedSegments(stable, &gatherMaterializedSegment,
                                                  &repairedEntries);
        }
        std::stable_sort(repairedEntries.begin(), repairedEntries.end(),
                         [](const MaterializedEntry& a, const MaterializedEntry& b) {
                             return a.key < b.key;
                         });
        std::size_t kept = 0;
        for (std::size_t i = 0; i < repairedEntries.size();) {
            std::size_t j = i + 1;
            while (j < repairedEntries.size() &&
                   repairedEntries[j].key == repairedEntries[i].key) ++j;
            repairedEntries[kept++] = repairedEntries[j - 1];
            i = j;
        }
        repairedEntries.resize(kept);
        contiguousEntries = repairedEntries;
    }
    SegmentValidation validation{task.anchor};
    if (stable.segmentHead == Stable::kInvalidSegment || !ordered) {
        if (!validateMaterializedSegment(contiguousEntries, &validation)) {
            throw std::logic_error("contiguous stable validation stopped");
        }
    } else {
        task.batch->visitMaterializedSegments(stable, &validateMaterializedSegment,
                                              &validation);
    }
    const std::size_t expectedEntries =
        ordered ? stable.entryCount : contiguousEntries.size();
    if (validation.entries != expectedEntries) {
        throw std::logic_error("Stable segment chain entry count mismatch");
    }

    if (worker >= workerCount_) {
        throw std::out_of_range("BaseLane CN worker index is out of range");
    }

    // ---- Phase 2: publication through the verified production B1 merge.
    // Base leaves store only the inline {key, value} pair.
    if (!allocator_.isBoundWorker(worker)) {
        // First install on this thread (or the thread's binding is stale):
        // drop the stale hint and bind this lane's only worker slice, exactly
        // like CacheTable's lazy rebind.
        NodeAllocator::unbindCurrent();
        allocator_.bindWorkerPersistent(worker);
    }

    InstallCounters counters;
    counters.input_entries = validation.entries;
    counters.nodes_visited = 3 * counters.input_entries;
    InstallAllocationWindow allocationWindow(*this, counters);
    if (stable.segmentHead == Stable::kInvalidSegment || !ordered) {
        tree_.merge(contiguousEntries);
    } else {
        SegmentMerge merge{&tree_};
        task.batch->visitMaterializedSegments(stable, &mergeMaterializedSegment, &merge);
    }
    return counters;
}

std::size_t BaseLane::collectLeaves(MaterializedEntry out[],
                                    std::size_t capacity) const {
    return tree_.collectLeaves(out, capacity);
}

std::optional<std::uint64_t> BaseLane::lookup(std::uint64_t key) const {
    if (key > static_cast<std::uint64_t>(INT64_MAX)) {
        throw std::invalid_argument("lookup key is outside the key domain");
    }
    if (shardMap_->route(key).shard != shard_) {
        throw std::invalid_argument("lookup key routes to a different shard");
    }
    return lookupRouted(key);
}

bool BaseLane::lookupValueStep(ARTPOOL_OLC::LookupStepper& stepper) const noexcept {
    return tree_.lookupValueStep(stepper);
}

std::optional<std::uint64_t> BaseLane::lookupRouted(std::uint64_t key) const {
    return tree_.lookupValue(key);
}


}  // namespace chat
