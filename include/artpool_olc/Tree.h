// Production ART/ARTPOOL public Tree API over the 16-byte inline child-slot
// representation (include/artpool_olc/InlineChildSlot.h).
//
// Keys are std::uint64_t values below 2^63 (bit63 of the slot's first word
// is the inline-leaf tag); values are complete std::uint64_t payloads. Every
// child slot owns its {key, value} pair inline, so no tree operation ever
// resolves a key or value from caller payload or any other external source.
// The arena-owned implementation reclaims nodes only after global
// quiescence, so the CRUD API carries no epoch/ThreadInfo parameter.

#ifndef ARTPOOL_OPTIMISTICLOCK_COUPLING_N_H
#define ARTPOOL_OPTIMISTICLOCK_COUPLING_N_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "artpool_olc/N.h"

namespace ARTPOOL_OLC {

    // Defined in src/artpool_olc/TreeInternal.h; only the library translation
    // units see the fixed 8-byte key view.
    struct Key8;

    // Context-bound callbacks let independent trees coexist in one process
    // without process-wide trampoline state. The callback surface carries
    // only the arena allocator plus the optional owned-storage pair used by
    // the direct-node table (both or neither). There is deliberately no key
    // callback: slots own their keys. The allocator must honor the requested
    // alignment (64 for node types) and its storage must outlive the Tree;
    // nodes are reclaimed in bulk with the arena after global quiescence.
    // Owned storage is released through deallocateOwned when the Tree is
    // destroyed or the table is reinitialized.
    struct TreeCallbacks {
        void *context = nullptr;
        void *(*allocate)(void *context, std::size_t size,
                          std::size_t alignment) = nullptr;
        void *(*allocateOwned)(void *context, std::size_t size,
                               std::size_t alignment) = nullptr;
        void (*deallocateOwned)(void *context, void *address, std::size_t size,
                                std::size_t alignment) = nullptr;
        // When set (Base lanes only), fresh internal nodes whose
        // distinguishing byte is at level 3 (the level below a two-byte
        // anchor) are constructed directly as N16, skipping the N4 stage
        // and its leaked grow corpse. Sparse trees (WN tables) keep N4.
        bool startLevel3AsN16 = false;
    };

    // One inline leaf in key order, as materialized in a child slot. This is
    // the single record consumed by merge and produced by collectLeaves. The
    // key stays below 2^63 (bit63 of the slot's first word is the leaf tag);
    // the value is a complete 64-bit payload, stored and returned verbatim.
    struct LeafEntry {
        std::uint64_t key;
        Value value;
    };

    // Lightweight handle to a subtree root for the traversal API (Task 6B-4).
    // The wrapped slot may denote an inline leaf; callers must not
    // dereference an internal pointer directly.
    class NodeHandle {
    public:
        explicit NodeHandle(const N *node)
            : slot_(node == nullptr
                        ? InlineChildSlot::null()
                        : InlineChildSlot::encodeInternal(node)) {}
        static NodeHandle fromSlot(InlineChildSlot slot) noexcept {
            return NodeHandle(slot);
        }
        // The internal node pointer for an internal handle; nullptr for a
        // null or leaf handle.
        const N *get() const noexcept {
            return slot_.kind() == SlotKind::Internal
                       ? static_cast<const N *>(slot_.decodeInternal())
                       : nullptr;
        }
        InlineChildSlot slot() const noexcept { return slot_; }
    private:
        explicit NodeHandle(InlineChildSlot slot) : slot_(slot) {}
        InlineChildSlot slot_;
    };

    // Result of a capacity-aware leaf collection: `count` entries were
    // written to the output span; `overflow` reports that the subtree held
    // more leaves than the output capacity (output then holds a strict
    // prefix).
    struct CollectResult {
        std::size_t count = 0;
        bool overflow = false;
    };

    // Allocation-free in-order traversal hook. The callback receives each
    // materialized leaf exactly once and returns true to continue or false to
    // stop early. `context` is owned by the caller and passed through
    // unchanged.
    using LeafVisitor = bool (*)(const LeafEntry &, void *context);

    // Segment-oriented collection. The provider is called once per output
    // segment (never once per leaf) and returns writable storage. The commit
    // hook receives the number of initialized entries before the next segment
    // is requested, or when the traversal completes.
    using LeafSegmentProvider = bool (*)(std::size_t minimumCapacity,
                                        std::span<LeafEntry> &output,
                                        void *context);
    using LeafSegmentCommit = void (*)(std::span<LeafEntry> output,
                                      std::size_t initialized,
                                      void *context);

    // Task 7C-1: typed selector for the two-byte anchor subtrees published by
    // buildBalancedTree(). `high` is the first key byte, `second` the second.
    struct TwoBytePrefix {
        std::uint8_t high = 0;
        std::uint8_t second = 0;
    };

    // Resumable single-key lookup for batch serving: each lookupValueStep()
    // call performs exactly one descent stage (one dependent memory action),
    // so a caller can interleave several keys' descents and hide memory
    // latency. Semantics are identical to lookupValue(); the stepper carries
    // no Key8 because Tree.h only forward-declares it — the implementation
    // rebuilds the 8-byte key view from `key` at every stage.
    struct LookupStepper {
        enum Stage : std::uint8_t {
            kStart,    // selectLookupStart (direct-node table or root)
            kPrefix,   // checkPrefix + child slot read + version validation
            kDescend,  // child readLock + parent readUnlock
            kDone,
        };
        Stage stage = kStart;
        const N *node = nullptr;
        const N *parentNode = nullptr;
        std::uint64_t version = 0;
        std::uint32_t level = 0;
        bool optimisticPrefixMatch = false;
        int restartCount = 0;
        std::uint64_t key = 0;
        // Key8 computed once at begin() (Tree.h only forward-declares Key8;
        // the implementation memcpy()s these 8 bytes into a real Key8 per
        // stage instead of recomputing fromInt every stage).
        alignas(8) std::uint8_t keyStorage[8] = {};
        std::optional<Value> result;

        void begin(std::uint64_t lookupKey) noexcept {
            stage = kStart;
            node = nullptr;
            parentNode = nullptr;
            version = 0;
            level = 0;
            optimisticPrefixMatch = false;
            restartCount = 0;
            key = lookupKey;
            result.reset();
        }

        bool done() const noexcept { return stage == kDone; }
    };

    class Tree {
    public:
        // Storage returned by the allocator must outlive every Tree access.
        // Tree does not own or individually destroy arena nodes; their arena
        // may be reclaimed in bulk only after global quiescence and after
        // Tree no longer accesses it. initDirectNodes/buildBalancedTree and
        // destruction likewise require global quiescence: no concurrent
        // lookup/insert/remove may overlap them.

        // Throws std::invalid_argument when callbacks.allocate is null or
        // only one of the owned-storage callbacks is supplied.
        explicit Tree(TreeCallbacks callbacks);
        ~Tree();

        Tree(const Tree &) = delete;
        Tree &operator=(const Tree &) = delete;

        // Read-only root access for tests and traversal entry points.
        const N *rootNode() const { return root_; }
        NodeHandle rootHandle() const { return NodeHandle(root_); }

        // Contract: key < 2^63 (bit63 of the slot's first word is the leaf
        // tag); value is any complete std::uint64_t, including zero and
        // bit63-set patterns. Inserting an existing key upserts its value.
        // Both words are written directly into the child slot; no per-entry
        // allocation happens.
        void insert(std::uint64_t key, Value value);

        // Active-generation minimal-lock insert (the "oflat" protocol):
        // lock-free whole-slot CAS publication on the prefix-free N256
        // skeleton tiers, optimistic fetch_add-claimed appends in interior
        // N4/N16 nodes and sentinel claims in N48, with node locks held
        // only for structural modifications (leaf split / grow / prefix
        // split). Requires the prebuilt two-byte skeleton contract (the
        // same anchors the direct-node table publishes) and the insert-only
        // active-generation regime: no removes, reclamation only after
        // global quiescence. Reads must go through lookupValue, which is
        // disciplined for in-flight appends.
        void insertActive(std::uint64_t key, Value value);
        // Out-of-line entry point used by the grow-path orphan re-inserts
        // (an always_inline function may not call itself recursively).
        __attribute__((noinline)) void insertActiveNoInline(std::uint64_t key,
                                                            Value value);

        // Authoritative presence-aware lookup. A matching leaf returns its
        // complete uint64_t value, including zero; a miss returns
        // std::nullopt.
#ifdef CHAT_ARTPOOL_TESTING
        // Testing-only structural audit: walks the whole tree sequentially
        // and returns the first leaf whose key bytes do not match the path
        // it is filed under (0 when every leaf is correctly placed).
        // Callers must run it quiesced (no concurrent mutations).
        std::uint64_t debugFindMisfiledLeaf(std::uint32_t &outLevel,
                                            std::uint8_t &outSlotByte,
                                            std::uint8_t &outExpectedByte) const;
        void debugPrintPath(std::uint64_t key) const;
#endif
        std::optional<Value> lookupValue(std::uint64_t key) const;
        // Batch-serving resumable variant of lookupValue(): performs exactly
        // one descent stage per call; done() reports completion with the
        // result lookupValue() would have produced.
        bool lookupValueStep(LookupStepper& stepper) const noexcept;
        // Compatibility adapter for callers that intentionally retain the
        // legacy zero-on-miss ambiguity. The traversal lives only in
        // lookupValue().
        Value lookup(std::uint64_t key) const;

        // Removes the entry only when both key and value match (otherwise a
        // no-op). Clears the slot; no per-entry release. After a successful
        // removal the direct-node slot for the key's two-byte prefix is
        // refreshed: when the prebuilt anchor collapsed out of the second
        // level the published slot is cleared, and a later insert under the
        // same prefix does NOT republish it (inserts never touch the table).
        void remove(std::uint64_t key, Value value);

        // Closed-interval [startKey, endKey] range scan emitting values in
        // key order. Returns the number of entries written, capped at
        // capacity.
        std::size_t range(std::uint64_t startKey, std::uint64_t endKey,
                          Value out[], std::size_t capacity) const;

        // Whole-tree leaf collection in key order. Returns the number of
        // entries written, capped at capacity.
        std::size_t collectLeaves(LeafEntry out[], std::size_t capacity) const;

        // Batch install of entries through the oflat/minimal-lock insert
        // path (E2-lite finding: the previous per-entry OLC insertImpl cost
        // ~10x more than insertActive on the same span). Matches the CN
        // BaseTable install contract: the input is the single merge contract
        // of ordered {key, value} pairs. Concurrent merges (and merges
        // concurrent with generic inserts) are safe through the minimal-lock
        // protocol.
        void merge(std::span<const LeafEntry> entries);

#ifdef CHAT_ARTPOOL_TESTING
        // Focused concurrency-test hooks; absent from production builds.
        N *directNodeForTesting(std::uint16_t slot) const noexcept;
        void setDirectNodeForTesting(std::uint16_t slot, N *node) noexcept;
#endif

        // Allocates the 32768-slot direct-node table from the owned-storage
        // callbacks. Must run before buildBalancedTree, under global
        // quiescence (no concurrent lookup/insert/remove). Throws
        // std::logic_error when the owned-storage callbacks are missing.
        void initDirectNodes();

        // Prebuilds the two-level N256 skeleton (first byte 0..127 covering
        // the non-negative key half, second byte 0..255) and publishes every
        // third-level node into the direct-node table, so lookups start at
        // the level-2 anchor. Requires initDirectNodes() first and global
        // quiescence (throws std::logic_error otherwise).
        void buildBalancedTree();

        // Per-high-byte overload (WN path): prebuilds the two-level skeleton
        // for one first byte and publishes its third-level anchors at
        // directNodes_[highByte * 256 + j]. Throws std::out_of_range when
        // highByte >= 128: the key domain is non-negative int64, so the
        // 32768-slot table covers first bytes 0..127 only.
        void buildBalancedTree(std::uint64_t highByte);

        // Task 7C-1: read-only access to the frozen two-byte anchor subtrees.
        // Preconditions: the direct-node table must be initialized
        // (initDirectNodes) and the tree must be globally quiescent (no
        // concurrent lookup/insert/remove); anchors exist only for the high
        // bytes covered by buildBalancedTree(). Returns an empty (nullptr)
        // handle when the table is uninitialized, the high byte is outside
        // the table, or the slot has no published anchor; the handle of an
        // empty anchor points at an empty N256 node.
        //
        // Remove caveat (pinned by the ART structural correctness gate):
        // Tree::remove collapses an
        // emptied prebuilt anchor out of the second level and clears the
        // published direct slot, and a later insert under the same prefix
        // does NOT republish that slot — the keys land in the generic
        // subtree and this accessor keeps reporting the anchor as empty.
        NodeHandle subtreeForPrefix(TwoBytePrefix prefix) const noexcept;

        // Task 7C-1: exact number of leaves below `node`, walking children in
        // the same key order as collectLeaves. A null handle counts 0 and a
        // handle denoting an inline leaf counts 1. When `node` stems from
        // subtreeForPrefix, the same preconditions apply.
        std::size_t countLeaves(NodeHandle node) const noexcept;

        // Task 6B-4: capacity-aware in-order leaf collection below `node`.
        // Fills `output` with up to output.size() leaf {key, value} entries
        // in key order and reports overflow instead of writing past the
        // span.
        CollectResult collectLeaves(NodeHandle node,
                                    std::span<LeafEntry> output) const;

        // Visit leaves below `node` once in the same key order as
        // collectLeaves(). The traversal allocates no output storage, so a
        // caller can append directly to a segment builder.
        bool visitLeaves(NodeHandle node, LeafVisitor visitor,
                         void *context = nullptr) const;

        // Structural sorted-run merge (M3): grafts a strictly ascending leaf
        // span into one anchor subtree using the single-writer protocol
        // (the anchor subtree must be writer-exclusive; concurrent readers
        // stay consistent through the node-version discipline). Builds
        // right-sized subtrees from sorted runs instead of paying the
        // split/grow cascade per key. Falls back to insertActive for the
        // N48/prefix-node cases.
        struct MergeRunStats {
            std::uint64_t runs = 0;
            std::uint64_t builtNodes = 0;
            std::uint64_t builtKeys = 0;
            std::uint64_t newLeaves = 0;
            std::uint64_t graftedKeys = 0;
            std::uint64_t fallbackKeys = 0;
            std::uint64_t growthTransitions = 0;
        };
        // Streaming variant: graft ONE run (same k[2] for all entries) into
        // the anchor child slot. newLeaves accumulates across calls; the
        // caller does the exactCount update once per anchor.
        void graftOneShadowRun(N256 *anchorRoot, std::uint8_t k2,
                               const LeafEntry *begin, const LeafEntry *end,
                               MergeRunStats &st);

        // Enumerates the subtree exactly once and writes directly into a
        // caller-owned chain of segments. Segment allocation/linking happens
        // inside the same DFS when the current segment fills; no traversal
        // cursor or temporary leaf collection is exposed to the caller.
        bool collectLeavesIntoSegments(NodeHandle node,
                                       LeafSegmentProvider provider,
                                       LeafSegmentCommit commit,
                                       void *context = nullptr) const;

        // Frozen-generation fast path. The caller must hold the generation
        // lease and guarantee that no writer, remove, or reclamation can
        // overlap this walk. It reads the published node layout directly,
        // avoiding per-node OLC snapshots and temporary child arrays.
        bool collectFrozenLeavesIntoSegments(NodeHandle node,
                                             LeafSegmentProvider provider,
                                             LeafSegmentCommit commit,
                                             void *context = nullptr) const;


#if CHAT_ARTPOOL_TESTING
        // Verify-only protocol hook. Production release paths never call this
        // walk; it is used to prove that frozen ART nodes carry no mutation
        // lock after CacheTable epoch quiescence.
        bool verifyNoMutationLocks() const noexcept;
        void setRootMutationLockForTesting(bool locked) noexcept;
#endif

    private:
        // Shared insertion state machine: the public insert path starts at
        // the root, while merge retains the rtree contract and starts below
        // the two N256 levels created by buildBalancedTree().
        enum class InsertStartMode : std::uint8_t {
            Root,
            PrebuiltTwoByteSkeleton
        };
        void insertImpl(std::uint64_t key, Value value,
                        InsertStartMode startMode);

        // Outlined cold blocks of insertActive (kept out-of-line so the hot
        // frontier/interior paths get clean register allocation; identical
        // semantics to the former inline blocks).
        enum class ActiveStep : std::uint8_t { Done, Restart, Descend };
        struct ActiveFrame {
            N *parentNode;
            std::uint64_t parentVersion;
            std::uint8_t parentKey;
            InlineChildSlot *parentSlot;
            N *nextNode;
            std::uint8_t nodeKey;
            std::uint32_t level;
        };
        __attribute__((noinline)) ActiveStep
        insertActiveN48(N *node, std::uint64_t key, Value value,
                        const Key8 &k, std::uint32_t level, ActiveFrame &fr);
        __attribute__((noinline)) ActiveStep
        insertActivePrefixedN256(N *node, std::uint64_t key, Value value,
                                 const Key8 &k, std::uint32_t level,
                                 ActiveFrame &fr);

        struct LookupStart {
            N *node;
            std::uint64_t version;
            std::uint32_t level;
            bool needRestart;
        };

        // Published two-byte anchor when the table is initialized (with
        // locked-retry and obsolete-repair handling), root fallback
        // otherwise.
        LookupStart selectLookupStart(const Key8 &k) const;

        // Re-walks the two skeleton levels and republishes (or clears) the
        // direct slot for the key's prefix.
        void refreshDirectNode(const Key8 &k);

        // Allocates a node from the arena callbacks; throws std::bad_alloc
        // when the arena returns null.
        void *allocateNode(std::size_t size, std::size_t alignment) const;

        enum class DirectNodesOwnership : std::uint8_t {
            None,
            CallbackOwned,
        };
        // 32768 slots cover every key in the non-negative domain: the first
        // key byte is at most 127, so (k[0] << 8) | k[1] is at most 32767.
        // Indexing sites guard on k[0] < 128 first, so out-of-domain keys
        // never reach this array.
        static constexpr std::size_t directNodeCount = 32768;
        static constexpr std::size_t directNodeBytes =
            directNodeCount * sizeof(std::atomic<N *>);
        void releaseDirectNodes(std::atomic<N *> *nodes,
                                DirectNodesOwnership ownership) noexcept;

        TreeCallbacks callbacks_;
        N *root_;
        bool rootBorrowed_ = false;
        // Flat anchor base borrowed from a SkeletonPool copy: anchors live
        // at flatAnchorBase_ + ((k0 << 8) | k1) * sizeof(N256), so anchor
        // resolution is pure arithmetic and skips the direct-table load.
        const N256 *flatAnchorBase_ = nullptr;
        // Atomic N* direct_nodes_[32768]. Storage comes from TreeCallbacks.
        std::atomic<N *> *directNodes_ = nullptr;
        DirectNodesOwnership directNodesOwnership_ = DirectNodesOwnership::None;

    public:
        // Adopts an externally owned prebuilt skeleton (SkeletonPool copy):
        // the root and the 32768-slot direct table are borrowed, never
        // freed by this Tree, and the previous heap root / owned table are
        // released. The adopted shape is the same two-byte prefix-free N256
        // directory buildBalancedTree would have produced, so all lock-free
        // frontier invariants carry over unchanged.
        void adoptSkeleton(N *root, std::atomic<N *> *table,
                           const N256 *flatAnchors);
        // Lets go of the borrowed skeleton without touching it (the pool
        // owns the nodes). After detach, the tree has no root and no direct
        // table; it must not be used for lookup/insert afterwards.
        void detachSkeleton() noexcept;
    };

}  // namespace ARTPOOL_OLC

#endif //ARTPOOL_OPTIMISTICLOCK_COUPLING_N_H
