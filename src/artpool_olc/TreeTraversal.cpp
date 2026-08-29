// Production traversal: direct-node table initialization, the two-level N256
// balanced prebuild (full-domain and per-high-byte overloads, also publishing
// the third-level anchors into the table), the capacity-aware in-order leaf
// collections, and the Task 7C-1 anchor accessors. All walks read {key, value}
// from the inline leaf slots.

#include <new>
#include <stdexcept>
#include <array>
#include <cstdlib>

#include "artpool_olc/N.h"
#include "artpool_olc/Tree.h"

namespace ARTPOOL_OLC {

    namespace {

    void initializeDirectNodeSlots(std::atomic<N *> *nodes,
                                   std::size_t count) noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            new (&nodes[i]) std::atomic<N *>(nullptr);
        }
    }

    // The frozen-generation serializer already holds a lease that excludes
    // mutation and reclamation. Walk the concrete node arrays directly in
    // that case: the generic getChildren() path is an OLC snapshot helper
    // and materializes a 256-element tuple array for every internal node.
    //
    // K is the software-prefetch distance (in child slots) applied to the
    // internal-node loops: the walk is otherwise a serial LLC-miss chain over
    // a cold tree, so each node's memory is requested K visits ahead. Leaves
    // need no prefetch (their {key,value} is inline in the parent slot).
    template <typename LeafEmitter, int K>
    inline void prefetchFrozenChild(const InlineChildSlot& slot) noexcept {
        if constexpr (K > 0) {
            if (slot.kind() == SlotKind::Internal) {
                __builtin_prefetch(slot.decodeInternal(), 0, 1);
            }
        }
    }

    template <typename LeafEmitter, int K>
    bool walkFrozenSlot(const InlineChildSlot& slot, LeafEmitter& emit) {
        switch (slot.kind()) {
            case SlotKind::Null:
            case SlotKind::Malformed:
                return true;
            case SlotKind::InlineLeaf:
                return emit(slot.decodeInlineLeaf());
            case SlotKind::Internal:
                break;
        }

        const N* node = static_cast<const N*>(slot.decodeInternal());
        switch (node->getType()) {
            case NTypes::N4: {
                const auto* n = static_cast<const N4*>(node);
                const unsigned count = n->getCount();
                std::array<unsigned, 4> order{};
                for (unsigned i = 0; i < count; ++i) order[i] = i;
                for (unsigned i = 1; i < count; ++i) {
                    const unsigned value = order[i];
                    unsigned j = i;
                    while (j != 0 && n->keys[order[j - 1]] > n->keys[value]) {
                        order[j] = order[j - 1];
                        --j;
                    }
                    order[j] = value;
                }
                for (unsigned i = 0; i < count; ++i) {
                    if (i + 1 < count) {
                        prefetchFrozenChild<LeafEmitter, K>(n->children[order[i + 1]]);
                    }
                    if (!walkFrozenSlot<LeafEmitter, K>(n->children[order[i]], emit))
                        return false;
                }
                return true;
            }
            case NTypes::N16: {
                const auto* n = static_cast<const N16*>(node);
                const unsigned count = n->getCount();
                std::array<unsigned, 16> order{};
                for (unsigned i = 0; i < count; ++i) order[i] = i;
                for (unsigned i = 1; i < count; ++i) {
                    const unsigned value = order[i];
                    const uint8_t key = N16::flipSign(n->keys[value]);
                    unsigned j = i;
                    while (j != 0 &&
                           N16::flipSign(n->keys[order[j - 1]]) > key) {
                        order[j] = order[j - 1];
                        --j;
                    }
                    order[j] = value;
                }
                for (unsigned i = 0; i < count; ++i) {
                    if (i + 1 < count) {
                        prefetchFrozenChild<LeafEmitter, K>(n->children[order[i + 1]]);
                    }
                    if (!walkFrozenSlot<LeafEmitter, K>(n->children[order[i]], emit))
                        return false;
                }
                return true;
            }
            case NTypes::N48: {
                const auto* n = static_cast<const N48*>(node);
                for (unsigned key = 0; key < 256; ++key) {
                    if constexpr (K > 0) {
                        if (key + K < 256) {
                            const uint8_t aheadPos = n->childIndex[key + K];
                            if (aheadPos != N48::emptyMarker) {
                                prefetchFrozenChild<LeafEmitter, K>(
                                    n->children[aheadPos]);
                            }
                        }
                    }
                    const uint8_t position = n->childIndex[key];
                    if (position == N48::emptyMarker) continue;
                    if (!walkFrozenSlot<LeafEmitter, K>(n->children[position], emit))
                        return false;
                }
                return true;
            }
            case NTypes::N256: {
                const auto* n = static_cast<const N256*>(node);
                for (unsigned key = 0; key < 256; ++key) {
                    if constexpr (K > 0) {
                        if (key + K < 256) {
                            prefetchFrozenChild<LeafEmitter, K>(n->children[key + K]);
                        }
                    }
                    if (!walkFrozenSlot<LeafEmitter, K>(n->children[key], emit))
                        return false;
                }
                return true;
            }
        }
        return true;
    }

#if CHAT_ARTPOOL_TESTING
    bool verifyNoMutationLocksInSlot(const InlineChildSlot& slot) noexcept {
        if (slot.kind() != SlotKind::Internal) return true;
        const N* node = static_cast<const N*>(slot.decodeInternal());
        if (node->mutationLockedForTesting() || node->mutationObsoleteForTesting()) {
            return false;
        }
        switch (node->getType()) {
            case NTypes::N4: {
                const auto* n = static_cast<const N4*>(node);
                for (unsigned i = 0; i < n->getCount(); ++i) {
                    if (!verifyNoMutationLocksInSlot(n->children[i])) return false;
                }
                return true;
            }
            case NTypes::N16: {
                const auto* n = static_cast<const N16*>(node);
                for (unsigned i = 0; i < n->getCount(); ++i) {
                    if (!verifyNoMutationLocksInSlot(n->children[i])) return false;
                }
                return true;
            }
            case NTypes::N48: {
                const auto* n = static_cast<const N48*>(node);
                for (unsigned i = 0; i < n->getCount(); ++i) {
                    if (!verifyNoMutationLocksInSlot(n->children[i])) return false;
                }
                return true;
            }
            case NTypes::N256: {
                const auto* n = static_cast<const N256*>(node);
                for (unsigned key = 0; key < 256; ++key) {
                    if (!verifyNoMutationLocksInSlot(n->children[key])) return false;
                }
                return true;
            }
        }
        return false;
    }
#endif

    }  // namespace

#if CHAT_ARTPOOL_TESTING
    bool Tree::verifyNoMutationLocks() const noexcept {
        return verifyNoMutationLocksInSlot(
            InlineChildSlot::encodeInternal(root_));
    }

    void Tree::setRootMutationLockForTesting(bool locked) noexcept {
        root_->setMutationLockForTesting(locked);
    }
#endif

    void Tree::initDirectNodes()
    {
        if (callbacks_.allocateOwned == nullptr) {
            throw std::logic_error(
                "initDirectNodes() requires TreeCallbacks owned storage callbacks");
        }
        auto *replacement = static_cast<std::atomic<N *> *>(
            callbacks_.allocateOwned(callbacks_.context, directNodeBytes,
                                     alignof(std::atomic<N *>)));
        if (replacement == nullptr) {
            throw std::bad_alloc();
        }
        initializeDirectNodeSlots(replacement, directNodeCount);

        std::atomic<N *> *previous = directNodes_;
        const DirectNodesOwnership previousOwnership = directNodesOwnership_;
        directNodes_ = replacement;
        directNodesOwnership_ = DirectNodesOwnership::CallbackOwned;
        releaseDirectNodes(previous, previousOwnership);
    }

    void Tree::buildBalancedTree()
    {
        if (directNodes_ == nullptr) {
            throw std::logic_error("initDirectNodes must precede buildBalancedTree");
        }
        // Requires global quiescence (no concurrent lookup/insert/remove).
        // The prebuild covers the non-negative first-byte half (the rtree
        // contract) and publishes every third-level node into the
        // direct-node table.
        for(uint8_t i = 0; i < 128; i++) {
            N* secondLevel = new(allocateNode(sizeof(N256), alignof(N256))) N256(nullptr, 0);
            N::change(root_, i, InlineChildSlot::encodeInternal(secondLevel));

            for(uint16_t j = 0; j < 256; j++) {
                N* thirdLevel = new(allocateNode(sizeof(N256), alignof(N256))) N256(nullptr, 0);
                N::change(secondLevel, j, InlineChildSlot::encodeInternal(thirdLevel));
                directNodes_[i*256 + j].store(thirdLevel, std::memory_order_release);
            }
        }
    }

    void Tree::buildBalancedTree(std::uint64_t highByte)
    {
        if (directNodes_ == nullptr) {
            throw std::logic_error("initDirectNodes must precede buildBalancedTree");
        }
        if (highByte >= 128) {
            throw std::out_of_range("balanced-tree high byte must be below 128");
        }
        N* secondLevel = new(allocateNode(sizeof(N256), alignof(N256))) N256(nullptr, 0);
        N::change(root_, static_cast<uint8_t>(highByte),
                  InlineChildSlot::encodeInternal(secondLevel));
        for(uint16_t j = 0; j < 256; j++) {
            N* thirdLevel = new(allocateNode(sizeof(N256), alignof(N256))) N256(nullptr, 0);
            N::change(secondLevel, j, InlineChildSlot::encodeInternal(thirdLevel));
            directNodes_[highByte * 256 + j].store(thirdLevel, std::memory_order_release);
        }
    }

#ifdef CHAT_ARTPOOL_TESTING
    N *Tree::directNodeForTesting(std::uint16_t slot) const noexcept {
        return directNodes_ == nullptr
            ? nullptr
            : directNodes_[slot].load(std::memory_order_acquire);
    }

    void Tree::setDirectNodeForTesting(std::uint16_t slot, N *node) noexcept {
        if (directNodes_ != nullptr) {
            directNodes_[slot].store(node, std::memory_order_release);
        }
    }
#endif

    namespace {
        // Child-key-order DFS (Task 7C-1) carrying slots. getChildren performs
        // its own optimistic read + version validation per node, so every
        // slot consumed here is a validated snapshot. A false return from
        // `visitLeaf` aborts the walk early.
        template <typename LeafVisitor>
        bool walkLeavesInKeyOrder(const InlineChildSlot &slot, LeafVisitor &visitLeaf) {
            if (slot.kind() == SlotKind::InlineLeaf) {
                return visitLeaf(slot.decodeInlineLeaf());
            }
            if (slot.kind() != SlotKind::Internal) {
                return true;  // null slot: nothing below
            }
            const N *node = static_cast<const N *>(slot.decodeInternal());
            std::tuple<uint8_t, InlineChildSlot> children[256];
            uint32_t childrenCount = 0;
            N::getChildren(node, 0, 255, children, childrenCount);
            for (uint32_t i = 0; i < childrenCount; ++i) {
                if (!walkLeavesInKeyOrder(std::get<1>(children[i]), visitLeaf)) {
                    return false;
                }
            }
            return true;
        }
    }  // namespace

    std::size_t Tree::collectLeaves(LeafEntry out[], std::size_t capacity) const {
        if (out == nullptr || capacity == 0) {
            return 0;
        }
        std::size_t count = 0;
        auto emit = [&out, capacity, &count](const InlineLeaf &leaf) {
            if (count == capacity) {
                return false;
            }
            out[count++] = LeafEntry{leaf.key, leaf.value};
            return true;
        };
        walkLeavesInKeyOrder(InlineChildSlot::encodeInternal(root_), emit);
        return count;
    }

namespace {
// Skeleton-less anchor resolution (ablation from-zero active): with no
// direct-node table, resolve a two-byte anchor by a directed descent from
// the root. Trie invariant: the subtree hanging at path (high, second)
// contains exactly the anchor's keys. Shapes:
//   * null slot: empty anchor;
//   * inline leaf under the root: content iff the leaf key's second byte
//     matches (it is the band's only key either way);
//   * internal node with a compressed prefix: if the first prefix byte
//     differs from `second`, every key below shares a different second
//     byte and the anchor is empty; if it matches, the whole subtree is
//     inside the anchor and nothing else exists outside it (any other
//     (high, second) key would have split the node higher);
//   * internal node with an empty prefix: descend one more byte.
ARTPOOL_OLC::NodeHandle resolveAnchorOrganic(
    const ARTPOOL_OLC::N *root, ARTPOOL_OLC::TwoBytePrefix prefix) noexcept {
    using namespace ARTPOOL_OLC;
    if (root == nullptr || prefix.high >= 128 ||
        root->getType() != NTypes::N256 || root->getPrefixLength() != 0) {
        return NodeHandle(nullptr);
    }
    InlineChildSlot slot =
        loadSlotRelaxed(static_cast<const N256 *>(root)->children[prefix.high]);
    if (slot.kind() == SlotKind::Null) {
        return NodeHandle(nullptr);
    }
    if (slot.kind() == SlotKind::InlineLeaf) {
        const InlineLeaf leaf = slot.decodeInlineLeaf();
        return static_cast<std::uint8_t>(leaf.key >> 48) == prefix.second
                   ? NodeHandle::fromSlot(slot)
                   : NodeHandle(nullptr);
    }
    const N *node = static_cast<const N *>(slot.decodeInternal());
    if (node->getPrefixLength() > 0) {
        return node->getPrefix()[0] == prefix.second
                   ? NodeHandle::fromSlot(slot)
                   : NodeHandle(nullptr);
    }
    InlineChildSlot child = N::getChildSlot(prefix.second, node);
    if (child.kind() == SlotKind::Null) {
        return NodeHandle(nullptr);
    }
    return NodeHandle::fromSlot(child);
}
}  // namespace

    NodeHandle Tree::subtreeForPrefix(TwoBytePrefix prefix) const noexcept {
        if (flatAnchorBase_ != nullptr) {
            // Pool skeleton (one-byte invariant layer): resolve the
            // two-byte prefix against L1[high].children[second]; the slot
            // may be null / inline leaf / internal, all valid handles.
            if (prefix.high >= 128) {
                return NodeHandle(nullptr);
            }
            const N256 *branch = flatAnchorBase_ + prefix.high;
            return NodeHandle::fromSlot(
                loadSlotRelaxed(branch->children[prefix.second]));
        }
        if (directNodes_ == nullptr) {
            // No direct-node table: skeleton-less (ablation from-zero)
            // organic tree - resolve the anchor by descent.
            return resolveAnchorOrganic(root_, prefix);
        }
        if (prefix.high >= 128) {
            // A high byte outside the table: every anchor is empty. Report
            // an empty handle instead of asserting to keep the API noexcept.
            return NodeHandle(nullptr);
        }
        const std::size_t slot =
            static_cast<std::size_t>(prefix.high) * 256 + prefix.second;
        return NodeHandle(directNodes_[slot].load(std::memory_order_acquire));
    }

    std::size_t Tree::countLeaves(NodeHandle handle) const noexcept {
        const InlineChildSlot slot = handle.slot();
        if (slot.kind() == SlotKind::Null) {
            return 0;
        }
        // O(1) empty-node shortcut: an internal node whose exact child count
        // is zero (N256 keeps a 16-bit exactCount, Task 6B-3) contributes zero
        // leaves. The two-pass serialization pipeline calls countLeaves for
        // every owned two-byte anchor, most of which are prebuilt-but-empty
        // N256 nodes; without this shortcut each empty anchor costs a full
        // 256-slot children scan. Semantics are unchanged: the walk below
        // would emit nothing for such a node.
        if (slot.kind() == SlotKind::Internal) {
            const N *subtreeRoot =
                static_cast<const N *>(slot.decodeInternal());
            if (subtreeRoot->getCount() == 0) {
                return 0;
            }
        }
        std::size_t count = 0;
        auto countLeaf = [&count](const InlineLeaf &) {
            ++count;
            return true;
        };
        walkLeavesInKeyOrder(slot, countLeaf);
        return count;
    }

    CollectResult Tree::collectLeaves(NodeHandle handle,
                                      std::span<LeafEntry> output) const {
        CollectResult result;
        const InlineChildSlot slot = handle.slot();
        if (slot.kind() == SlotKind::Null) {
            return result;
        }
        auto emit = [&result, output](const InlineLeaf &leaf) {
            if (result.count == output.size()) {
                result.overflow = true;
                return false;
            }
            output[result.count++] = LeafEntry{leaf.key, leaf.value};
            return true;
        };
        walkLeavesInKeyOrder(slot, emit);
        return result;
    }

    bool Tree::visitLeaves(NodeHandle handle, LeafVisitor visitor,
                           void *context) const {
        if (visitor == nullptr) {
            return false;
        }
        const InlineChildSlot slot = handle.slot();
        // Match countLeaves()'s O(1) empty-anchor shortcut. Replacement and
        // Base trees prebuild many empty N256 anchors; walking their 256-slot
        // children arrays would dominate a callback-based one-pass collector.
        if (slot.kind() == SlotKind::Internal) {
            const N* subtreeRoot = static_cast<const N*>(slot.decodeInternal());
            if (subtreeRoot->getCount() == 0) return true;
        }
        auto emit = [visitor, context](const InlineLeaf &leaf) {
            const LeafEntry entry{leaf.key, leaf.value};
            return visitor(entry, context);
        };
        return walkLeavesInKeyOrder(slot, emit);
    }

    bool Tree::collectLeavesIntoSegments(NodeHandle handle,
                                         LeafSegmentProvider provider,
                                         LeafSegmentCommit commit,
                                         void *context) const {
        if (provider == nullptr || commit == nullptr) {
            return false;
        }
        const InlineChildSlot slot = handle.slot();
        if (slot.kind() == SlotKind::Null) {
            return true;
        }
        if (slot.kind() == SlotKind::Internal) {
            const N *subtreeRoot =
                static_cast<const N *>(slot.decodeInternal());
            if (subtreeRoot->getCount() == 0) {
                return true;
            }
        }

        std::span<LeafEntry> output;
        std::size_t initialized = 0;
        if (!provider(1, output, context) || output.empty()) {
            return false;
        }
        auto emit = [&](const InlineLeaf &leaf) {
            if (initialized == output.size()) {
                commit(output, initialized, context);
                output = {};
                initialized = 0;
                if (!provider(1, output, context) || output.empty()) {
                    return false;
                }
            }
            output[initialized++] = LeafEntry{leaf.key, leaf.value};
            return true;
        };
        const bool completed = walkLeavesInKeyOrder(slot, emit);
        if (initialized != 0) {
            commit(output, initialized, context);
        }
        return completed;
    }

    bool Tree::collectFrozenLeavesIntoSegments(NodeHandle handle,
                                               LeafSegmentProvider provider,
                                               LeafSegmentCommit commit,
                                               void* context) const {
        if (provider == nullptr || commit == nullptr) return false;
        const InlineChildSlot slot = handle.slot();
        if (slot.kind() == SlotKind::Null) return true;
        if (slot.kind() == SlotKind::Internal &&
            static_cast<const N*>(slot.decodeInternal())->getType() == NTypes::N256 &&
            static_cast<const N256*>(slot.decodeInternal())->getCountN256() == 0) {
            return true;
        }

        std::span<LeafEntry> output;
        std::size_t initialized = 0;
        if (!provider(1, output, context) || output.empty()) return false;
        auto emit = [&](const InlineLeaf& leaf) {
            if (initialized == output.size()) {
                commit(output, initialized, context);
                output = {};
                initialized = 0;
                if (!provider(1, output, context) || output.empty()) return false;
            }
            output[initialized++] = LeafEntry{leaf.key, leaf.value};
            return true;
        };
        // K=4 won the prefetch-distance sweep (median serialize 48.5 ms vs
        // 54.9 ms for K=0 on the same corpus; K=8 regressed). Fixed in code.
        const bool completed = walkFrozenSlot<decltype(emit), 4>(slot, emit);
        if (initialized != 0) commit(output, initialized, context);
        return completed;
    }

}  // namespace ARTPOOL_OLC
