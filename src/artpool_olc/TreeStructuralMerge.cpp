// Structural sorted-run merge (M3) for the shadow flush path.
//
// Contract (single-writer per anchor): the anchor subtree is mutated by
// exactly one merging consumer; concurrent readers (lookupDirect /
// lookupBaseRouted) keep their OLC consistency through the node-version
// discipline (version odd during a mutation batch, even+2 after) and the
// lock-free-tier publication discipline (the transient 16-byte slot pair
// must classify Malformed so loadSlotAtomic readers fall back to the CAS
// snapshot). Debug assertions of exclusivity belong to the caller
// (BaseLane tags anchors per generation).

#include "artpool_olc/Tree.h"

#include "TreeInternal.h"
#include "SmallNodeScan.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ARTPOOL_OLC {

namespace {

inline void nodeInsertPlain(N *node, uint8_t key, InlineChildSlot slot) {
    // Single-writer append into one node entry (capacity pre-checked by the
    // caller). Publication order slot -> keys[] -> count mirrors the
    // production append reader discipline (count bounds the scan).
    const NTypes t = node->getType();
    if (t == NTypes::N4) {
        N4 *n = static_cast<N4 *>(node);
        const uint32_t c = n->countLoadRelaxed();
        storeSlotRelaxed(n->children[c], slot);
        n->keys[c] = key;
        n->countStoreRelaxed(static_cast<uint8_t>(c + 1));
        return;
    }
    if (t == NTypes::N16) {
        N16 *n = static_cast<N16 *>(node);
        const uint32_t c = n->countLoadRelaxed();
        storeSlotRelaxed(n->children[c], slot);
        n->keys[c] = N16::flipSign(key);
        n->countStoreRelaxed(static_cast<uint8_t>(c + 1));
        return;
    }
    if (t == NTypes::N48) {
        N48 *n = static_cast<N48 *>(node);
        const uint32_t c = n->countLoadRelaxed();
        storeSlotRelaxed(n->children[c], slot);
        n->childIndex[key] = c;
        n->countStoreRelaxed(static_cast<uint8_t>(c + 1));
        return;
    }
    N256 *n = static_cast<N256 *>(node);
    storeSlotRelaxed(n->children[key], slot);
}

inline N *constructPlain(NTypes type, const uint8_t *prefix,
                         uint32_t prefixLength, const PoolAllocator &alloc) {
    void *raw = nullptr;
    switch (type) {
        case NTypes::N4:
            raw = alloc(sizeof(N4), alignof(N4));
            if (raw == nullptr) throw std::bad_alloc();
            return new(raw) N4(prefix, prefixLength);
        case NTypes::N16:
            raw = alloc(sizeof(N16), alignof(N16));
            if (raw == nullptr) throw std::bad_alloc();
            return new(raw) N16(prefix, prefixLength);
        case NTypes::N48:
            raw = alloc(sizeof(N48), alignof(N48));
            if (raw == nullptr) throw std::bad_alloc();
            return new(raw) N48(prefix, prefixLength);
        case NTypes::N256:
            raw = alloc(sizeof(N256), alignof(N256));
            if (raw == nullptr) throw std::bad_alloc();
            return new(raw) N256(prefix, prefixLength);
    }
    __builtin_unreachable();
}

// Publication disciplines for lock-free tiers (slots read via
// loadSlotAtomic without node-version validation): the transient pair must
// classify Malformed, or be consistent throughout.
inline void publishLeafLockFree(InlineChildSlot *slot, std::uint64_t key,
                                std::uint64_t value) {
    // Null {0,0} -> {0,value} = Malformed; same-key leaf -> correct key with
    // either value; then the tagged key word lands last.
    std::atomic_ref<std::uint64_t>(slot->second)
        .store(value, std::memory_order_relaxed);
    std::atomic_ref<std::uint64_t>(slot->first)
        .store(kLeafKeyTag | key, std::memory_order_release);
}

inline void publishInternalLockFree(InlineChildSlot *slot, N *node) {
    // Internal desired = {ptr(bit63 clear), 0}. Storing the pointer first
    // leaves {ptr, oldSecond}: Malformed when oldSecond != 0 (leaf value),
    // valid throughout when oldSecond == 0 (null or internal).
    std::atomic_ref<std::uint64_t>(slot->first)
        .store(reinterpret_cast<std::uint64_t>(node), std::memory_order_release);
    std::atomic_ref<std::uint64_t>(slot->second)
        .store(0, std::memory_order_relaxed);
}

// Right-sized subtree construction from a sorted run: O(1) LCP from the
// run ends, one allocation per level, no split/grow intermediate forms.
InlineChildSlot buildFromSortedRunImpl(const LeafEntry *begin,
                                       const LeafEntry *end, uint32_t level,
                                       const PoolAllocator &alloc,
                                       Tree::MergeRunStats &st) {
    const std::size_t n = static_cast<std::size_t>(end - begin);
    if (n == 1) {
        ++st.builtKeys;
        return InlineChildSlot::encodeInlineLeaf(begin->key, begin->value);
    }
    const Key8 f = Key8::fromInt(begin->key);
    const Key8 b = Key8::fromInt((end - 1)->key);
    std::uint32_t lcp = 0;
    while (level + lcp < 8 && f[level + lcp] == b[level + lcp]) ++lcp;
    const std::uint32_t d = level + lcp;  // divergence byte level; d < 8
    if (d >= 8) {
        throw std::logic_error(
            "buildFromSortedRunImpl: duplicate keys in a sorted run");
    }
    std::uint32_t groups = 1;
    for (std::size_t i = 1; i < n; ++i) {
        if (Key8::fromInt(begin[i].key)[d] != Key8::fromInt(begin[i - 1].key)[d])
            ++groups;
    }
    const NTypes t = groups <= 4    ? NTypes::N4
                     : groups <= 16 ? NTypes::N16
                     : groups <= 48 ? NTypes::N48
                                    : NTypes::N256;
    N *node = constructPlain(t, &f.data[level], lcp, alloc);
    ++st.builtNodes;
    std::size_t i = 0;
    while (i < n) {
        const std::uint8_t byte = Key8::fromInt(begin[i].key)[d];
        std::size_t j = i + 1;
        while (j < n && Key8::fromInt(begin[j].key)[d] == byte) ++j;
        nodeInsertPlain(node, byte,
                        buildFromSortedRunImpl(begin + i, begin + j, d + 1,
                                               alloc, st));
        i = j;
    }
    if (t == NTypes::N256) {
        static_cast<N256 *>(node)->exactCount.store(
            static_cast<std::uint16_t>(n), std::memory_order_relaxed);
    }
    return InlineChildSlot::encodeInternal(node);
}

N *graftRecurse(Tree &tree, N *node, const LeafEntry *begin,
                const LeafEntry *end, std::uint32_t level,
                const PoolAllocator &alloc, Tree::MergeRunStats &st);

// Graft one sorted sub-run into the subtree hanging at `slot`. lockFreeTier
// selects the publication discipline for slot writes (lock-free tiers use
// the Malformed-transient protocol; OLC-tier slots are covered by the
// parent node write lock, so plain stores are fine).
void graftIntoSlot(Tree &tree, InlineChildSlot *slot, const LeafEntry *begin,
                   const LeafEntry *end, std::uint32_t level,
                   const PoolAllocator &alloc, Tree::MergeRunStats &st,
                   bool lockFreeTier) {
    const std::size_t n = static_cast<std::size_t>(end - begin);
    InlineChildSlot cur = loadSlotRelaxed(*slot);
    switch (cur.kind()) {
        case SlotKind::Null: {
            InlineChildSlot built =
                buildFromSortedRunImpl(begin, end, level, alloc, st);
            st.newLeaves += n;
            if (built.kind() == SlotKind::InlineLeaf) {
                if (lockFreeTier) {
                    publishLeafLockFree(slot, begin->key, begin->value);
                } else {
                    storeSlotRelaxed(*slot, built);
                }
            } else {
                if (lockFreeTier) {
                    publishInternalLockFree(
                        slot, static_cast<N *>(built.decodeInternal()));
                } else {
                    storeSlotRelaxed(*slot, built);
                }
            }
            return;
        }
        case SlotKind::InlineLeaf: {
            const InlineLeaf old = cur.decodeInlineLeaf();
            if (n == 1 && old.key == begin->key) {
                // Same-key update: no new leaf.
                const InlineChildSlot upd =
                    InlineChildSlot::encodeInlineLeaf(old.key, begin->value);
                if (lockFreeTier) {
                    publishLeafLockFree(slot, old.key, begin->value);
                } else {
                    storeSlotRelaxed(*slot, upd);
                }
                return;
            }
            // Merge the resident leaf into the sorted run and rebuild this
            // slot right-sized (replaces the split/grow cascade). A run key
            // equal to the resident leaf is an update: the run value wins and
            // the resident entry must NOT be duplicated into the build
            // (duplicate keys would push the LCP to the full 8 bytes).
            // Runs are short (~1-2 keys); use a stack buffer and avoid one
            // heap allocation per InlineLeaf slot.
            const LeafEntry oldE{old.key, old.value};
            auto pos = std::lower_bound(
                begin, end, oldE,
                [](const LeafEntry &a, const LeafEntry &b) { return a.key < b.key; });
            const bool runHasSameKey = (pos != end && pos->key == old.key);
            LeafEntry stackBuf[128];
            LeafEntry *merged = stackBuf;
            std::vector<LeafEntry> heapBuf;
            const std::size_t total = n + (runHasSameKey ? 0 : 1);
            if (total > 128) {
                heapBuf.reserve(total);
                merged = heapBuf.data();
            }
            std::size_t w = 0;
            for (const LeafEntry *p = begin; p != pos; ++p) merged[w++] = *p;
            if (!runHasSameKey) merged[w++] = oldE;
            for (const LeafEntry *p = pos; p != end; ++p) merged[w++] = *p;
            InlineChildSlot built = buildFromSortedRunImpl(
                merged, merged + w, level, alloc, st);
            st.newLeaves += runHasSameKey ? (n - 1) : n;
            if (built.kind() == SlotKind::InlineLeaf) {
                if (lockFreeTier) {
                    publishLeafLockFree(slot, merged->key,
                                        merged->value);
                } else {
                    storeSlotRelaxed(*slot, built);
                }
            } else {
                if (lockFreeTier) {
                    publishInternalLockFree(
                        slot, static_cast<N *>(built.decodeInternal()));
                } else {
                    storeSlotRelaxed(*slot, built);
                }
            }
            return;
        }
        case SlotKind::Internal: {
            N *node = static_cast<N *>(cur.decodeInternal());
            const NTypes t = node->getType();
            if (t == NTypes::N48 || node->getPrefixLength() != 0) {
                // v1 fallback for the rare shapes: per-key production path.
                st.fallbackKeys += n;
                for (const LeafEntry *p = begin; p != end; ++p) {
                    tree.insertActive(p->key, p->value);
                }
                return;
            }
            if (t == NTypes::N256) {
                N256 *n256 = static_cast<N256 *>(node);
                std::size_t i = 0;
                while (i < n) {
                    const std::uint8_t byte =
                        Key8::fromInt(begin[i].key)[level];
                    std::size_t j = i + 1;
                    while (j < n &&
                           Key8::fromInt(begin[j].key)[level] == byte) {
                        ++j;
                    }
                    graftIntoSlot(tree, &n256->children[byte], begin + i,
                                  begin + j, level + 1, alloc, st,
                                  /*lockFreeTier=*/true);
                    i = j;
                }
                return;
            }
            // t is N4 or N16 here. Pre-size the node from the run's
            // distinct-byte count and grow at most once, instead of
            // letting graftRecurse cascade N4->N16->N48(->N256) and leak
            // the intermediate corpses into the bump arena (the ~1 GB
            // base-arena dead space measured 2026-10-23).
            {
                const std::uint32_t cap = (t == NTypes::N4) ? 4 : 16;
                const std::uint32_t rawC =
                    t == NTypes::N4
                        ? static_cast<N4 *>(node)->countLoadRelaxed()
                        : static_cast<N16 *>(node)->countLoadRelaxed();
                const std::uint32_t cur = rawC > cap ? cap : rawC;
                std::uint32_t needed = cur;
                std::size_t p = 0;
                while (p < n) {
                    const std::uint8_t kb = Key8::fromInt(begin[p].key)[level];
                    std::size_t q = p + 1;
                    while (q < n &&
                           Key8::fromInt(begin[q].key)[level] == kb) {
                        ++q;
                    }
                    const std::uint8_t fk =
                        t == NTypes::N4 ? kb : N16::flipSign(kb);
                    const detail::SmallNodeScan scan =
                        t == NTypes::N4
                            ? detail::scanSmallNode<true>(node, fk,
                                                          begin[p].key)
                            : detail::scanSmallNode<false>(node, fk,
                                                           begin[p].key);
                    if (scan.firstMatchIdx < 0) ++needed;
                    p = q;
                }
                const NTypes target = needed <= cap    ? t
                                      : needed <= 16   ? NTypes::N16
                                      : needed <= 48   ? NTypes::N48
                                                       : NTypes::N256;
                if (target != t) {
                    // One grow: move the existing child slots (subtrees
                    // stay intact), retire exactly one corpse.
                    N *big = constructPlain(target, node->getPrefix(),
                                            node->getPrefixLength(), alloc);
                    ++st.builtNodes;
                    ++st.growthTransitions;
                    if (t == NTypes::N4) {
                        N4 *n4 = static_cast<N4 *>(node);
                        for (std::uint32_t e = 0; e < cur; ++e) {
                            nodeInsertPlain(
                                big, n4->keys[e],
                                loadSlotRelaxed(n4->children[e]));
                        }
                    } else {
                        N16 *n16 = static_cast<N16 *>(node);
                        for (std::uint32_t e = 0; e < cur; ++e) {
                            nodeInsertPlain(
                                big, N16::flipSign(n16->keys[e]),
                                loadSlotRelaxed(n16->children[e]));
                        }
                    }
                    node->writeUnlockObsolete();
                    if (target == NTypes::N256) {
                        // Handle the run through the usual N256 children
                        // loop, then publish the converted node.
                        N256 *n256 = static_cast<N256 *>(big);
                        std::size_t i = 0;
                        while (i < n) {
                            const std::uint8_t byte =
                                Key8::fromInt(begin[i].key)[level];
                            std::size_t j = i + 1;
                            while (j < n &&
                                   Key8::fromInt(begin[j].key)[level] ==
                                       byte) {
                                ++j;
                            }
                            graftIntoSlot(tree, &n256->children[byte],
                                          begin + i, begin + j, level + 1,
                                          alloc, st, /*lockFreeTier=*/true);
                            i = j;
                        }
                        if (lockFreeTier) {
                            publishInternalLockFree(slot, big);
                        } else {
                            storeSlotRelaxed(
                                *slot, InlineChildSlot::encodeInternal(big));
                        }
                        return;
                    }
                    N *grown2 =
                        graftRecurse(tree, big, begin, end, level, alloc, st);
                    if (grown2 != big) {
                        big = grown2;  // defensive; right-sized never grows
                    }
                    if (lockFreeTier) {
                        publishInternalLockFree(slot, big);
                    } else {
                        storeSlotRelaxed(
                            *slot, InlineChildSlot::encodeInternal(big));
                    }
                    return;
                }
            }
            N *grown = graftRecurse(tree, node, begin, end, level, alloc, st);
            if (grown != node) {
                const InlineChildSlot repl =
                    InlineChildSlot::encodeInternal(grown);
                if (lockFreeTier) {
                    publishInternalLockFree(slot, grown);
                } else {
                    storeSlotRelaxed(*slot, repl);
                }
            }
            return;
        }
        case SlotKind::Malformed:
            throw std::logic_error(
                "graftIntoSlot: malformed slot in a merge-exclusive subtree");
    }
    __builtin_unreachable();
}

// Single-writer graft into one N4/N16 node (prefix-free by contract of the
// caller). Returns the node to publish in the parent slot (may differ from
// the input after a grow).
N *graftRecurse(Tree &tree, N *node, const LeafEntry *begin,
                const LeafEntry *end, std::uint32_t level,
                const PoolAllocator &alloc, Tree::MergeRunStats &st) {
    const std::size_t n = static_cast<std::size_t>(end - begin);
    node->writeLockPlain();  // single-writer mutation batch begins
    std::size_t i = 0;
    while (i < n) {
        // Recomputed per iteration: a grow below swaps the node type.
        const NTypes nt = node->getType();
        const bool isN4 = nt == NTypes::N4;
        const Key8 k = Key8::fromInt(begin[i].key);
        const uint8_t kb = k[level];
        const uint8_t cap = isN4 ? 4 : (nt == NTypes::N16 ? 16 : 48);
        const uint8_t fk = isN4 ? kb : N16::flipSign(kb);
        const uint32_t rawC = isN4
            ? static_cast<N4 *>(node)->countLoadRelaxed()
            : static_cast<N16 *>(node)->countLoadRelaxed();
        const uint32_t c = rawC > cap ? cap : rawC;
        int foundIdx = -1;
        if (nt == NTypes::N48) {
            // N48 keeps a raw-byte childIndex (no keys array).
            const N48 *n48 = static_cast<N48 *>(node);
            const uint8_t idx = n48->childIndex[kb];
            if (idx != N48::emptyMarker) {
                foundIdx = idx;
            }
        } else {
            // Unified small-node scan (N4 scalar / N16 SIMD prefilter);
            // graft needs only the first byte-equal position.
            const detail::SmallNodeScan scan = isN4
                ? detail::scanSmallNode<true>(node, fk, begin[i].key)
                : detail::scanSmallNode<false>(node, fk, begin[i].key);
            foundIdx = scan.firstMatchIdx;
        }

        if (foundIdx >= 0) {
            std::size_t j = i + 1;
            while (j < n && Key8::fromInt(begin[j].key)[level] == kb) ++j;
            InlineChildSlot *child =
                isN4              ? &static_cast<N4 *>(node)->children[foundIdx]
                : nt == NTypes::N16 ? &static_cast<N16 *>(node)->children[foundIdx]
                                    : &static_cast<N48 *>(node)->children[foundIdx];
            graftIntoSlot(tree, child, begin + i, begin + j, level + 1,
                          alloc, st, /*lockFreeTier=*/false);
            st.graftedKeys += (j - i);
            i = j;
            continue;
        }

        if (c < cap) {
            nodeInsertPlain(node, kb, InlineChildSlot::encodeInlineLeaf(
                                          begin[i].key, begin[i].value));
            ++st.newLeaves;
            ++st.graftedKeys;
            ++i;
            continue;
        }

        // Node full: grow to the next size class, move entries, swap in.
        const NTypes growType = isN4             ? NTypes::N16
                                : nt == NTypes::N16 ? NTypes::N48
                                                    : NTypes::N256;
        N *big = constructPlain(growType, node->getPrefix(),
                                node->getPrefixLength(), alloc);
        ++st.builtNodes;
        ++st.growthTransitions;
        if (isN4) {
            N4 *n4 = static_cast<N4 *>(node);
            for (uint8_t e = 0; e < c; ++e) {
                nodeInsertPlain(big, n4->keys[e],
                                loadSlotRelaxed(n4->children[e]));
            }
        } else if (nt == NTypes::N16) {
            N16 *n16 = static_cast<N16 *>(node);
            for (uint8_t e = 0; e < c; ++e) {
                nodeInsertPlain(big, N16::flipSign(n16->keys[e]),
                                loadSlotRelaxed(n16->children[e]));
            }
        } else {
            N48 *n48 = static_cast<N48 *>(node);
            for (std::uint32_t b = 0; b < 256; ++b) {
                const uint8_t idx = n48->childIndex[b];
                if (idx != N48::emptyMarker) {
                    nodeInsertPlain(big, static_cast<uint8_t>(b),
                                    loadSlotRelaxed(n48->children[idx]));
                }
            }
        }
        nodeInsertPlain(big, kb, InlineChildSlot::encodeInlineLeaf(
                                      begin[i].key, begin[i].value));
        ++st.newLeaves;
        ++st.graftedKeys;
        ++i;
        node->writeUnlockObsolete();  // recycled on the merge freelist
        node = big;
        // The fresh node is born unlocked: continue the mutation batch
        // under its own write lock.
        node->writeLockPlain();
    }
    node->writeUnlockPlain();
    return node;
}

}  // namespace

void Tree::graftOneShadowRun(N256 *anchorRoot, std::uint8_t k2,
                             const LeafEntry *begin, const LeafEntry *end,
                             MergeRunStats &st) {
    const PoolAllocator alloc{callbacks_.context, callbacks_.allocate};
    ++st.runs;
    graftIntoSlot(*this, &anchorRoot->children[k2], begin, end,
                  /*level=*/3, alloc, st, /*lockFreeTier=*/true);
}

}  // namespace ARTPOOL_OLC
