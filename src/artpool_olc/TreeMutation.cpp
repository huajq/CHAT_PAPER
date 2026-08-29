// Production insert (with upsert), remove and merge over the inline
// child-slot representation. The OLC lock coupling, restart protocol, prefix
// split, grow/shrink and N4-collapse structural transformations are
// unchanged; the representation notes:
//   * insert/upsert writes {key, value} directly into the slot via
//     InlineChildSlot::encodeInlineLeaf (first = kLeafKeyTag | key, second =
//     the complete std::uint64_t value; no per-entry allocation, no tagged
//     pointer, no external key callback);
//   * the leaf-collision split compares the materialized slot key;
//   * remove clears both slot words and performs no per-entry release, then
//     refreshes the direct-node slot via refreshDirectNode: an anchor that
//     collapsed out of the second level is cleared from the table and later
//     inserts do NOT republish it (inserts never touch the table);
//   * merge starts each entry below the prebuilt two-level N256 skeleton
//     (InsertStartMode::PrebuiltTwoByteSkeleton) and receives {key, value}
//     pairs directly. The 16-byte skeleton slot reads use the relaxed atomic
//     word helpers and each level's version is validated BEFORE the snapshot
//     is classified or decoded (the same torn-read rule as every other read
//     site).

#include <new>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>

#include "artpool_olc/N.h"
#include "artpool_olc/Tree.h"
#include "artpool_olc/TestHooks.h"
#include "TreeInternal.h"
#include "SmallNodeScan.h"
#include "artpool_olc/MergeBreakdown.h"

namespace ARTPOOL_OLC {

namespace detail {

// Set by Tree::insertImpl/insertActive from TreeCallbacks::startLevel3AsN16
// so the detail helpers can consult it without threading a parameter
// through every call. Only Base lanes ever set it; WN tables leave it
// false (they keep the compact N4 start on their sparse trees).
inline bool &startLevel3AsN16Flag() {
    static thread_local bool v = false;
    return v;
}

}  // namespace detail

namespace {

inline void insertIntoNode(N *node, uint8_t key, InlineChildSlot slot) {
    switch (node->getType()) {
        case NTypes::N4:
            static_cast<N4 *>(node)->insert(key, slot);
            return;
        case NTypes::N16:
            static_cast<N16 *>(node)->insert(key, slot);
            return;
        case NTypes::N48:
            static_cast<N48 *>(node)->insert(key, slot);
            return;
        case NTypes::N256:
            static_cast<N256 *>(node)->insert(key, slot);
            return;
    }
    __builtin_unreachable();
}

// Cache the test kill-switch once: getenv walks the environ vector on every
// call, and this guard sits in the hot N48 active-insert path.
inline bool testingEnvOnce(const char* name) {
    static const bool present = std::getenv(name) != nullptr;
    return present;
}
}  // namespace

    void Tree::insert(std::uint64_t key, Value value) {
        insertImpl(key, value, InsertStartMode::Root);
    }

    void Tree::merge(std::span<const LeafEntry> entries) {
        // oflat/minimal-lock path (E2-lite finding): per-entry OLC insertImpl
        // costs ~133ns/key while insertActive does the same merge in ~10ns;
        // concurrency safety for concurrent merges (and merges concurrent
        // with generic inserts) now comes from the minimal-lock protocol
        // instead of OLC. The two-byte skeleton contract is unchanged: merge
        // without it still fails explicitly.
        for (const LeafEntry &entry : entries) {
            // Preserve the old skeleton contract per entry (hardening test):
            // the two-level N256 skeleton for this high byte must exist.
            const std::uint8_t k0 = static_cast<std::uint8_t>(entry.key >> 56);
            bool skeletonOk = directNodes_ != nullptr &&
                              root_ != nullptr && root_->getType() == NTypes::N256;
            if (skeletonOk) {
                const InlineChildSlot firstSlot = loadSlotRelaxed(
                    static_cast<N256 *>(root_)->children[k0]);
                skeletonOk = firstSlot.kind() == SlotKind::Internal &&
                             static_cast<const N *>(firstSlot.decodeInternal())
                                     ->getType() == NTypes::N256;
            }
            if (!skeletonOk) {
                throw std::logic_error(
                    "merge requires a two-level N256 skeleton from buildBalancedTree");
            }
            insertActive(entry.key, entry.value);
        }
    }

    void Tree::insertImpl(std::uint64_t key, Value value,
                          InsertStartMode startMode) {
        detail::startLevel3AsN16Flag() = callbacks_.startLevel3AsN16;
        const Key8 k = Key8::fromInt(key);
        int restartCount = 0;
    restart:
        if (restartCount++) {
           mbdRestart();
           detail::retryBackoff(restartCount);
        }
        bool needRestart = false;

        N *node = nullptr;
        N *nextNode = root_;
        N *parentNode = nullptr;
        uint8_t parentKey, nodeKey = 0;
        uint64_t parentVersion = 0;
        uint32_t level = 0;

        if (startMode == InsertStartMode::PrebuiltTwoByteSkeleton) {
            // The skeleton contract guarantees N256 at both levels (prefix
            // 0). Keep the fast path equivalent to direct child indexing
            // (generic dispatch would add work to every merged entry); each
            // 16-byte slot snapshot additionally wraps the containing
            // node's version validation before classifying it — the atomic
            // word reads cannot tear under that rule.
            const uint64_t rootVersion = root_->readLockOrRestart(needRestart);
            if (needRestart) goto restart;
            const InlineChildSlot firstSlot =
                loadSlotRelaxed(static_cast<N256 *>(root_)->children[k[0]]);
            root_->readUnlockOrRestart(rootVersion, needRestart);
            if (needRestart) goto restart;
            if (firstSlot.kind() != SlotKind::Internal) {
                throw std::logic_error(
                    "merge requires a two-level N256 skeleton from buildBalancedTree");
            }
            N *firstLevel = static_cast<N *>(firstSlot.decodeInternal());
            if (firstLevel->getType() != NTypes::N256 ||
                firstLevel->getPrefixLength() != 0) {
                throw std::logic_error(
                    "merge requires a two-level N256 skeleton from buildBalancedTree");
            }

            const auto firstVersion = firstLevel->readLockOrRestart(needRestart);
            if (needRestart) goto restart;
            const InlineChildSlot secondSlot =
                loadSlotRelaxed(static_cast<N256 *>(firstLevel)->children[k[1]]);
            firstLevel->checkOrRestart(firstVersion, needRestart);
            if (needRestart) goto restart;
            if (secondSlot.kind() != SlotKind::Internal) {
                // Validate before reporting a contract error so a concurrent
                // version change is retried rather than misdiagnosed.
                firstLevel->readUnlockOrRestart(firstVersion, needRestart);
                if (needRestart) goto restart;
                throw std::logic_error(
                    "merge requires a two-level N256 skeleton from buildBalancedTree");
            }
            N *secondLevel = static_cast<N *>(secondSlot.decodeInternal());
            if (secondLevel->getType() != NTypes::N256 ||
                secondLevel->getPrefixLength() != 0) {
                firstLevel->readUnlockOrRestart(firstVersion, needRestart);
                if (needRestart) goto restart;
                throw std::logic_error(
                    "merge requires a two-level N256 skeleton from buildBalancedTree");
            }

            // The loop first promotes firstLevel to parentNode, then locks
            // and processes secondLevel at key level 2 while validating
            // firstVersion afterwards.
            node = firstLevel;
            nextNode = secondLevel;
            parentNode = root_;
            parentKey = k[0];
            nodeKey = k[1];
            parentVersion = firstVersion;
            level = 2;
        }

        while (true) {
            parentNode = node;
            parentKey = nodeKey;
            node = nextNode;
            auto v = node->readLockOrRestart(needRestart);
            if (needRestart) goto restart;

            uint32_t nextLevel = level;

            uint8_t nonMatchingKey;
            Prefix remainingPrefix;
            auto res = checkPrefixPessimistic(node, k, nextLevel, nonMatchingKey, remainingPrefix,
                                              needRestart); // increases level
            if (needRestart) goto restart;
            switch (res) {
                case CheckPrefixPessimisticResult::NoMatch: {
                    mbdLockUpgrade();
                    parentNode->upgradeToWriteLockOrRestart(parentVersion, needRestart);
                    if (needRestart) goto restart;
                    // Guards unwind child-then-parent if the pool allocation or
                    // the placement construction below fails (Task 6B-2).
                    detail::WriteUnlockGuard parentGuard(parentNode);

                    mbdLockUpgrade();
                    node->upgradeToWriteLockOrRestart(v, needRestart);
                    if (needRestart) goto restart;
                    detail::WriteUnlockGuard nodeGuard(node);

                    // 1) Create new node which will be parent of node, Set common prefix, level to this node
                    const bool asN16 =
                        callbacks_.startLevel3AsN16 && nextLevel == 3;
                    void *raw = allocateNode(asN16 ? sizeof(N16) : sizeof(N4),
                                             asN16 ? alignof(N16) : alignof(N4));
                    if (raw == nullptr) {
                        throw std::bad_alloc();
                    }
                    N *newNode =
                        asN16
                            ? static_cast<N *>(new(raw) N16(node->getPrefix(), nextLevel - level))
                            : static_cast<N *>(new(raw) N4(node->getPrefix(), nextLevel - level));
                    // 2)  add node and (key, value) as children
                    insertIntoNode(newNode, k[nextLevel], InlineChildSlot::encodeInlineLeaf(key, value));
                    insertIntoNode(newNode, nonMatchingKey, InlineChildSlot::encodeInternal(node));

                    // 3) upgradeToWriteLockOrRestart, update parentNode to point to the new node, unlock
                    N::change(parentNode, parentKey, InlineChildSlot::encodeInternal(newNode));
                    parentNode->writeUnlock();
                    parentGuard.dismiss();

                    // 4) update prefix of node, unlock
                    node->setPrefix(remainingPrefix,
                                    node->getPrefixLength() - ((nextLevel - level) + 1));

                    node->writeUnlock();
                    nodeGuard.dismiss();
                    return;
                }
                case CheckPrefixPessimisticResult::Match:
                    break;
            }
            level = nextLevel;
            nodeKey = k[level];
            // Snapshot both slot words with the relaxed atomic helpers, then
            // validate the node version before classifying the snapshot: a
            // torn 16-byte read always fails the version check and restarts.
            const InlineChildSlot slot = N::getChildSlot(nodeKey, node);
            node->checkOrRestart(v, needRestart);
            if (needRestart) goto restart;

            if (slot.kind() == SlotKind::Null) {
                N::insertAndUnlock(
                    node, v, parentNode, parentVersion, parentKey, nodeKey,
                    InlineChildSlot::encodeInlineLeaf(key, value), needRestart,
                    PoolAllocator{callbacks_.context, callbacks_.allocate});
                if (needRestart) goto restart;
                return;
            }

            if (parentNode != nullptr) {
                parentNode->readUnlockOrRestart(parentVersion, needRestart);
                if (needRestart) goto restart;
            }

            if (slot.kind() == SlotKind::InlineLeaf) {
                const InlineLeaf leaf = slot.decodeInlineLeaf();
                mbdLockUpgrade();
                node->upgradeToWriteLockOrRestart(v, needRestart);
                if (needRestart) goto restart;
                // The guard releases the write lock if the pool allocation
                // below fails (Task 6B-2). The slot snapshot stays
                // authoritative: the upgrade only succeeds when the node is
                // unchanged since the snapshot.
                detail::WriteUnlockGuard nodeGuard(node);

                if (leaf.key == key) {
                    // upsert: rewrite {key, value} in place
                    N::change(node, k[level], InlineChildSlot::encodeInlineLeaf(key, value));
                    node->writeUnlock();
                    nodeGuard.dismiss();
                    return;
                }

                level++;
                const Key8 leafKey = Key8::fromInt(leaf.key);
                uint32_t prefixLength = 0;
                while (leafKey[level + prefixLength] == k[level + prefixLength]) {
                    prefixLength++;
                }

                const bool asN16 =
                    callbacks_.startLevel3AsN16 && level + prefixLength == 3;
                void *raw = allocateNode(asN16 ? sizeof(N16) : sizeof(N4),
                                         asN16 ? alignof(N16) : alignof(N4));
                if (raw == nullptr) {
                    throw std::bad_alloc();
                }
                N *n4 = asN16
                    ? static_cast<N *>(new(raw) N16(&k.data[level], prefixLength))
                    : static_cast<N *>(new(raw) N4(&k.data[level], prefixLength));
                insertIntoNode(n4, k[level + prefixLength], InlineChildSlot::encodeInlineLeaf(key, value));
                insertIntoNode(n4, leafKey[level + prefixLength], slot);
                N::change(node, k[level - 1], InlineChildSlot::encodeInternal(n4));
                node->writeUnlock();
                nodeGuard.dismiss();
                return;
            }
            nextNode = static_cast<N *>(slot.decodeInternal());
            level++;
            parentVersion = v;
        }
    }

    void Tree::remove(std::uint64_t key, Value value) {
        const Key8 k = Key8::fromInt(key);
        int restartCount = 0;
    restart:
        if (restartCount++)
           detail::retryBackoff(restartCount);
        bool needRestart = false;

        N *node = nullptr;
        N *nextNode = root_;
        N *parentNode = nullptr;
        uint8_t parentKey, nodeKey = 0;
        uint64_t parentVersion = 0;
        uint32_t level = 0;

        while (true) {
            parentNode = node;
            parentKey = nodeKey;
            node = nextNode;
            auto v = node->readLockOrRestart(needRestart);
            if (needRestart) goto restart;

            switch (checkPrefix(node, k, level)) { // increases level
                case CheckPrefixResult::NoMatch:
                    node->readUnlockOrRestart(v, needRestart);
                    if (needRestart) goto restart;
                    return;
                case CheckPrefixResult::OptimisticMatch:
                    // fallthrough
                case CheckPrefixResult::Match: {
                    nodeKey = k[level];
                    const InlineChildSlot slot = N::getChildSlot(nodeKey, node);

                    node->checkOrRestart(v, needRestart);
                    if (needRestart) goto restart;

                    if (slot.kind() == SlotKind::Null) {
                        node->readUnlockOrRestart(v, needRestart);
                        if (needRestart) goto restart;
                        return;
                    }
                    if (slot.kind() == SlotKind::InlineLeaf) {
                        const InlineLeaf leaf = slot.decodeInlineLeaf();
                        if (leaf.value != value || leaf.key != key) {
                            // (key, value) mismatch: the removal is a no-op.
                            return;
                        }
                        if (node->getCount() == 1 && parentNode != nullptr) {
                            parentNode->upgradeToWriteLockOrRestart(parentVersion, needRestart);
                            if (needRestart) goto restart;
                            node->upgradeToWriteLockOrRestart(v, needRestart);
                            if (needRestart) {
                                parentNode->writeUnlock();
                                goto restart;
                            }
                            N::removeChild(parentNode, parentKey);
                            parentNode->writeUnlock();
                            // Non-root internal nodes are arena-owned.
                            node->writeUnlockObsolete();
                        } else if (node->getCount() == 2 && parentNode != nullptr &&
                                   node->getType() == NTypes::N4) {
                            parentNode->upgradeToWriteLockOrRestart(parentVersion, needRestart);
                            if (needRestart) goto restart;

                            node->upgradeToWriteLockOrRestart(v, needRestart);
                            if (needRestart) {
                                parentNode->writeUnlock();
                                goto restart;
                            }
                            // 1. check remaining entries
                            InlineChildSlot secondSlot;
                            uint8_t secondNodeK;
                            std::tie(secondSlot, secondNodeK) = N::getSecondChild(node, nodeKey);
                            if (secondSlot.kind() == SlotKind::InlineLeaf) {
                                //N::remove(node, k[level]); not necessary
                                // The sibling inline-leaf slot is hoisted
                                // verbatim into the parent.
                                N::change(parentNode, parentKey, secondSlot);

                                parentNode->writeUnlock();
                                node->writeUnlockObsolete();
                            } else {
                                N *secondNodeN = static_cast<N *>(secondSlot.decodeInternal());
                                secondNodeN->writeLockOrRestart(needRestart);
                                if (needRestart) {
                                    node->writeUnlock();
                                    parentNode->writeUnlock();
                                    goto restart;
                                }

                                //N::remove(node, k[level]); not necessary
                                N::change(parentNode, parentKey, secondSlot);
                                parentNode->writeUnlock();

                                secondNodeN->addPrefixBefore(node, secondNodeK);
                                secondNodeN->writeUnlock();

                                node->writeUnlockObsolete();
                            }
                        } else {
                            N::removeAndUnlock(node, v, k[level], parentNode, parentVersion,
                                               parentKey, needRestart,
                                               PoolAllocator{callbacks_.context,
                                                             callbacks_.allocate});
                            if (needRestart) goto restart;
                        }
                        // After a successful removal the direct slot for this
                        // key's two-byte prefix is refreshed (cleared when
                        // the prebuilt anchor collapsed).
                        refreshDirectNode(k);
                        return;
                    }
                    nextNode = static_cast<N *>(slot.decodeInternal());
                    level++;
                    parentVersion = v;
                }
            }
        }
    }

    // Re-walks the two skeleton levels for the key's prefix and republishes
    // the direct slot with the live third-level N256 (prefix 0), or clears it
    // when that anchor no longer exists. Any restart condition keeps the
    // previously published value. The 16-byte slots are snapshotted with the
    // relaxed atomic word helpers, so each level's version is validated
    // BEFORE the snapshot is classified/decoded (the same torn-read rule as
    // lookup); a failed validation aborts the refresh without storing.
    void Tree::refreshDirectNode(const Key8 &k) {
        if (directNodes_ == nullptr) {
            return;
        }
        // The table covers first bytes 0..127 only; an out-of-domain key
        // (bit63 set, reachable only with asserts compiled out) has no
        // slot to refresh and must not index past the table.
        if (k[0] >= 128) {
            return;
        }
        const uint16_t slotIndex = (static_cast<uint16_t>(k[0]) << 8) | k[1];
        std::atomic<N *> &slot = directNodes_[slotIndex];
        N *candidate = nullptr;
        bool needRestart = false;

        const uint64_t rootVersion = root_->readLockOrRestart(needRestart);
        if (needRestart) {
            // A concurrent writer is transient; retain the published slot and
            // let that mutation (or a later repair) refresh this key only.
            return;
        }
        const InlineChildSlot firstSlot = N::getChildSlot(k[0], root_);
        root_->checkOrRestart(rootVersion, needRestart);
        if (needRestart) {
            return;
        }
        if (firstSlot.kind() == SlotKind::Internal) {
            N *first = static_cast<N *>(firstSlot.decodeInternal());
            const uint64_t firstVersion = first->readLockOrRestart(needRestart);
            if (!needRestart) {
                InlineChildSlot secondSlot = InlineChildSlot::null();
                bool haveSecond = false;
                if (first->getType() == NTypes::N256 && first->getPrefixLength() == 0) {
                    secondSlot = N::getChildSlot(k[1], first);
                    haveSecond = true;
                }
                first->checkOrRestart(firstVersion, needRestart);
                if (!needRestart && haveSecond &&
                    secondSlot.kind() == SlotKind::Internal) {
                    N *second = static_cast<N *>(secondSlot.decodeInternal());
                    const uint64_t secondVersion = second->readLockOrRestart(needRestart);
                    if (!needRestart) {
                        if (second->getType() == NTypes::N256 &&
                            second->getPrefixLength() == 0) {
                            candidate = second;
                        }
                        second->readUnlockOrRestart(secondVersion, needRestart);
                    }
                }
                if (!needRestart) {
                    first->readUnlockOrRestart(firstVersion, needRestart);
                }
            }
        }
        if (!needRestart) {
            root_->readUnlockOrRestart(rootVersion, needRestart);
        }
        if (needRestart) {
            return;
        }
        slot.store(candidate, std::memory_order_release);
    }

    // ================================================================
    // Active-generation minimal-lock write path (the oflat protocol).
    // ================================================================

    namespace detail {

    inline void activeNodeInsert(N *node, uint8_t key,
                                 InlineChildSlot slot);

    inline N *activeConstructNode(NTypes type, const uint8_t *prefix,
                                 uint32_t prefixLength,
                                 const PoolAllocator &poolAllocator) {
        mbdNode();
        mbdNodeType(static_cast<int>(type));
        void *raw = nullptr;
        switch (type) {
            case NTypes::N4:
                raw = poolAllocator(sizeof(N4), alignof(N4));
                if (raw == nullptr) throw std::bad_alloc();
                return new(raw) N4(prefix, prefixLength);
            case NTypes::N16:
                raw = poolAllocator(sizeof(N16), alignof(N16));
                if (raw == nullptr) throw std::bad_alloc();
                return new(raw) N16(prefix, prefixLength);
            case NTypes::N48:
                raw = poolAllocator(sizeof(N48), alignof(N48));
                if (raw == nullptr) throw std::bad_alloc();
                return new(raw) N48(prefix, prefixLength);
            case NTypes::N256:
                raw = poolAllocator(sizeof(N256), alignof(N256));
                if (raw == nullptr) throw std::bad_alloc();
                return new(raw) N256(prefix, prefixLength);
        }
        assert(false);
        __builtin_unreachable();
    }

    inline bool activeRootFull(const N *node) {
        switch (node->getType()) {
            case NTypes::N4:
                return static_cast<const N4 *>(node)->isFull();
            case NTypes::N16:
                return static_cast<const N16 *>(node)->isFull();
            case NTypes::N48:
                return static_cast<const N48 *>(node)->isFull();
            case NTypes::N256:
                return false;
        }
        assert(false);
        __builtin_unreachable();
    }

    inline bool activeIsLockFreeN256(const N *node) {
        return node->getType() == NTypes::N256 && node->getPrefixLength() == 0;
    }

    // D2 incoming-edge validation: single-word identity check. The first
    // slot word carries pointer|tag for Internal slots; a 64-bit aligned
    // load is atomic on x86-64, internal edge publication never changes
    // only the second word, and arena nodes are not recycled within a
    // generation, so there is no ABA. This replaces the previous
    // loadSlotAtomic double-snapshot (4 word loads + a potential LOCK
    // cmpxchg16b slow path) with one relaxed load per hop.
    inline bool activeIncomingEdgeStale(const InlineChildSlot *parentSlot,
                                        const N *node) {
        return parentSlot != nullptr &&
               std::atomic_ref<const std::uint64_t>(parentSlot->first)
                       .load(std::memory_order_relaxed) !=
                   InlineChildSlot::encodeInternal(node).first;
    }

    // Duplicated leaf that a byte-indexed grow destination cannot hold
    // (the byte already leads to a subtree): it is re-inserted by a fresh
    // traversal after the grow publishes.
    struct ActiveDupOrphans {
        struct Item {
            std::uint64_t key;
            std::uint64_t value;
        };
        // Capacity: worst case is a full N16 source whose every byte hits
        // the Internal+Internal re-home (2 split leaves each) plus stray
        // leaf duplicates; 64 leaves ample headroom.
        Item items[64];
        std::uint32_t count = 0;
        void add(std::uint64_t k, std::uint64_t v) {
            assert(count < 64 && "dup orphan overflow");
            items[count++] = {k, v};
        }
    };

    // Collect every leaf of a (private, copy-created) subtree into the
    // orphan list. Used by the Internal+Internal grow-copy case: the
    // source subtree wins the destination byte and these leaves are
    // re-inserted by fresh traversals after publication.
    inline void activeCollectOrphanLeaves(const N *node,
                                          ActiveDupOrphans &orphans) {
        switch (node->getType()) {
            case NTypes::N4: {
                const N4 *n = static_cast<const N4 *>(node);
                const uint32_t c = n->countLoadRelaxed() > 4
                    ? 4 : n->countLoadRelaxed();
                for (uint32_t i = 0; i < c; ++i) {
                    const InlineChildSlot s = loadSlotRelaxed(n->children[i]);
                    if (s.kind() == SlotKind::InlineLeaf) {
                        const InlineLeaf lf = s.decodeInlineLeaf();
                        orphans.add(lf.key, lf.value);
                    } else if (s.kind() == SlotKind::Internal) {
                        activeCollectOrphanLeaves(
                            static_cast<const N *>(s.decodeInternal()),
                            orphans);
                    }
                }
                return;
            }
            case NTypes::N16: {
                const N16 *n = static_cast<const N16 *>(node);
                const uint32_t c = n->countLoadRelaxed() > 16
                    ? 16 : n->countLoadRelaxed();
                for (uint32_t i = 0; i < c; ++i) {
                    const InlineChildSlot s = loadSlotRelaxed(n->children[i]);
                    if (s.kind() == SlotKind::InlineLeaf) {
                        const InlineLeaf lf = s.decodeInlineLeaf();
                        orphans.add(lf.key, lf.value);
                    } else if (s.kind() == SlotKind::Internal) {
                        activeCollectOrphanLeaves(
                            static_cast<const N *>(s.decodeInternal()),
                            orphans);
                    }
                }
                return;
            }
            case NTypes::N48: {
                const N48 *n = static_cast<const N48 *>(node);
                for (unsigned b = 0; b < 256; ++b) {
                    const uint8_t idx = n->childIndex[b];
                    if (idx == N48::emptyMarker || idx == 49) continue;
                    const InlineChildSlot s =
                        loadSlotRelaxed(n->children[idx]);
                    if (s.kind() == SlotKind::InlineLeaf) {
                        const InlineLeaf lf = s.decodeInlineLeaf();
                        orphans.add(lf.key, lf.value);
                    } else if (s.kind() == SlotKind::Internal) {
                        activeCollectOrphanLeaves(
                            static_cast<const N *>(s.decodeInternal()),
                            orphans);
                    }
                }
                return;
            }
            case NTypes::N256: {
                const N256 *n = static_cast<const N256 *>(node);
                for (unsigned b = 0; b < 256; ++b) {
                    const InlineChildSlot s =
                        loadSlotRelaxed(n->children[b]);
                    if (s.kind() == SlotKind::InlineLeaf) {
                        const InlineLeaf lf = s.decodeInlineLeaf();
                        orphans.add(lf.key, lf.value);
                    } else if (s.kind() == SlotKind::Internal) {
                        activeCollectOrphanLeaves(
                            static_cast<const N *>(s.decodeInternal()),
                            orphans);
                    }
                }
                return;
            }
        }
        assert(false);
    }

    inline void activeCopyForGrow(const N *src, N *dst, uint32_t level,
                                  const PoolAllocator &poolAllocator,
                                  ActiveDupOrphans &orphans);

    // ---- A5: private path-copy insert (grow-copy orphans) --------------
    // Shallow-clone one node: same type/prefix/children pointers/count,
    // fresh unlocked version and count-only admission bits. Grandchildren
    // stay shared with the source tree; they are cloned lazily when the
    // private insert descends into them, so a reader-visible key is moved
    // into the replacement BEFORE publication (no reachability window).
    inline N *activeShallowCloneNode(const N *src,
                                     const PoolAllocator &poolAllocator) {
        N *dst = activeConstructNode(src->getType(), src->getPrefix(),
                                     src->getPrefixLength(), poolAllocator);
        switch (src->getType()) {
            case NTypes::N4: {
                const N4 *s = static_cast<const N4 *>(src);
                N4 *d = static_cast<N4 *>(dst);
                const uint32_t c0 = s->countLoadRelaxed();
                const uint32_t c = c0 > 4 ? 4 : c0;
                for (uint32_t i = 0; i < c; ++i) {
                    d->keys[i] = s->keys[i];
                    storeSlotRelaxed(d->children[i],
                                     loadSlotRelaxed(s->children[i]));
                }
                d->countStoreRelaxed(static_cast<uint8_t>(c));
                return d;
            }
            case NTypes::N16: {
                const N16 *s = static_cast<const N16 *>(src);
                N16 *d = static_cast<N16 *>(dst);
                const uint32_t c0 = s->countLoadRelaxed();
                const uint32_t c = c0 > 16 ? 16 : c0;
                for (uint32_t i = 0; i < c; ++i) {
                    d->keys[i] = s->keys[i];
                    storeSlotRelaxed(d->children[i],
                                     loadSlotRelaxed(s->children[i]));
                }
                d->countStoreRelaxed(static_cast<uint8_t>(c));
                return d;
            }
            case NTypes::N48: {
                const N48 *s = static_cast<const N48 *>(src);
                N48 *d = static_cast<N48 *>(dst);
                std::memcpy(d->childIndex, s->childIndex, 256);
                const uint32_t c0 = s->countLoadRelaxed();
                const uint32_t c = c0 > 48 ? 48 : c0;
                for (uint32_t i = 0; i < c; ++i) {
                    storeSlotRelaxed(d->children[i],
                                     loadSlotRelaxed(s->children[i]));
                }
                d->countStoreRelaxed(static_cast<uint8_t>(c));
                return d;
            }
            case NTypes::N256: {
                const N256 *s = static_cast<const N256 *>(src);
                N256 *d = static_cast<N256 *>(dst);
                for (unsigned b = 0; b < 256; ++b) {
                    storeSlotRelaxed(d->children[b],
                                     loadSlotRelaxed(s->children[b]));
                }
                d->exactCount.store(
                    s->exactCount.load(std::memory_order_relaxed),
                    std::memory_order_relaxed);
                return d;
            }
        }
        assert(false);
        __builtin_unreachable();
    }

    inline N *activeGrowPrivateNode(N *node, uint32_t level,
                                    const PoolAllocator &poolAllocator);

    // Single-writer insert of one leaf into a PRIVATE subtree. Returns the
    // (possibly replaced) subtree root: a private prefix split or private
    // grow can change it. No locks and no concurrency; shared children are
    // shallow-cloned on descent.
    inline N *activeInsertPrivateClone(N *node, uint64_t key, uint64_t value,
                                       uint32_t level,
                                       const PoolAllocator &poolAllocator) {
        const Key8 k = Key8::fromInt(key);
        for (;;) {
            const uint32_t pl = node->getPrefixLength();
            if (pl > 0) {
                assert(pl <= maxStoredPrefixLength &&
                       "orphan subtree prefix exceeds the stored array");
                uint32_t i = 0;
                for (; i < pl; ++i) {
#ifdef CHAT_ARTPOOL_TESTING
                    if (level + i >= Key8::length) {
                        std::fprintf(stderr,
                            "[SPLIT-OOB] site=priv-prefix level=%u i=%u pl=%u key=%016llx nodeType=%d\n",
                            level, i, pl, (unsigned long long)key,
                            static_cast<int>(node->getType()));
                        std::abort();
                    }
#endif
                    if (node->getPrefix()[i] != k[level + i]) break;
                }
                if (i < pl) {
                    // Divergence inside the clone prefix: private split.
                    N *wrapper = activeConstructNode(
                        NTypes::N4, node->getPrefix(), i, poolAllocator);
                    const uint8_t nodeByte = node->getPrefix()[i];
                    Prefix shortened{};
                    const uint32_t rest = pl - i - 1;
                    std::memcpy(shortened, node->getPrefix() + i + 1,
                                std::min(rest,
                                         static_cast<uint32_t>(
                                             maxStoredPrefixLength)));
                    node->setPrefix(shortened, rest);
                    activeNodeInsert(
                        wrapper, k[level + i],
                        InlineChildSlot::encodeInlineLeaf(key, value));
                    activeNodeInsert(wrapper, nodeByte,
                                     InlineChildSlot::encodeInternal(node));
                    return wrapper;
                }
                level += pl;
            }
#ifdef CHAT_ARTPOOL_TESTING
            if (level >= Key8::length) {
                std::fprintf(stderr,
                    "[SPLIT-OOB] site=priv-fanout level=%u key=%016llx nodeType=%d\n",
                    level, (unsigned long long)key,
                    static_cast<int>(node->getType()));
                std::abort();
            }
#endif
            const uint8_t b = k[level];
            const NTypes t = node->getType();
            InlineChildSlot *slotPtr = nullptr;
            if (t == NTypes::N256) {
                slotPtr = &static_cast<N256 *>(node)->children[b];
            } else if (t == NTypes::N48) {
                N48 *n = static_cast<N48 *>(node);
                if (n->childIndex[b] == N48::emptyMarker) {
                    if (n->countLoadRelaxed() >= 48) {
                        node = activeGrowPrivateNode(node, level,
                                                     poolAllocator);
                        continue;
                    }
                    const uint32_t pos = node->countBumpSingleWriter();
                    n->childIndex[b] = static_cast<uint8_t>(pos);
                    storeSlotRelaxed(
                        n->children[pos],
                        InlineChildSlot::encodeInlineLeaf(key, value));
                    if (t != node->getType()) return node;
                    return node;
                }
                slotPtr = &n->children[n->childIndex[b]];
            } else {
                const bool isN4 = t == NTypes::N4;
                const uint8_t cap = isN4 ? 4 : 16;
                const uint8_t fb = isN4 ? b : N16::flipSign(b);
                const uint32_t c0 = isN4
                    ? static_cast<N4 *>(node)->countLoadRelaxed()
                    : static_cast<N16 *>(node)->countLoadRelaxed();
                const uint32_t c = c0 > cap ? cap : c0;
                int found = -1;
                for (uint32_t i = 0; i < c; ++i) {
                    const uint8_t e = isN4
                        ? static_cast<N4 *>(node)->keys[i]
                        : static_cast<N16 *>(node)->keys[i];
                    if (e == fb) {
                        found = static_cast<int>(i);
                        break;
                    }
                }
                if (found < 0) {
                    if (c0 >= cap) {
                        node = activeGrowPrivateNode(node, level,
                                                     poolAllocator);
                        continue;
                    }
                    const uint32_t pos = node->countBumpSingleWriter();
                    if (isN4) {
                        static_cast<N4 *>(node)->keys[pos] = fb;
                        slotPtr = &static_cast<N4 *>(node)->children[pos];
                    } else {
                        static_cast<N16 *>(node)->keys[pos] = fb;
                        slotPtr = &static_cast<N16 *>(node)->children[pos];
                    }
                    storeSlotRelaxed(
                        *slotPtr,
                        InlineChildSlot::encodeInlineLeaf(key, value));
                    return node;
                }
                slotPtr = isN4
                    ? &static_cast<N4 *>(node)->children[found]
                    : &static_cast<N16 *>(node)->children[found];
            }
            const InlineChildSlot cur = loadSlotRelaxed(*slotPtr);
            if (cur.kind() == SlotKind::Null) {
                storeSlotRelaxed(
                    *slotPtr,
                    InlineChildSlot::encodeInlineLeaf(key, value));
                return node;
            }
            if (cur.kind() == SlotKind::InlineLeaf) {
                const InlineLeaf lf = cur.decodeInlineLeaf();
                if (lf.key == key) {
                    storeSlotRelaxed(
                        *slotPtr,
                        InlineChildSlot::encodeInlineLeaf(key, value));
                    return node;
                }
                const uint32_t lvl = level + 1;
                const Key8 lk = Key8::fromInt(lf.key);
                uint32_t common = 0;
                while (lvl + common < Key8::length &&
                       lk[lvl + common] == k[lvl + common]) ++common;
#ifdef CHAT_ARTPOOL_TESTING
                if (lvl + common >= Key8::length) {
                    std::fprintf(stderr,
                        "[SPLIT-OOB] site=priv-leafsplit lvl=%u existKey=%016llx newKey=%016llx\n",
                        lvl, (unsigned long long)lf.key,
                        (unsigned long long)key);
                    std::abort();
                }
#endif
                N *n4 = activeConstructNode(
                    detail::startLevel3AsN16Flag() && lvl + common == 3
                        ? NTypes::N16
                        : NTypes::N4,
                    &k.data[lvl], common, poolAllocator);
                activeNodeInsert(n4, k[lvl + common],
                                 InlineChildSlot::encodeInlineLeaf(key, value));
                activeNodeInsert(n4, lk[lvl + common], cur);
                storeSlotRelaxed(*slotPtr,
                                 InlineChildSlot::encodeInternal(n4));
                return node;
            }
            // Internal child: shallow-clone it (lazy path copy) and descend.
            N *child = static_cast<N *>(cur.decodeInternal());
            N *clonedChild = activeShallowCloneNode(child, poolAllocator);
            storeSlotRelaxed(*slotPtr,
                             InlineChildSlot::encodeInternal(clonedChild));
            N *newChild = activeInsertPrivateClone(clonedChild, key, value,
                                                   level + 1, poolAllocator);
            if (newChild != clonedChild) {
                storeSlotRelaxed(*slotPtr,
                                 InlineChildSlot::encodeInternal(newChild));
            }
            return node;
        }
    }

    // Private grow of an exclusive subtree node (same single-writer
    // discipline as the merge-side construction).
    inline N *activeGrowPrivateNode(N *node, uint32_t level,
                                    const PoolAllocator &poolAllocator) {
        const NTypes t = node->getType();
        const NTypes bigger = (t == NTypes::N4) ? NTypes::N16
            : (t == NTypes::N16) ? NTypes::N48 : NTypes::N256;
        N *big = activeConstructNode(bigger, node->getPrefix(),
                                     node->getPrefixLength(), poolAllocator);
        ActiveDupOrphans sink;  // stays empty: private copies never orphan
        activeCopyForGrow(node, big, level, poolAllocator, sink);
        assert(sink.count == 0 && "private grow copy produced an orphan");
        return big;
    }

    // Entry point for orphan absorption during grow copy: clone the shared
    // subtree root and insert the orphan leaf into the private copy, so the
    // key is reachable from the replacement the moment it is published.
    inline N *activeOrphanInsertClone(const N *sharedRoot, uint64_t key,
                                      uint64_t value, uint32_t level,
                                      const PoolAllocator &poolAllocator) {
        N *clone = activeShallowCloneNode(sharedRoot, poolAllocator);
        return activeInsertPrivateClone(clone, key, value, level,
                                        poolAllocator);
    }

    // Places one copied entry into a grow destination. Positional
    // destinations (N16) keep duplicates side by side (resolved by the
    // full-key-leaf lookup rule). Byte-indexed destinations (N48/N256)
    // hold one slot per byte: a duplicate leaf either splits with the
    // occupying leaf (computable common prefix) or, when the byte already
    // leads to a subtree, is deferred to a post-publish re-insert.
    inline void activeInsertForGrow(N *dst, uint8_t byte, InlineChildSlot slot,
                                    uint32_t level,
                                    const PoolAllocator &poolAllocator,
                                    ActiveDupOrphans &orphans) {
        const NTypes dt = dst->getType();
        if (dt == NTypes::N16) {
            activeNodeInsert(dst, byte, slot);
            return;
        }
        InlineChildSlot *dstSlot;
        if (dt == NTypes::N48) {
            N48 *d = static_cast<N48 *>(dst);
            if (d->childIndex[byte] == N48::emptyMarker) {
                activeNodeInsert(dst, byte, slot);
                return;
            }
            dstSlot = &d->children[d->childIndex[byte]];
        } else {
            N256 *d = static_cast<N256 *>(dst);
            if (loadSlotRelaxed(d->children[byte]).kind() == SlotKind::Null) {
                activeNodeInsert(dst, byte, slot);
                return;
            }
            dstSlot = &d->children[byte];
        }
        InlineChildSlot cur = loadSlotRelaxed(*dstSlot);
        if (cur.kind() == SlotKind::Internal) {
            if (slot.kind() == SlotKind::Internal) {
                // Internal + Internal. With unique-Internal at the source
                // (at most one Internal per routing byte), the destination
                // subtree here is always the private split node this copy
                // just built from two earlier duplicate leaves. Absorb
                // those leaves into a private path-copy of the SOURCE
                // subtree (A5; no post-publish reinsert window).
                ActiveDupOrphans collected;
                activeCollectOrphanLeaves(
                    static_cast<const N *>(cur.decodeInternal()), collected);
                assert(collected.count <= 2 &&
                       "copy-created split node should hold two leaves");
                N *root = activeOrphanInsertClone(
                    static_cast<const N *>(slot.decodeInternal()),
                    collected.items[0].key, collected.items[0].value,
                    level + 1, poolAllocator);
                for (uint32_t oi = 1; oi < collected.count; ++oi) {
                    root = activeInsertPrivateClone(
                        root, collected.items[oi].key,
                        collected.items[oi].value, level + 1, poolAllocator);
                }
                storeSlotRelaxed(*dstSlot,
                                 InlineChildSlot::encodeInternal(root));
                return;
            }
            // The byte already leads to a subtree: absorb the stray
            // duplicate leaf into a private path-copy of that subtree NOW,
            // so it is reachable from the replacement at publish time (A5;
            // no post-publish reinsert window).
            const InlineLeaf lf = slot.decodeInlineLeaf();
            storeSlotRelaxed(
                *dstSlot,
                InlineChildSlot::encodeInternal(
                    activeOrphanInsertClone(
                        static_cast<const N *>(cur.decodeInternal()),
                        lf.key, lf.value, level + 1, poolAllocator)));
            return;
        }
        if (slot.kind() == SlotKind::Internal) {
            // The subtree supplies the byte's structure; the earlier leaf
            // is absorbed into its private path-copy as well.
            const InlineLeaf lf = cur.decodeInlineLeaf();
            storeSlotRelaxed(
                *dstSlot,
                InlineChildSlot::encodeInternal(
                    activeOrphanInsertClone(
                        static_cast<const N *>(slot.decodeInternal()),
                        lf.key, lf.value, level + 1, poolAllocator)));
            return;
        }
        // Leaf + Leaf: split them with their computed common prefix.
        const InlineLeaf a = cur.decodeInlineLeaf();
        const InlineLeaf b = slot.decodeInlineLeaf();
        if (a.key == b.key) {
            // Same full key (a scan-missed duplicate insert raced the grow):
            // keep the incoming value, do not compute an unbounded prefix.
            storeSlotRelaxed(*dstSlot, slot);
            return;
        }
        const Key8 ka = Key8::fromInt(a.key);
        const Key8 kb2 = Key8::fromInt(b.key);
        const uint32_t start = level + 1;
        uint32_t common = 0;
        while (start + common < Key8::length &&
               ka[start + common] == kb2[start + common]) ++common;
#ifdef CHAT_ARTPOOL_TESTING
        if (start + common >= Key8::length) {
            std::fprintf(stderr,
                "[SPLIT-OOB] site=grow-leafsplit level=%u keyA=%016llx keyB=%016llx\n",
                level, (unsigned long long)ka.toInt(),
                (unsigned long long)kb2.toInt());
            std::abort();
        }
#endif
        N *n4 = activeConstructNode(
            detail::startLevel3AsN16Flag() && start + common == 3
                ? NTypes::N16
                : NTypes::N4,
            &ka.data[start], common, poolAllocator);
        activeNodeInsert(n4, ka[start + common], cur);
        activeNodeInsert(n4, kb2[start + common], slot);
        storeSlotRelaxed(*dstSlot, InlineChildSlot::encodeInternal(n4));
    }

    inline void activeCopyForGrow(const N *src, N *dst, uint32_t level,
                                  const PoolAllocator &poolAllocator,
                                  ActiveDupOrphans &orphans) {
        switch (src->getType()) {
            case NTypes::N4: {
                const N4 *n = static_cast<const N4 *>(src);
                const uint32_t c = n->countLoadRelaxed();
                const uint32_t bound = c > 4 ? 4 : c;
                for (uint8_t i = 0; i < bound; ++i) {
                    const InlineChildSlot slot = loadSlotRelaxed(n->children[i]);
                    if (slot.kind() == SlotKind::InlineLeaf ||
                        slot.kind() == SlotKind::Internal) {
                        activeInsertForGrow(dst, n->keys[i], slot, level,
                                            poolAllocator, orphans);
#ifdef CHAT_DEBUG_LOSS
                    } else {
                        std::fprintf(stderr,
                            "[COPY-SKIP-N4] i=%d kind=%d\n",
                            (int)i, (int)slot.kind());
#endif
                    }
                }
                return;
            }
            case NTypes::N16: {
                const N16 *n = static_cast<const N16 *>(src);
                const uint32_t c = n->countLoadRelaxed();
                const uint32_t bound = c > 16 ? 16 : c;
                for (uint8_t i = 0; i < bound; ++i) {
                    const InlineChildSlot slot = loadSlotRelaxed(n->children[i]);
                    if (slot.kind() == SlotKind::InlineLeaf ||
                        slot.kind() == SlotKind::Internal) {
                        activeInsertForGrow(dst, N16::flipSign(n->keys[i]),
                                            slot, level, poolAllocator,
                                            orphans);
#ifdef CHAT_DEBUG_LOSS
                    } else {
                        std::fprintf(stderr,
                            "[COPY-SKIP-N16] i=%d kind=%d\n",
                            (int)i, (int)slot.kind());
#endif
                    }
                }
                return;
            }
            case NTypes::N48: {
                const N48 *n = static_cast<const N48 *>(src);
                for (unsigned b = 0; b < 256; ++b) {
                    const uint8_t idx = n->childIndex[b];
                    if (idx == N48::emptyMarker || idx == 49) continue;
                    const InlineChildSlot slot =
                        loadSlotRelaxed(n->children[idx]);
                    if (slot.kind() == SlotKind::InlineLeaf ||
                        slot.kind() == SlotKind::Internal) {
                        activeNodeInsert(dst, static_cast<uint8_t>(b), slot);
                    }
                }
                return;
            }
            case NTypes::N256:
                return;  // unreachable: N256 is never full
        }
        assert(false);
    }

    inline N *activeGrowInteriorNode(N *node, uint8_t key, InlineChildSlot val,
                                    uint32_t level,
                                    const PoolAllocator &poolAllocator,
                                    ActiveDupOrphans &orphans) {
        switch (node->getType()) {
            case NTypes::N4: {
                N4 *n = static_cast<N4 *>(node);
                mbdSplit();
                N *big = activeConstructNode(NTypes::N16, n->getPrefix(),
                                            n->getPrefixLength(), poolAllocator);
                activeCopyForGrow(n, big, level, poolAllocator, orphans);
                // The triggering key can collide with copied content: the
                // claimant scan may have missed an existing byte (the
                // duplicate race). A blind ->insert() would overwrite the
                // copied entry (or, for N48/N256, orphan a whole subtree).
                activeInsertForGrow(big, key, val, level, poolAllocator,
                                    orphans);
                return big;
            }
            case NTypes::N16: {
                N16 *n = static_cast<N16 *>(node);
                mbdSplit();
                N *big = activeConstructNode(NTypes::N48, n->getPrefix(),
                                            n->getPrefixLength(), poolAllocator);
                activeCopyForGrow(n, big, level, poolAllocator, orphans);
                // The triggering key can collide with copied content: the
                // claimant scan may have missed an existing byte (the
                // duplicate race). A blind ->insert() would overwrite the
                // copied entry (or, for N48/N256, orphan a whole subtree).
                activeInsertForGrow(big, key, val, level, poolAllocator,
                                    orphans);
                return big;
            }
            case NTypes::N48: {
                N48 *n = static_cast<N48 *>(node);
                mbdSplit();
                N *big = activeConstructNode(NTypes::N256, n->getPrefix(),
                                            n->getPrefixLength(), poolAllocator);
                activeCopyForGrow(n, big, level, poolAllocator, orphans);
                // The triggering key can collide with copied content: the
                // claimant scan may have missed an existing byte (the
                // duplicate race). A blind ->insert() would overwrite the
                // copied entry (or, for N48/N256, orphan a whole subtree).
                activeInsertForGrow(big, key, val, level, poolAllocator,
                                    orphans);
                return big;
            }
            case NTypes::N256:
                return node;  // unreachable: N256 is never full
        }
        assert(false);
        __builtin_unreachable();
    }

    inline InlineChildSlot *activeSlotAt(N *node, uint8_t idx) {
        switch (node->getType()) {
            case NTypes::N4:
                return &static_cast<N4 *>(node)->children[idx];
            case NTypes::N16:
                return &static_cast<N16 *>(node)->children[idx];
            case NTypes::N48:
                return &static_cast<N48 *>(node)->children[idx];
            case NTypes::N256:
                return &static_cast<N256 *>(node)->children[idx];
        }
        assert(false);
        __builtin_unreachable();
    }

    // D4 freeze-and-drain (grow SMO only, under the node write lock):
    // freeze new admissions on the packed word, then wait until every
    // already-admitted mutation is fully published, so the copy that
    // follows sees every reader-visible entry (CSP-L). N4/N16 claims are
    // commit-anyway, so draining means waiting for publication of every
    // claimed slot. N48 claims are per-byte sentinels whose owners recheck
    // the node version after claiming and always resolve (publish or
    // retract), so draining means waiting out live sentinels. Upserts and
    // lock-free leaf splits register on the inflight bits; draining ends
    // when the registrations reach zero.
    inline void activeFreezeAndDrain(N *node) {
#ifdef CHAT_CSP_DISABLE
        (void)node;  // P3 unsafe upper bound: no freeze, no drain.
        return;
#else
        const NTypes t = node->getType();
        if (t == NTypes::N256) return;  // grow from N256 is unreachable
        node->freezeAdmissions();
        if (t == NTypes::N48) {
            N48 *n = static_cast<N48 *>(node);
            for (unsigned b = 0; b < 256; ++b) {
                while (std::atomic_ref<const uint8_t>(n->childIndex[b])
                           .load(std::memory_order_acquire) == 49) {
                    _mm_pause();
                }
            }
        } else {
            const uint32_t cap = (t == NTypes::N4) ? 4u : 16u;
            const uint32_t cnt = node->countLoadRelaxed();
            const uint32_t c = cnt > cap ? cap : cnt;
            for (uint32_t i = 0; i < c; ++i) {
                InlineChildSlot *s =
                    activeSlotAt(node, static_cast<uint8_t>(i));
                for (;;) {
                    const InlineChildSlot snap = loadSlotRelaxed(*s);
                    if (snap.kind() == SlotKind::InlineLeaf ||
                        snap.kind() == SlotKind::Internal) {
                        break;
                    }
                    _mm_pause();
                }
            }
        }
        while (!node->admissionsInflightZero()) {
            _mm_pause();
        }
        // Acquire barrier pairing the writers release publications and
        // release deregistrations: the copy that follows sees every
        // store that preceded them.
        std::atomic_thread_fence(std::memory_order_acquire);
#endif  // CHAT_CSP_DISABLE
#ifdef CHAT_DEBUG_LOSS
        if (t != NTypes::N48) {
            const uint32_t cap2 = (t == NTypes::N4) ? 4u : 16u;
            const uint32_t cnt2 = node->countLoadRelaxed();
            const uint32_t c2 = cnt2 > cap2 ? cap2 : cnt2;
            for (uint32_t i = 0; i < c2; ++i) {
                const InlineChildSlot snap =
                    loadSlotRelaxed(*activeSlotAt(node, static_cast<uint8_t>(i)));
                if (snap.kind() != SlotKind::InlineLeaf &&
                    snap.kind() != SlotKind::Internal) {
                    std::fprintf(stderr,
                        "[DRAIN-FAIL] t=%d i=%u cnt=%u kind=%d\n",
                        (int)t, i, cnt2, (int)snap.kind());
                }
            }
        }
#endif
    }

    inline bool activeGrowOlcParent(N *node, uint64_t v, N *parentNode,
                                   uint64_t parentVersion, uint8_t parentKey,
                                   InlineChildSlot *parentSlot, uint8_t nodeKey,
                                   uint64_t key, Value value,
                                   uint32_t level,
                                   const PoolAllocator &poolAllocator,
                                   bool &needRestart, ActiveDupOrphans &orphans) {
        parentNode->upgradeToWriteLockOrRestart(parentVersion, needRestart);
        if (needRestart) return false;
        detail::WriteUnlockGuard parentGuard(parentNode);

        node->upgradeToWriteLockOrRestart(v, needRestart);
        if (needRestart) return false;  // parentGuard unwinds the parent lock
        detail::WriteUnlockGuard nodeGuard(node);
        ARTPOOL_TEST_HOOK(
            ARTPOOL_OLC::testing::HookPoint::kGrowAfterLock);
        detail::activeFreezeAndDrain(node);

        N *bigger = detail::activeGrowInteriorNode(node, nodeKey,
                                            InlineChildSlot::encodeInlineLeaf(key, value),
                                            level, poolAllocator, orphans);
        ARTPOOL_TEST_HOOK(
            ARTPOOL_OLC::testing::HookPoint::kGrowAfterCopy);
        // Publish at the exact parent slot: with positional byte
        // duplicates the parent may hold the same byte at several
        // positions, and a by-byte N::change rewrites the FIRST match,
        // which is not necessarily the slot this subtree occupies.
        if (parentSlot != nullptr) {
            storeSlotRelaxed(*parentSlot,
                             InlineChildSlot::encodeInternal(bigger));
        } else {
            N::change(parentNode, parentKey,
                      InlineChildSlot::encodeInternal(bigger));
        }
        parentNode->writeUnlock();
        parentGuard.dismiss();
        node->writeUnlockObsolete();
        nodeGuard.dismiss();
        return true;
    }

    inline void activeNodeInsert(N *node, uint8_t key, InlineChildSlot slot) {
#ifdef CHAT_ARTPOOL_TESTING
        if (slot.kind() == SlotKind::InlineLeaf &&
            slot.decodeInlineLeaf().key == 0) {
            testing::noteKeyWrite(7, node, nullptr, key, 0,
                                  slot.decodeInlineLeaf().value);
        }
        if (slot.kind() == SlotKind::Internal) {
            testing::noteLinkWrite(15, node, nullptr, key,
                                   slot.decodeInternal());
        }
#endif
        switch (node->getType()) {
            case NTypes::N4:
                static_cast<N4 *>(node)->insert(key, slot);
                return;
            case NTypes::N16:
                static_cast<N16 *>(node)->insert(key, slot);
                return;
            case NTypes::N48:
                static_cast<N48 *>(node)->insert(key, slot);
                return;
            case NTypes::N256:
                static_cast<N256 *>(node)->insert(key, slot);
                return;
        }
        assert(false);
        __builtin_unreachable();
    }

    inline bool activeGrowCas(N *node, uint64_t v, InlineChildSlot *parentSlotPtr,
                             uint8_t nodeKey, uint64_t key, Value value,
                             uint32_t level,
                             const PoolAllocator &poolAllocator,
                             bool &needRestart, ActiveDupOrphans &orphans) {
        node->upgradeToWriteLockOrRestart(v, needRestart);
        if (needRestart) return false;
        detail::WriteUnlockGuard nodeGuard(node);
        ARTPOOL_TEST_HOOK(
            ARTPOOL_OLC::testing::HookPoint::kGrowAfterLock);
        detail::activeFreezeAndDrain(node);
        N *bigger = detail::activeGrowInteriorNode(node, nodeKey,
                                            InlineChildSlot::encodeInlineLeaf(key, value),
                                            level, poolAllocator, orphans);
        ARTPOOL_TEST_HOOK(
            ARTPOOL_OLC::testing::HookPoint::kGrowAfterCopy);
        InlineChildSlot expected = InlineChildSlot::encodeInternal(node);
        if (!slotCas(*parentSlotPtr, expected,
                            InlineChildSlot::encodeInternal(bigger))) {
            // Defensive abort (unreachable by analysis: holding the node
            // lock means nobody can republish the parent slot): undo the
            // freeze so the live node keeps admitting mutations.
            node->unfreezeAdmissions();
            needRestart = true;  // nodeGuard unwinds the node lock
            return false;
        }
#ifdef CHAT_ARTPOOL_TESTING
        testing::noteLinkWrite(10, nullptr, parentSlotPtr, nodeKey, bigger);
#endif
        node->writeUnlockObsolete();
        nodeGuard.dismiss();
        return true;
    }

    inline bool activePrefixSplitOlcParent(
            N *node, uint64_t v, N *parentNode, uint64_t parentVersion,
            uint8_t parentKey, InlineChildSlot *parentSlot, const Key8 &k,
            uint32_t level, uint32_t nextLevel,
            uint8_t nonMatchingKey, const Prefix &remainingPrefix,
            uint64_t key, Value value, const PoolAllocator &poolAllocator,
            bool &needRestart) {
        parentNode->upgradeToWriteLockOrRestart(parentVersion, needRestart);
        if (needRestart) return false;
        detail::WriteUnlockGuard parentGuard(parentNode);

        node->upgradeToWriteLockOrRestart(v, needRestart);
        if (needRestart) return false;  // parentGuard unwinds the parent lock
        detail::WriteUnlockGuard nodeGuard(node);
        ARTPOOL_TEST_HOOK(
            ARTPOOL_OLC::testing::HookPoint::kPrefixSplitAfterLock);
        N *newNode = detail::activeConstructNode(
            detail::startLevel3AsN16Flag() && nextLevel == 3 ? NTypes::N16
                                                             : NTypes::N4,
            node->getPrefix(), nextLevel - level, poolAllocator);
        detail::activeNodeInsert(newNode, k[nextLevel],
                                InlineChildSlot::encodeInlineLeaf(key, value));
        detail::activeNodeInsert(newNode, nonMatchingKey,
                                InlineChildSlot::encodeInternal(node));
        // Same positional-duplicate rule as grow: publish at the exact
        // parent slot, never by byte.
        if (parentSlot != nullptr) {
            storeSlotRelaxed(*parentSlot,
                             InlineChildSlot::encodeInternal(newNode));
#ifdef CHAT_ARTPOOL_TESTING
            testing::noteLinkWrite(11, parentNode, parentSlot, parentKey,
                                   newNode);
#endif
        } else {
            N::change(parentNode, parentKey,
                      InlineChildSlot::encodeInternal(newNode));
        }
        parentNode->writeUnlock();
        parentGuard.dismiss();

        node->setPrefix(remainingPrefix,
                        node->getPrefixLength() - ((nextLevel - level) + 1));
        node->writeUnlock();
        nodeGuard.dismiss();
        return true;
    }

    inline bool activePrefixSplitCas(N *node, uint64_t v,
                                    InlineChildSlot *parentSlotPtr, const Key8 &k,
                                    uint32_t level, uint32_t nextLevel,
                                    uint8_t nonMatchingKey,
                                    const Prefix &remainingPrefix,
                                    uint64_t key, Value value,
                                    const PoolAllocator &poolAllocator,
                                    bool &needRestart) {
        node->upgradeToWriteLockOrRestart(v, needRestart);
        if (needRestart) return false;
        detail::WriteUnlockGuard nodeGuard(node);
        ARTPOOL_TEST_HOOK(
            ARTPOOL_OLC::testing::HookPoint::kPrefixSplitAfterLock);
        N *newNode = detail::activeConstructNode(
            detail::startLevel3AsN16Flag() && nextLevel == 3 ? NTypes::N16
                                                             : NTypes::N4,
            node->getPrefix(), nextLevel - level, poolAllocator);
        detail::activeNodeInsert(newNode, k[nextLevel],
                                InlineChildSlot::encodeInlineLeaf(key, value));
        detail::activeNodeInsert(newNode, nonMatchingKey,
                                InlineChildSlot::encodeInternal(node));
        InlineChildSlot expected = InlineChildSlot::encodeInternal(node);
        if (!slotCas(*parentSlotPtr, expected,
                            InlineChildSlot::encodeInternal(newNode))) {
            needRestart = true;  // nodeGuard unwinds the node lock
            return false;
        }
#ifdef CHAT_ARTPOOL_TESTING
        testing::noteLinkWrite(11, nullptr, parentSlotPtr, 0xFF, newNode);
#endif
        node->setPrefix(remainingPrefix,
                        node->getPrefixLength() - ((nextLevel - level) + 1));
        node->writeUnlock();
        nodeGuard.dismiss();
        return true;
    }

    inline bool activeGrowPublish(N *node, uint64_t v, N *parentNode,
                                 uint64_t parentVersion, uint8_t parentKey,
                                 InlineChildSlot *parentSlot, uint8_t nodeKey,
                                 uint64_t key, Value value, uint32_t level,
                                 const PoolAllocator &poolAllocator,
                                 bool &needRestart,
                                 ActiveDupOrphans &orphans) {
        if (parentNode != nullptr && detail::activeIsLockFreeN256(parentNode)) {
            return activeGrowCas(node, v, parentSlot, nodeKey, key, value,
                                level, poolAllocator, needRestart, orphans);
        }
        return activeGrowOlcParent(node, v, parentNode, parentVersion,
                                   parentKey, parentSlot, nodeKey, key, value,
                                   level, poolAllocator, needRestart, orphans);
    }

    inline bool activePrefixSplitPublish(
            N *node, uint64_t v, N *parentNode, uint64_t parentVersion,
            uint8_t parentKey, InlineChildSlot *parentSlot, const Key8 &k,
            uint32_t level, uint32_t nextLevel, uint8_t nonMatchingKey,
            const Prefix &remainingPrefix, uint64_t key, Value value,
            const PoolAllocator &poolAllocator, bool &needRestart) {
        if (parentNode != nullptr && detail::activeIsLockFreeN256(parentNode)) {
            return activePrefixSplitCas(node, v, parentSlot, k, level, nextLevel,
                                       nonMatchingKey, remainingPrefix, key, value,
                                       poolAllocator, needRestart);
        }
        return activePrefixSplitOlcParent(node, v, parentNode, parentVersion,
                                         parentKey, parentSlot, k, level,
                                         nextLevel, nonMatchingKey,
                                         remainingPrefix, key, value,
                                         poolAllocator, needRestart);
    }

    }  // namespace detail

    void Tree::insertActiveNoInline(std::uint64_t key, Value value) {
        insertActive(key, value);
    }

    __attribute__((always_inline))
    void Tree::insertActive(std::uint64_t key, Value value) {
        detail::startLevel3AsN16Flag() = callbacks_.startLevel3AsN16;
        const Key8 k = Key8::fromInt(key);
        int restartCount = 0;
    restart:
        if (restartCount++) {
            mbdRestart();
            detail::retryBackoff(restartCount);
        }
        bool needRestart = false;
        N *node = nullptr;
        N *nextNode = root_;
        N *parentNode = nullptr;
        InlineChildSlot *parentSlot = nullptr;
        uint8_t parentKey = 0, nodeKey = 0;
        uint64_t parentVersion = 0;
        uint32_t level = 0;

        // Parent version is read lazily (only on SMO paths): the OLC-parent
        // publish helpers validate it with their upgrade CAS anyway, so the
        // per-level pre-read is pure overhead on the hot traversal.
        auto parentVersionForSmo = [&]() -> bool {
            if (parentNode != nullptr &&
                !detail::activeIsLockFreeN256(parentNode)) {
                bool nr = false;
                parentVersion = parentNode->readLockOrRestart(nr);
                if (nr) return false;
            }
            return true;
        };
        if (flatAnchorBase_ != nullptr && k[0] < 128) {
            // Pool skeleton (one-byte invariant layer): L1 branch resolution
            // is arithmetic, no table load.
            nextNode = const_cast<N256 *>(flatAnchorBase_) + k[0];
            level = 1;
        } else if (directNodes_ != nullptr && k[0] < 128) {
            N *anchor =
                directNodes_[(static_cast<std::uint16_t>(k[0]) << 8) | k[1]]
                    .load(std::memory_order_acquire);
            if (anchor != nullptr) {
                nextNode = anchor;
                level = 2;
            }
        }

        while (true) {
            parentNode = node;
            parentKey = nodeKey;
            node = nextNode;

            const NTypes nodeType = node->getType();
            // ---- lock-free class: prefix-free N256 (same as V2) ----
            if (nodeType == NTypes::N256 && node->getPrefixLength() == 0) {
                // Same parent-link freshness rule as the N4/N16 branch: a
                // stale arrival here (from a concurrent re-parent) must be
                // restarted before we descend any further, since every hop
                // below is computed from the carried level.
                if (detail::activeIncomingEdgeStale(parentSlot, node)) {
                    goto restart;
                }
                const uint8_t kb = k[level];
                InlineChildSlot *slotPtr =
                    &static_cast<N256 *>(node)->children[kb];
                InlineChildSlot slot = loadSlotAtomic(*slotPtr);
                for (;;) {

                    if (slot.kind() == SlotKind::Null) {
                        InlineChildSlot expected = InlineChildSlot::null();
                        if (slotCas(*slotPtr, expected,
                                           InlineChildSlot::encodeInlineLeaf(key, value))) {
#ifdef CHAT_ARTPOOL_TESTING
                            if (key == 0) {
                                testing::noteKeyWrite(1, node, slotPtr, kb, key, value);
                            }
#endif
                            mbdLocked();
                            mbdLockExactCount();
                            static_cast<N256 *>(node)->exactCount.fetch_add(
                                1, std::memory_order_relaxed);
                            return;
                        }
                        mbdCasRetry();
                        slot = expected;
                        continue;
                    }
                    if (slot.kind() == SlotKind::InlineLeaf) {
                        const InlineLeaf leaf = slot.decodeInlineLeaf();
                        if (leaf.key == key) {
                            InlineChildSlot expected = slot;
                            if (slotCas(*slotPtr, expected,
                                               InlineChildSlot::encodeInlineLeaf(key, value))) {
#ifdef CHAT_ARTPOOL_TESTING
                                if (key == 0) {
                                    testing::noteKeyWrite(2, node, slotPtr, kb, key, value);
                                }
#endif
                                return;
                            }
                            slot = expected;
                            continue;
                        }
                        const uint32_t lvl = level + 1;
                        const Key8 leafKey = Key8::fromInt(leaf.key);
                        uint32_t prefixLength = 0;
                        while (lvl + prefixLength < Key8::length &&
                               leafKey[lvl + prefixLength] == k[lvl + prefixLength]) {
                            prefixLength++;
                        }
                        #ifdef CHAT_ARTPOOL_TESTING
                        if (lvl + prefixLength >= Key8::length) {
                            std::fprintf(stderr,
                                "[SPLIT-OOB] site=leafsplit-24sp lvl=%u existKey=%016llx newKey=%016llx nodeType=%d\n",
                                lvl, (unsigned long long)leaf.key,
                                (unsigned long long)key,
                                static_cast<int>(node->getType()));
                            std::abort();
                        }
                        #endif
                        N *n4 = detail::activeConstructNode(
                            detail::startLevel3AsN16Flag() &&
                                    lvl + prefixLength == 3
                                ? NTypes::N16
                                : NTypes::N4,
                            &k.data[lvl], prefixLength,
                            PoolAllocator{callbacks_.context, callbacks_.allocate});
                        detail::activeNodeInsert(
                            n4, k[lvl + prefixLength],
                            InlineChildSlot::encodeInlineLeaf(key, value));
                        detail::activeNodeInsert(n4, leafKey[lvl + prefixLength], slot);
                        InlineChildSlot expected = slot;
                        if (slotCas(*slotPtr, expected,
                                           InlineChildSlot::encodeInternal(n4))) {
#ifdef CHAT_ARTPOOL_TESTING
                            if (key == 0) {
                                testing::noteKeyWrite(3, node, slotPtr, kb, key, value);
                            }
                            testing::noteLinkWrite(12, node, slotPtr, kb, n4);
#endif
                            return;
                        }
                        slot = expected;
                        continue;
                    }
                    // Internal: descend.
                    parentSlot = slotPtr;
                    nextNode = static_cast<N *>(slot.decodeInternal());
                    nodeKey = kb;
                    level++;
                    break;
                }
                continue;
            }

            // ---- interior N4 / N16: optimistic append protocol ----
            if (nodeType == NTypes::N4 || nodeType == NTypes::N16) {
                auto v = node->readLockOrRestart(needRestart);
                if (needRestart) goto restart;
                // A prefix split can re-parent this node under a fresh
                // intermediate WITHOUT marking it obsolete: the level we
                // carry from the parent-slot read would then be stale.
                // Re-read the parent slot and confirm it still points at
                // this node. This check must cover every parent type, not
                // only lock-free N256: for OLC parents the re-parenting
                // split changes the parent slot under the parent write lock,
                // which the child-side version read alone never observes.
                if (detail::activeIncomingEdgeStale(parentSlot, node)) {
                    goto restart;
                }
                uint32_t nextLevel = level;
                uint8_t nonMatchingKey;
                Prefix remainingPrefix;
                auto res = checkPrefixPessimistic(node, k, nextLevel, nonMatchingKey,
                                                  remainingPrefix, needRestart);
                if (needRestart) goto restart;
                if (res == CheckPrefixPessimisticResult::NoMatch) {
                    if (!parentVersionForSmo()) goto restart;
                    if (detail::activePrefixSplitPublish(
                            node, v, parentNode, parentVersion, parentKey, parentSlot,
                            k, level, nextLevel, nonMatchingKey, remainingPrefix,
                            key, value,
                            PoolAllocator{callbacks_.context, callbacks_.allocate},
                            needRestart)) {
                        return;
                    }
                    goto restart;
                }
                level = nextLevel;
                const uint8_t kb = k[level];

                const bool isN4 = nodeType == NTypes::N4;
                const uint8_t cap = isN4 ? 4 : 16;
                const uint8_t fk = isN4 ? kb : N16::flipSign(kb);
                // The count can be over-bumped past capacity by racing
                // fetch_add claims that lost the capacity race and went to
                // grow without publishing; clamp the scan bound to the
                // physical arrays.
                const uint32_t rawC = isN4
                    ? static_cast<N4 *>(node)->countLoadRelaxed()
                    : static_cast<N16 *>(node)->countLoadRelaxed();
                const uint32_t c = rawC > cap ? cap : rawC;
                // Duplicate-byte tolerant scan (CSP-L): one unified helper
                // with N16 SIMD prefilter; authority order is unchanged
                // (last full-key leaf, then first internal, then first leaf).
                const detail::SmallNodeScan scan = isN4
                    ? detail::scanSmallNode<true>(node, fk, key)
                    : detail::scanSmallNode<false>(node, fk, key);
                const int foundIdx = scan.fullKeyLeafIdx >= 0
                        ? scan.fullKeyLeafIdx
                        : scan.firstInternalIdx >= 0 ? scan.firstInternalIdx
                                                     : scan.firstLeafIdx;

                if (foundIdx >= 0) {
                    InlineChildSlot *slotPtr = isN4
                        ? &static_cast<N4 *>(node)->children[foundIdx]
                        : &static_cast<N16 *>(node)->children[foundIdx];
                    InlineChildSlot slot = loadSlotRelaxed(*slotPtr);
                    SlotKind sk = slot.kind();
                    if (__builtin_expect(sk != SlotKind::InlineLeaf &&
                                             sk != SlotKind::Internal,
                                         0)) {
                        // Null (claim not yet published, or a retracted
                        // duplicate) or Malformed (torn in-flight publish /
                        // tag-first SMO store): wait briefly; a persistent
                        // Null means the position was retracted and its key
                        // moved to a lower duplicate, so re-traverse.
                        int spins = 0;
                        do {
                            if (++spins > 100000) goto restart;
                            _mm_pause();
                            slot = loadSlotRelaxed(*slotPtr);
                            sk = slot.kind();
                        } while (sk != SlotKind::InlineLeaf &&
                                 sk != SlotKind::Internal);
                    }
                    // Validate the optimistic read BEFORE classifying or
                    // decoding the slot: a concurrent leaf split publishes
                    // the replacement slot with storeSlotRelaxed (tag word
                    // first), so an unvalidated pair can tear as
                    // {Internal tag, stale second word} and decodeInternal
                    // would dereference a wild pointer. The version check
                    // turns the torn snapshot into a restart instead
                    // (InlineChildSlot.h reader discipline).
                    node->checkOrRestart(v, needRestart);
                    if (needRestart) goto restart;
                    // The scan may have matched a keys[] entry that a
                    // concurrent lock-free append was still publishing
                    // (keys[] is stored AFTER the slot): re-verify the byte
                    // before acting on this slot, otherwise a garbage match
                    // would split or upsert the WRONG byte (the in-flight
                    // appender owns this position).
                    const uint8_t curByte = isN4
                        ? static_cast<N4 *>(node)->keys[foundIdx]
                        : static_cast<N16 *>(node)->keys[foundIdx];
                    if (curByte != fk) goto restart;
                    if (slot.kind() == SlotKind::Internal) {
                        parentSlot = slotPtr;
                        nextNode = static_cast<N *>(slot.decodeInternal());
                        nodeKey = kb;
                        level++;
                        continue;
                    }
                    const InlineLeaf leaf = slot.decodeInlineLeaf();
                    if (leaf.key == key) {
                        // D4: register so a concurrent grow drains us
                        // before copying; the published value is then
                        // guaranteed to be copied (CSP-L). The whole
                        // 16-byte slot is the upsert unit; the leaf first
                        // word never changes.
                        if (!node->registerMutationAdmission()) goto restart;
                        ARTPOOL_TEST_HOOK(
                            ARTPOOL_OLC::testing::HookPoint::kUpsertBeforeCas);
                        InlineChildSlot expected = slot;
                        if (!slotCas(*slotPtr, expected,
                                            InlineChildSlot::encodeInlineLeaf(key, value))) {
                            node->deregisterMutationAdmission();
                            goto restart;
                        }
#ifdef CHAT_ARTPOOL_TESTING
                        if (key == 0) {
                            testing::noteKeyWrite(4, node, slotPtr, kb, key, value);
                        }
#endif
                        node->deregisterMutationAdmission();
                        // CSP-L: the registration lease obliges a grow to
                        // drain us before copying, so the published value
                        // is guaranteed to be copied; no post-check.
                        return;
                    }
                    // Leaf-collision split: SMO, keep the node lock and
                    // publish with a version-bumped store (readers validate).
                    node->upgradeToWriteLockOrRestart(v, needRestart);
                    if (needRestart) goto restart;
                    detail::WriteUnlockGuard nodeGuard(node);
                    ARTPOOL_TEST_HOOK(
                        ARTPOOL_OLC::testing::HookPoint::kLeafSplitAfterLock);
                    // I3 unique-Internal: under the node lock, rescan every
                    // same-byte position. If another position already leads to
                    // an Internal subtree, descend into it (the child prefix
                    // check on the next loop iteration places this key
                    // correctly) instead of publishing a second Internal for
                    // the same byte. Internals are only created under this
                    // lock, so the rescan plus the CAS below is airtight; the
                    // pre-lock count bound c is fine because appends only
                    // publish leaves.
                    {
                        int internalIdx = -1;
                        for (uint32_t i2 = 0; i2 < c; ++i2) {
                            const uint8_t b2 = isN4
                                ? static_cast<N4 *>(node)->keys[i2]
                                : static_cast<N16 *>(node)->keys[i2];
                            if (b2 != fk) continue;
                            InlineChildSlot *s2Ptr = isN4
                                ? &static_cast<N4 *>(node)->children[i2]
                                : &static_cast<N16 *>(node)->children[i2];
                            if (loadSlotRelaxed(*s2Ptr).kind() ==
                                SlotKind::Internal) {
                                internalIdx = static_cast<int>(i2);
                                break;
                            }
                        }
                        if (internalIdx >= 0) {
                            InlineChildSlot *s2Ptr = isN4
                                ? &static_cast<N4 *>(node)->children[internalIdx]
                                : &static_cast<N16 *>(node)->children[internalIdx];
                            parentSlot = s2Ptr;
                            nextNode = static_cast<N *>(
                                loadSlotRelaxed(*s2Ptr).decodeInternal());
                            nodeKey = kb;
                            level++;
                            continue;  // nodeGuard releases the lock here
                        }
                    }
                    const uint32_t lvl = level + 1;
                    const Key8 leafKey = Key8::fromInt(leaf.key);
                    uint32_t prefixLength = 0;
                    while (lvl + prefixLength < Key8::length &&
                           leafKey[lvl + prefixLength] == k[lvl + prefixLength]) {
                        prefixLength++;
                    }
                    #ifdef CHAT_ARTPOOL_TESTING
                    if (lvl + prefixLength >= Key8::length) {
                        std::fprintf(stderr,
                            "[SPLIT-OOB] site=leafsplit-20sp-a lvl=%u existKey=%016llx newKey=%016llx nodeType=%d\n",
                            lvl, (unsigned long long)leaf.key,
                            (unsigned long long)key,
                            static_cast<int>(node->getType()));
                        std::abort();
                    }
                    #endif
                    N *n4 = detail::activeConstructNode(
                        detail::startLevel3AsN16Flag() &&
                                lvl + prefixLength == 3
                            ? NTypes::N16
                            : NTypes::N4,
                        &k.data[lvl], prefixLength,
                        PoolAllocator{callbacks_.context, callbacks_.allocate});
                    detail::activeNodeInsert(
                        n4, k[lvl + prefixLength],
                        InlineChildSlot::encodeInlineLeaf(key, value));
                    detail::activeNodeInsert(n4, leafKey[lvl + prefixLength], slot);
                    // Publish with a whole-slot CAS, not N::change: the node
                    // write lock cannot serialize against lock-free upserts
                    // on this slot, and N::change would also rescan keys[]
                    // whose tail entries may still be mid-publish. On a lost
                    // race the guard releases the lock and we re-traverse.
                    InlineChildSlot expected = slot;
                    if (!slotCas(
                            *slotPtr, expected,
                            InlineChildSlot::encodeInternal(n4))) {
                        goto restart;
                    }
#ifdef CHAT_ARTPOOL_TESTING
                    if (key == 0) {
                        testing::noteKeyWrite(6, node, slotPtr, kb, key, value);
                    }
                    testing::noteLinkWrite(13, node, slotPtr, kb, n4);
#endif
                    node->writeUnlock();
                    nodeGuard.dismiss();
                    return;
                }

                // append path: unique index from fetch_add, then ordered
                // plain stores (value word, tag|key word, key byte).
                if (c >= cap) {
                    if (!parentVersionForSmo()) goto restart;
                    detail::ActiveDupOrphans orphans;
                    if (detail::activeGrowPublish(
                            node, v, parentNode, parentVersion, parentKey,
                            parentSlot, kb, key, value, level,
                            PoolAllocator{callbacks_.context, callbacks_.allocate},
                            needRestart, orphans)) {
                        for (std::uint32_t oi = 0; oi < orphans.count; ++oi) {
                            #ifdef CHAT_DEBUG_LOSS
                                std::fprintf(stderr, "[ORPHAN] key=%016lx\n",
                                    (unsigned long)orphans.items[oi].key);
                            #endif
                            insertActiveNoInline(orphans.items[oi].key,
                                         orphans.items[oi].value);
                        }
                        return;
                    }
                    goto restart;
                }
                // D4 admission: the claim atomically checks the frozen
                // bit, so a grow freeze is totally ordered with every
                // claim (CSP-L).
                // Re-validate the node version before using the
                // prefix-derived level for a new entry: a prefix split
                // racing the entry-level prefix check could otherwise
                // leave this append filed under a stale byte. After this
                // point a split is safe (it preserves the absolute fanout
                // position and never moves entries), so this single check
                // closes the window without any drain.
                node->checkOrRestart(v, needRestart);
                if (needRestart) goto restart;
                uint32_t idx;
                ARTPOOL_TEST_HOOK(
                    ARTPOOL_OLC::testing::HookPoint::kAppendBeforeClaim);
                if (!node->claimAppendAdmission(idx)) {
#ifdef CHAT_DEBUG_LOSS
                    std::fprintf(stderr, "[FROZEN-CLAIM]\n");
#endif
                    goto restart;
                }
                ARTPOOL_TEST_HOOK(
                    ARTPOOL_OLC::testing::HookPoint::kAppendAfterClaim);
                if (idx >= cap) {
                    // Lost the capacity race: grow now (the over-bumped
                    // count is harmless; content rules occupancy).
                    if (!parentVersionForSmo()) goto restart;
                    detail::ActiveDupOrphans orphans;
                    if (detail::activeGrowPublish(
                            node, v, parentNode, parentVersion, parentKey,
                            parentSlot, kb, key, value, level,
                            PoolAllocator{callbacks_.context, callbacks_.allocate},
                            needRestart, orphans)) {
                        for (std::uint32_t oi = 0; oi < orphans.count; ++oi) {
                            #ifdef CHAT_DEBUG_LOSS
                                std::fprintf(stderr, "[ORPHAN] key=%016lx\n",
                                    (unsigned long)orphans.items[oi].key);
                            #endif
                            insertActiveNoInline(orphans.items[oi].key,
                                         orphans.items[oi].value);
                        }
                        return;
                    }
                    goto restart;
                }
                InlineChildSlot *slotPtr = isN4
                    ? &static_cast<N4 *>(node)->children[idx]
                    : &static_cast<N16 *>(node)->children[idx];
                // Publish the key byte BEFORE the slot: any observer that
                // sees a fully published slot is then guaranteed to also see
                // the final keys[] entry (grow copies key off this ordering;
                // slot-first would let a copy pair a published slot with a
                // not-yet-written, garbage keys[] entry and misfile the
                // child under the garbage byte).
                if (isN4) {
                    static_cast<N4 *>(node)->keys[idx] = kb;
                } else {
                    static_cast<N16 *>(node)->keys[idx] = N16::flipSign(kb);
                }
                std::atomic_ref<std::uint64_t>(slotPtr->second)
                    .store(value, std::memory_order_relaxed);
                // Release publication (CSP-L): a successful admission is a
                // commit lease. The grow SMO freezes, then drains every
                // claimed slot before copying, so this publication is
                // guaranteed to stay reachable; the transitional CSP-S
                // fence and version post-check are no longer needed. The
                // acquire side of the pairing is the drain barrier.
                std::atomic_ref<std::uint64_t>(slotPtr->first)
                    .store(InlineChildSlot::encodeInlineLeaf(key, value).first,
                           std::memory_order_release);
#ifdef CHAT_ARTPOOL_TESTING
                if (key == 0) {
                    testing::noteKeyWrite(5, node, slotPtr, kb, key, value);
                }
#endif
                return;
            }

            // ---- N48: childIndex sentinel claim (unchanged) ----
            if (nodeType == NTypes::N48) {
                // Same parent-link freshness rule as the other branches.
                if (detail::activeIncomingEdgeStale(parentSlot, node)) {
                    goto restart;
                }
                ActiveFrame fr{parentNode, parentVersion, parentKey,
                                 parentSlot, nullptr, 0, level};
                switch (insertActiveN48(node, key, value, k, level,
                                                 fr)) {
                    case ActiveStep::Done:
                        return;
                    case ActiveStep::Restart:
                        goto restart;
                    case ActiveStep::Descend:
                        parentSlot = fr.parentSlot;
                        nextNode = fr.nextNode;
                        nodeKey = fr.nodeKey;
                        level = fr.level;
                        break;
                }
                continue;
            }

            // ---- prefixed N256: OLC ----
            {
                ActiveFrame fr{parentNode, parentVersion, parentKey,
                                 parentSlot, nullptr, 0, level};
                switch (insertActivePrefixedN256(node, key, value,
                                                          k, level, fr)) {
                    case ActiveStep::Done:
                        return;
                    case ActiveStep::Restart:
                        goto restart;
                    case ActiveStep::Descend:
                        parentSlot = fr.parentSlot;
                        nextNode = fr.nextNode;
                        nodeKey = fr.nodeKey;
                        level = fr.level;
                        break;
                }
                continue;
            }
        }
    }

    Tree::ActiveStep Tree::insertActiveN48(
        N *node, std::uint64_t key, Value value, const Key8 &k,
        std::uint32_t level, ActiveFrame &fr) {
        bool needRestart = false;
        auto readParentForSmo = [&]() -> bool {
            if (fr.parentNode != nullptr &&
                !detail::activeIsLockFreeN256(fr.parentNode)) {
                bool nr = false;
                fr.parentVersion = fr.parentNode->readLockOrRestart(nr);
                if (nr) return false;
            }
            return true;
        };
                ARTPOOL_TEST_HOOK(
                    ARTPOOL_OLC::testing::HookPoint::kN48AfterVersionRead);
                auto v = node->readLockOrRestart(needRestart);
                if (needRestart) return ActiveStep::Restart;

                // Same incoming-edge guard as the N4/N16 and lock-free N256
                // branches (its absence here was the third-class loss): a
                // prefix split can re-parent this N48 under a fresh
                // intermediate without touching this slot position. The
                // version read above passes on the POST-split version, so
                // without the edge check we would continue with a STALE
                // level and file a subtree whose prefix belongs to the old
                // frame (observed as an unreachable level-7/plen-2 node).
                // The env kill-switch exists ONLY for the regression test
                // to prove it catches the pre-fix bug.
                if (!testingEnvOnce("CHAT_TEST_DISABLE_N48_GUARD") &&
                    detail::activeIncomingEdgeStale(fr.parentSlot, node)) {
                    return ActiveStep::Restart;
                }

                uint32_t nextLevel = level;
                uint8_t nonMatchingKey;
                Prefix remainingPrefix;
                auto res = checkPrefixPessimistic(node, k, nextLevel, nonMatchingKey,
                                                  remainingPrefix, needRestart);
                if (needRestart) return ActiveStep::Restart;
                if (res == CheckPrefixPessimisticResult::NoMatch) {
                    if (!readParentForSmo()) return ActiveStep::Restart;
                    if (detail::activePrefixSplitPublish(
                            node, v, fr.parentNode, fr.parentVersion, fr.parentKey, fr.parentSlot,
                            k, level, nextLevel, nonMatchingKey, remainingPrefix,
                            key, value,
                            PoolAllocator{callbacks_.context, callbacks_.allocate},
                            needRestart)) {
                        return ActiveStep::Done;
                    }
                    return ActiveStep::Restart;
                }
                level = nextLevel;
                const uint8_t kb = k[level];

                N48 *n = static_cast<N48 *>(node);
                uint8_t idx = std::atomic_ref<const uint8_t>(n->childIndex[kb])
                                  .load(std::memory_order_relaxed);
                int foundIdx = -1;
                if (idx != N48::emptyMarker && idx != 49) {
                    foundIdx = idx;
                } else if (idx == 49) {
                    do {
                        _mm_pause();
                        idx = std::atomic_ref<const uint8_t>(n->childIndex[kb])
                                  .load(std::memory_order_relaxed);
                    } while (idx == 49);
                    if (idx == N48::emptyMarker) {
                        // The sentinel owner retracted its claim (D4):
                        // the byte is unclaimed again; re-traverse and
                        // claim it fresh instead of indexing slot 48.
                        return ActiveStep::Restart;
                    }
                    foundIdx = idx;
                } else {
                    for (;;) {
                        const uint32_t c = n->countLoadRelaxed();
                        if (c >= 48) {
                            if (!readParentForSmo()) return ActiveStep::Restart;
                            detail::ActiveDupOrphans orphans;
                            if (detail::activeGrowPublish(
                                    node, v, fr.parentNode, fr.parentVersion, fr.parentKey,
                                    fr.parentSlot, kb, key, value, level,
                                    PoolAllocator{callbacks_.context, callbacks_.allocate},
                                    needRestart, orphans)) {
                                for (std::uint32_t oi = 0; oi < orphans.count; ++oi) {
                                    #ifdef CHAT_DEBUG_LOSS
                                        std::fprintf(stderr, "[ORPHAN] key=%016lx\n",
                                            (unsigned long)orphans.items[oi].key);
                                    #endif
                                    insertActiveNoInline(orphans.items[oi].key,
                                                 orphans.items[oi].value);
                                }
                                return ActiveStep::Done;
                            }
                            return ActiveStep::Restart;
                        }
                        const uint32_t pos = n->countFetchAddRelaxed(1);
                        if (pos >= 48) {
                            if (!readParentForSmo()) return ActiveStep::Restart;
                            detail::ActiveDupOrphans orphans;
                            if (detail::activeGrowPublish(
                                    node, v, fr.parentNode, fr.parentVersion, fr.parentKey,
                                    fr.parentSlot, kb, key, value, level,
                                    PoolAllocator{callbacks_.context, callbacks_.allocate},
                                    needRestart, orphans)) {
                                for (std::uint32_t oi = 0; oi < orphans.count; ++oi) {
                                    #ifdef CHAT_DEBUG_LOSS
                                        std::fprintf(stderr, "[ORPHAN] key=%016lx\n",
                                            (unsigned long)orphans.items[oi].key);
                                    #endif
                                    insertActiveNoInline(orphans.items[oi].key,
                                                 orphans.items[oi].value);
                                }
                                return ActiveStep::Done;
                            }
                            return ActiveStep::Restart;
                        }
                        const uint8_t cur = __sync_val_compare_and_swap(
                            &n->childIndex[kb], N48::emptyMarker,
                            static_cast<uint8_t>(49));
                        if (cur == N48::emptyMarker) {
#ifndef CHAT_CSP_DISABLE
                            // D4: a grow holding the write lock drains
                            // live sentinels. If the node version changed
                            // since entry (a lock is held), retract the
                            // unpublished claim and restart; retracting a
                            // sentinel is safe because it was never
                            // reader-visible as Published.
                            node->checkOrRestart(v, needRestart);
                            if (needRestart) {
                                __sync_val_compare_and_swap(
                                    &n->childIndex[kb],
                                    static_cast<uint8_t>(49),
                                    N48::emptyMarker);
                                return ActiveStep::Restart;
                            }
#endif
                            InlineChildSlot expected = InlineChildSlot::null();
                            if (!slotCas(
                                    n->children[pos], expected,
                                    InlineChildSlot::encodeInlineLeaf(key, value))) {
                                return ActiveStep::Restart;
                            }
                            std::atomic_ref<uint8_t>(n->childIndex[kb])
                                .store(pos, std::memory_order_release);
                            // CSP-L: the sentinel claim passed the
                            // admission recheck above, and a grow drains
                            // live sentinels before copying, so this
                            // publication stays reachable; no post-check.
                            return ActiveStep::Done;
                        }
                        if (cur == 49) {
                            do {
                                _mm_pause();
                            } while (std::atomic_ref<const uint8_t>(n->childIndex[kb])
                                         .load(std::memory_order_relaxed) == 49);
                        }
                        foundIdx = std::atomic_ref<const uint8_t>(n->childIndex[kb])
                                       .load(std::memory_order_relaxed);
                        if (foundIdx == N48::emptyMarker) {
                            // The sentinel owner retracted its claim (D4);
                            // retry the claim loop for this byte.
                            continue;
                        }
                        break;
                    }
                }

                if (foundIdx >= 0) {
                    InlineChildSlot *slotPtr = detail::activeSlotAt(
                        node, static_cast<uint8_t>(foundIdx));
                    InlineChildSlot slot = loadSlotRelaxed(*slotPtr);
                    SlotKind sk = slot.kind();
                    if (__builtin_expect(sk != SlotKind::InlineLeaf &&
                                             sk != SlotKind::Internal,
                                         0)) {
                        int spins = 0;
                        do {
                            if (++spins > 100000) return ActiveStep::Restart;
                            _mm_pause();
                            slot = loadSlotRelaxed(*slotPtr);
                            sk = slot.kind();
                        } while (sk != SlotKind::InlineLeaf &&
                                 sk != SlotKind::Internal);
                    }
                    // Validate the optimistic read BEFORE classifying or
                    // decoding the slot: a concurrent leaf split publishes
                    // the replacement slot with storeSlotRelaxed (tag word
                    // first), so an unvalidated pair can tear as
                    // {Internal tag, stale second word} and decodeInternal
                    // would dereference a wild pointer. The version check
                    // turns the torn snapshot into a restart instead
                    // (InlineChildSlot.h reader discipline).
                    node->checkOrRestart(v, needRestart);
                    if (needRestart) return ActiveStep::Restart;
                    if (slot.kind() == SlotKind::Internal) {
                        fr.parentSlot = slotPtr;
                        fr.nextNode =
                            static_cast<N *>(slot.decodeInternal());
                        fr.nodeKey = kb;
                        fr.level = level + 1;
                        return ActiveStep::Descend;
                    }
                    const InlineLeaf leaf = slot.decodeInlineLeaf();
                    if (leaf.key == key) {
                        // D4 registration: a grow drains us before
                        // copying (CSP-L).
                        if (!node->registerMutationAdmission())
                            return ActiveStep::Restart;
                        InlineChildSlot expected = slot;
                        if (!slotCas(*slotPtr, expected,
                                            InlineChildSlot::encodeInlineLeaf(key, value))) {
                            node->deregisterMutationAdmission();
                            return ActiveStep::Restart;
                        }
                        node->deregisterMutationAdmission();
                        // CSP-L: registration lease; no post-check.
                        return ActiveStep::Done;
                    }
                    const uint32_t lvl = level + 1;
                    const Key8 leafKey = Key8::fromInt(leaf.key);
                    uint32_t prefixLength = 0;
                    while (lvl + prefixLength < Key8::length &&
                           leafKey[lvl + prefixLength] == k[lvl + prefixLength]) {
                        prefixLength++;
                    }
#ifdef CHAT_ARTPOOL_TESTING
                    if (lvl + prefixLength >= Key8::length) {
                        std::fprintf(stderr,
                            "[SPLIT-OOB] site=leafsplit-n48 lvl=%u existKey=%016llx newKey=%016llx nodeType=%d\n",
                            lvl, (unsigned long long)leaf.key,
                            (unsigned long long)key,
                            static_cast<int>(node->getType()));
                        std::abort();
                    }
#endif
                    N *n4 = detail::activeConstructNode(
                        detail::startLevel3AsN16Flag() &&
                                lvl + prefixLength == 3
                            ? NTypes::N16
                            : NTypes::N4,
                        &k.data[lvl], prefixLength,
                        PoolAllocator{callbacks_.context, callbacks_.allocate});
                    detail::activeNodeInsert(
                        n4, k[lvl + prefixLength],
                        InlineChildSlot::encodeInlineLeaf(key, value));
                    detail::activeNodeInsert(n4, leafKey[lvl + prefixLength], slot);
                    // D4 registration: the split publishes a new subtree
                    // into this node; a grow must drain us first, so the
                    // copy either sees the new Internal slot or we never
                    // publish (CSP-L).
                    if (!node->registerMutationAdmission())
                        return ActiveStep::Restart;
                    InlineChildSlot expected = slot;
                    if (!slotCas(*slotPtr, expected,
                                        InlineChildSlot::encodeInternal(n4))) {
                        node->deregisterMutationAdmission();
                        return ActiveStep::Restart;
                    }
                    node->deregisterMutationAdmission();
                    // CSP-L: registration lease; no post-check.
                    return ActiveStep::Done;
                }
                return ActiveStep::Restart;

    }

    Tree::ActiveStep Tree::insertActivePrefixedN256(
        N *node, std::uint64_t key, Value value, const Key8 &k,
        std::uint32_t level, ActiveFrame &fr) {
        bool needRestart = false;
        auto readParentForSmo = [&]() -> bool {
            if (fr.parentNode != nullptr &&
                !detail::activeIsLockFreeN256(fr.parentNode)) {
                bool nr = false;
                fr.parentVersion = fr.parentNode->readLockOrRestart(nr);
                if (nr) return false;
            }
            return true;
        };
                auto v = node->readLockOrRestart(needRestart);
                if (needRestart) return ActiveStep::Restart;
                // Incoming-edge validation for every parent type (D2):
                // a prefix split can re-parent this node under the parent
                // write lock, which the child-side version read alone
                // never observes; the single-word edge check catches it.
                if (detail::activeIncomingEdgeStale(fr.parentSlot, node)) {
                    return ActiveStep::Restart;
                }

                uint32_t nextLevel = level;
                uint8_t nonMatchingKey;
                Prefix remainingPrefix;
                auto res = checkPrefixPessimistic(node, k, nextLevel, nonMatchingKey,
                                                  remainingPrefix, needRestart);
                if (needRestart) return ActiveStep::Restart;
                if (res == CheckPrefixPessimisticResult::NoMatch) {
                    if (!readParentForSmo()) return ActiveStep::Restart;
                    if (detail::activePrefixSplitPublish(
                            node, v, fr.parentNode, fr.parentVersion, fr.parentKey, fr.parentSlot,
                            k, level, nextLevel, nonMatchingKey, remainingPrefix,
                            key, value,
                            PoolAllocator{callbacks_.context, callbacks_.allocate},
                            needRestart)) {
                        return ActiveStep::Done;
                    }
                    return ActiveStep::Restart;
                }
                level = nextLevel;
                uint8_t nodeKey = k[level];
                const InlineChildSlot slot = N::getChildSlot(nodeKey, node);
                node->checkOrRestart(v, needRestart);
                if (needRestart) return ActiveStep::Restart;

                if (slot.kind() == SlotKind::Null) {
                    if (fr.parentNode != nullptr && detail::activeIsLockFreeN256(fr.parentNode)) {
                        node->upgradeToWriteLockOrRestart(v, needRestart);
                        if (needRestart) return ActiveStep::Restart;
                        detail::WriteUnlockGuard nodeGuard(node);
                        if (!detail::activeRootFull(node)) {
                            detail::activeNodeInsert(
                                node, nodeKey,
                                InlineChildSlot::encodeInlineLeaf(key, value));
                            node->writeUnlock();
                            nodeGuard.dismiss();
                            return ActiveStep::Done;
                        }
                        detail::ActiveDupOrphans orphans;
                        N *bigger = detail::activeGrowInteriorNode(
                            node, nodeKey,
                            InlineChildSlot::encodeInlineLeaf(key, value),
                            level,
                            PoolAllocator{callbacks_.context, callbacks_.allocate},
                            orphans);
                        InlineChildSlot expected =
                            InlineChildSlot::encodeInternal(node);
                        if (!slotCas(
                                static_cast<N256 *>(fr.parentNode)->children[fr.parentKey],
                                expected, InlineChildSlot::encodeInternal(bigger))) {
                            return ActiveStep::Restart;
                        }
                        node->writeUnlockObsolete();
                        nodeGuard.dismiss();
                        for (std::uint32_t oi = 0; oi < orphans.count; ++oi) {
                            #ifdef CHAT_DEBUG_LOSS
                                std::fprintf(stderr, "[ORPHAN] key=%016lx\n",
                                    (unsigned long)orphans.items[oi].key);
                            #endif
                            insertActiveNoInline(orphans.items[oi].key,
                                         orphans.items[oi].value);
                        }
                        return ActiveStep::Done;
                    }
                    if (!readParentForSmo()) return ActiveStep::Restart;
                    N::insertAndUnlock(
                        node, v, fr.parentNode, fr.parentVersion, fr.parentKey, nodeKey,
                        InlineChildSlot::encodeInlineLeaf(key, value), needRestart,
                        PoolAllocator{callbacks_.context, callbacks_.allocate});
                    if (needRestart) return ActiveStep::Restart;
                    return ActiveStep::Done;
                }
                if (slot.kind() == SlotKind::InlineLeaf) {
                    const InlineLeaf leaf = slot.decodeInlineLeaf();
                    node->upgradeToWriteLockOrRestart(v, needRestart);
                    if (needRestart) return ActiveStep::Restart;
                    detail::WriteUnlockGuard nodeGuard(node);

                    if (leaf.key == key) {
                        N::change(node, k[level],
                                  InlineChildSlot::encodeInlineLeaf(key, value));
                        node->writeUnlock();
                        nodeGuard.dismiss();
                        return ActiveStep::Done;
                    }

                    level++;
                    const Key8 leafKey = Key8::fromInt(leaf.key);
                    uint32_t prefixLength = 0;
                    while (leafKey[level + prefixLength] == k[level + prefixLength]) {
                        prefixLength++;
                    }
                    const bool asN16 =
                        callbacks_.startLevel3AsN16 && level + prefixLength == 3;
                    void *raw = allocateNode(asN16 ? sizeof(N16) : sizeof(N4),
                                             asN16 ? alignof(N16) : alignof(N4));
                    if (raw == nullptr) {
                        throw std::bad_alloc();
                    }
                    N *n4 = asN16
                        ? static_cast<N *>(new(raw) N16(&k.data[level], prefixLength))
                        : static_cast<N *>(new(raw) N4(&k.data[level], prefixLength));
                    insertIntoNode(n4, k[level + prefixLength],
                                   InlineChildSlot::encodeInlineLeaf(key, value));
                    insertIntoNode(n4, leafKey[level + prefixLength], slot);
                    N::change(node, k[level - 1], InlineChildSlot::encodeInternal(n4));
                    node->writeUnlock();
                    nodeGuard.dismiss();
                    return ActiveStep::Done;
                }
                fr.parentSlot = detail::activeSlotAt(node, nodeKey);
                fr.nextNode = static_cast<N *>(slot.decodeInternal());
                fr.nodeKey = nodeKey;
                fr.level = level + 1;
                return ActiveStep::Descend;

    }

}  // namespace ARTPOOL_OLC
