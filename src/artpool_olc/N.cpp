// Production node dispatch: OLC lock/version word handling and prefix
// handling; child dispatch carries InlineChildSlot values. Leaf-ness is a
// property of the 16-byte slot (SlotKind), not of a pointer, so there are no
// tagged-pointer leaf encode/decode helpers.

#include <assert.h>
#include "artpool_olc/MergeBreakdown.h"
#include <algorithm>
#include <new>

#include "artpool_olc/N.h"

namespace ARTPOOL_OLC {

    void N::setType(NTypes type) {
        typeVersionLockObsolete.store(
            initialVersion | convertTypeToVersion(type),
            std::memory_order_relaxed);
    }

    uint64_t N::convertTypeToVersion(NTypes type) {
        return (static_cast<uint64_t>(type) << typeShift);
    }

    NTypes N::getType() const {
        return static_cast<NTypes>(
            typeVersionLockObsolete.load(std::memory_order_relaxed) >> typeShift);
    }

    void N::writeLockOrRestart(bool &needRestart) {

        uint64_t version;
        version = readLockOrRestart(needRestart);
        if (needRestart) return;

        upgradeToWriteLockOrRestart(version, needRestart);
        if (needRestart) return;
    }

    void N::upgradeToWriteLockOrRestart(uint64_t &version, bool &needRestart) {
        mbdLocked();
        mbdLockUpgrade();
        if (typeVersionLockObsolete.compare_exchange_strong(
                version, version + lockBit, std::memory_order_acquire,
                std::memory_order_relaxed)) {
            version += lockBit;
        } else {
            needRestart = true;
        }
    }

    void N::writeUnlock() {
        const uint64_t lockedVersion =
            typeVersionLockObsolete.load(std::memory_order_relaxed);
        assert(isLocked(lockedVersion));
        typeVersionLockObsolete.store(
            lockedVersion + lockBit, std::memory_order_release);
    }

    InlineChildSlot N::getAnyChildSlot(const N *node) {
        switch (node->getType()) {
            case NTypes::N4: {
                auto n = static_cast<const N4 *>(node);
                return n->getAnyChild();
            }
            case NTypes::N16: {
                auto n = static_cast<const N16 *>(node);
                return n->getAnyChild();
            }
            case NTypes::N48: {
                auto n = static_cast<const N48 *>(node);
                return n->getAnyChild();
            }
            case NTypes::N256: {
                auto n = static_cast<const N256 *>(node);
                return n->getAnyChild();
            }
        }
        assert(false);
        __builtin_unreachable();
    }

    bool N::change(N *node, uint8_t key, InlineChildSlot val) {
        switch (node->getType()) {
            case NTypes::N4: {
                auto n = static_cast<N4 *>(node);
                return n->change(key, val);
            }
            case NTypes::N16: {
                auto n = static_cast<N16 *>(node);
                return n->change(key, val);
            }
            case NTypes::N48: {
                auto n = static_cast<N48 *>(node);
                return n->change(key, val);
            }
            case NTypes::N256: {
                auto n = static_cast<N256 *>(node);
                return n->change(key, val);
            }
        }
        assert(false);
        __builtin_unreachable();
    }

    void N::removeChild(N *node, uint8_t key) {
        switch (node->getType()) {
            case NTypes::N4:
                static_cast<N4 *>(node)->remove(key);
                return;
            case NTypes::N16:
                static_cast<N16 *>(node)->remove(key);
                return;
            case NTypes::N48:
                static_cast<N48 *>(node)->remove(key);
                return;
            case NTypes::N256:
                static_cast<N256 *>(node)->remove(key);
                return;
        }
        assert(false);
        __builtin_unreachable();
    }

    template <typename curN, typename biggerN>
    void N::insertGrow(curN *n, uint64_t v, N *parentNode, uint64_t parentVersion,
                       uint8_t keyParent, uint8_t key, InlineChildSlot val,
                       bool &needRestart, const PoolAllocator &poolAllocator) {
        if (!n->isFull()) {
            if (parentNode != nullptr) {
                parentNode->readUnlockOrRestart(parentVersion, needRestart);
                if (needRestart) return;
            }
            n->upgradeToWriteLockOrRestart(v, needRestart);
            if (needRestart) return;
            n->insert(key, val);
            n->writeUnlock();
            return;
        }

        parentNode->upgradeToWriteLockOrRestart(parentVersion, needRestart);
        if (needRestart) return;
        // Guards unwind child-then-parent if the pool allocation or the
        // placement construction below fails (Task 6B-2).
        detail::WriteUnlockGuard parentGuard(parentNode);

        n->upgradeToWriteLockOrRestart(v, needRestart);
        if (needRestart) return;
        detail::WriteUnlockGuard nodeGuard(n);

        void *raw = poolAllocator(sizeof(biggerN), alignof(biggerN));
        if (raw == nullptr) {
            throw std::bad_alloc();
        }
        auto nBig = new(raw) biggerN(n->getPrefix(), n->getPrefixLength());
        n->copyTo(nBig);
        nBig->insert(key, val);

        N::change(parentNode, keyParent, InlineChildSlot::encodeInternal(nBig));

        n->writeUnlockObsolete();
        nodeGuard.dismiss();
        parentNode->writeUnlock();
        parentGuard.dismiss();
    }

    void N::insertAndUnlock(N *node, uint64_t v, N *parentNode,
                            uint64_t parentVersion, uint8_t keyParent,
                            uint8_t key, InlineChildSlot val, bool &needRestart,
                            const PoolAllocator &poolAllocator) {
        switch (node->getType()) {
            case NTypes::N4: {
                auto n = static_cast<N4 *>(node);
                insertGrow<N4, N16>(n, v, parentNode, parentVersion,
                                    keyParent, key, val, needRestart,
                                    poolAllocator);
                break;
            }
            case NTypes::N16: {
                auto n = static_cast<N16 *>(node);
                insertGrow<N16, N48>(n, v, parentNode, parentVersion,
                                     keyParent, key, val, needRestart,
                                     poolAllocator);
                break;
            }
            case NTypes::N48: {
                auto n = static_cast<N48 *>(node);
                insertGrow<N48, N256>(n, v, parentNode, parentVersion,
                                      keyParent, key, val, needRestart,
                                      poolAllocator);
                break;
            }
            case NTypes::N256: {
                auto n = static_cast<N256 *>(node);
                insertGrow<N256, N256>(n, v, parentNode, parentVersion,
                                       keyParent, key, val, needRestart,
                                       poolAllocator);
                break;
            }
        }
    }

    template<typename curN, typename smallerN>
    void N::removeAndShrink(curN *n, uint64_t v, N *parentNode, uint64_t parentVersion,
                            uint8_t keyParent, uint8_t key, bool &needRestart,
                            const PoolAllocator &poolAllocator) {
        if (!n->isUnderfull() || parentNode == nullptr) {
            if (parentNode != nullptr) {
                parentNode->readUnlockOrRestart(parentVersion, needRestart);
                if (needRestart) return;
            }
            n->upgradeToWriteLockOrRestart(v, needRestart);
            if (needRestart) return;

            n->remove(key);
            n->writeUnlock();
            return;
        }
        parentNode->upgradeToWriteLockOrRestart(parentVersion, needRestart);
        if (needRestart) return;
        // Guards unwind child-then-parent if the pool allocation or the
        // placement construction below fails (Task 6B-2).
        detail::WriteUnlockGuard parentGuard(parentNode);

        n->upgradeToWriteLockOrRestart(v, needRestart);
        if (needRestart) return;
        detail::WriteUnlockGuard nodeGuard(n);

        void *raw = poolAllocator(sizeof(smallerN), alignof(smallerN));
        if (raw == nullptr) {
            throw std::bad_alloc();
        }
        auto nSmall = new(raw) smallerN(n->getPrefix(), n->getPrefixLength());
        n->copyTo(nSmall);
        nSmall->remove(key);
        N::change(parentNode, keyParent, InlineChildSlot::encodeInternal(nSmall));

        // Both old and replacement non-root nodes belong to the arena. The old
        // node becomes unreachable and is reclaimed only with the whole pool.
        n->writeUnlockObsolete();
        nodeGuard.dismiss();
        parentNode->writeUnlock();
        parentGuard.dismiss();
    }

    void N::removeAndUnlock(N *node, uint64_t v, uint8_t key, N *parentNode,
                            uint64_t parentVersion, uint8_t keyParent,
                            bool &needRestart, const PoolAllocator &poolAllocator) {
        switch (node->getType()) {
            case NTypes::N4: {
                auto n = static_cast<N4 *>(node);
                removeAndShrink<N4, N4>(n, v, parentNode, parentVersion, keyParent, key,
                                        needRestart, poolAllocator);
                break;
            }
            case NTypes::N16: {
                auto n = static_cast<N16 *>(node);
                removeAndShrink<N16, N4>(n, v, parentNode, parentVersion, keyParent, key,
                                         needRestart, poolAllocator);
                break;
            }
            case NTypes::N48: {
                auto n = static_cast<N48 *>(node);
                removeAndShrink<N48, N16>(n, v, parentNode, parentVersion, keyParent, key,
                                          needRestart, poolAllocator);
                break;
            }
            case NTypes::N256: {
                auto n = static_cast<N256 *>(node);
                removeAndShrink<N256, N48>(n, v, parentNode, parentVersion, keyParent, key,
                                           needRestart, poolAllocator);
                break;
            }
        }
    }

    bool N::isLocked(uint64_t version) {
        return (version & lockBit) != 0;
    }

    uint64_t N::readLockOrRestart(bool &needRestart) const {
        const uint64_t version =
            typeVersionLockObsolete.load(std::memory_order_acquire);
        if (isLocked(version) || isObsolete(version)) {
            needRestart = true;
        }
        return version;
    }

    bool N::isObsolete(uint64_t version) {
        return (version & obsoleteBit) != 0;
    }

    void N::checkOrRestart(uint64_t startRead, bool &needRestart) const {
        readUnlockOrRestart(startRead, needRestart);
    }

    void N::readUnlockOrRestart(uint64_t startRead, bool &needRestart) const {
        needRestart =
            (startRead != typeVersionLockObsolete.load(std::memory_order_acquire));
    }

    uint32_t N::getPrefixLength() const {
        return prefixLengthLoad();
    }

    bool N::hasPrefix() const {
        return prefixLengthLoad() > 0;
    }

    uint32_t N::getCount() const {
        if (getType() == NTypes::N256) {
            // N256 keeps an exact 16-bit child count; the shared 8-bit count
            // would wrap at 256 children (Task 6B-3).
            return static_cast<const N256 *>(this)->getCountN256();
        }
        return countLoadRelaxed();
    }

    const uint8_t *N::getPrefix() const {
        return prefix;
    }

    void N::setPrefix(const uint8_t *prefix, uint32_t length) {
        if (length > 0) {
            memcpy(this->prefix, prefix, std::min(length, maxStoredPrefixLength));
            setPrefixLength(length);
        } else {
            setPrefixLength(0);
        }
    }

    void N::addPrefixBefore(N *node, uint8_t key) {
        uint32_t prefixCopyCount = std::min(maxStoredPrefixLength, node->getPrefixLength() + 1);
        memmove(this->prefix + prefixCopyCount, this->prefix,
                std::min(this->getPrefixLength(), maxStoredPrefixLength - prefixCopyCount));
        memcpy(this->prefix, node->prefix, std::min(prefixCopyCount, node->getPrefixLength()));
        if (node->getPrefixLength() < maxStoredPrefixLength) {
            this->prefix[prefixCopyCount - 1] = key;
        }
        setPrefixLength(prefixLengthLoad() + node->getPrefixLength() + 1);
    }

    std::tuple<InlineChildSlot, uint8_t> N::getSecondChild(N *node, const uint8_t key) {
        switch (node->getType()) {
            case NTypes::N4: {
                auto n = static_cast<N4 *>(node);
                return n->getSecondChild(key);
            }
            default: {
                assert(false);
                __builtin_unreachable();
            }
        }
    }

    void N::deleteNode(N *node) {
        // Inline leaves are not N* and can never reach this.
        switch (node->getType()) {
            case NTypes::N4: {
                auto n = static_cast<N4 *>(node);
                delete n;
                return;
            }
            case NTypes::N16: {
                auto n = static_cast<N16 *>(node);
                delete n;
                return;
            }
            case NTypes::N48: {
                auto n = static_cast<N48 *>(node);
                delete n;
                return;
            }
            case NTypes::N256: {
                auto n = static_cast<N256 *>(node);
                delete n;
                return;
            }
        }
        delete node;
    }

    std::int64_t N::getAnyChildKey(const N *n, bool &needRestart) {
        const N *nextNode = n;

        while (true) {
            const N *node = nextNode;
            auto v = node->readLockOrRestart(needRestart);
            if (needRestart) return 0;

            // Snapshot the slot words with the atomic helpers, then validate
            // the node version before classifying the snapshot: a torn read
            // always fails validation.
            const InlineChildSlot slot = getAnyChildSlot(node);
            node->readUnlockOrRestart(v, needRestart);
            if (needRestart) return 0;

            assert(slot.kind() != SlotKind::Null);
            if (slot.kind() == SlotKind::InlineLeaf) {
                return slot.inlineLeafKey();
            }
            nextNode = static_cast<const N *>(slot.decodeInternal());
        }
    }

    uint64_t N::getChildren(const N *node, uint8_t start, uint8_t end,
                            std::tuple<uint8_t, InlineChildSlot> children[],
                            uint32_t &childrenCount) {
        switch (node->getType()) {
            case NTypes::N4: {
                auto n = static_cast<const N4 *>(node);
                return n->getChildren(start, end, children, childrenCount);
            }
            case NTypes::N16: {
                auto n = static_cast<const N16 *>(node);
                return n->getChildren(start, end, children, childrenCount);
            }
            case NTypes::N48: {
                auto n = static_cast<const N48 *>(node);
                return n->getChildren(start, end, children, childrenCount);
            }
            case NTypes::N256: {
                auto n = static_cast<const N256 *>(node);
                return n->getChildren(start, end, children, childrenCount);
            }
        }
        assert(false);
        __builtin_unreachable();
    }
}
