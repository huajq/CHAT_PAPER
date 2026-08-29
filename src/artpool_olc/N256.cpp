// Production N256 over InlineChildSlot children. The exact 16-bit child count
// (Task 6B-3) is kept; the children array carries 16-byte InlineChildSlot
// values and remove() clears both slot words. Every access to a slot stored
// in the node goes through loadSlotRelaxed/storeSlotRelaxed (b1-kv Task 2):
// writers hold the node write lock, readers validate the node version before
// decoding a snapshot.

#include <assert.h>
#include <algorithm>

#include "artpool_olc/N.h"

namespace ARTPOOL_OLC {

    bool N256::isFull() const {
        return false;
    }

    bool N256::isUnderfull() const {
        return exactCount.load(std::memory_order_relaxed) == 37;
    }

    void N256::insert(uint8_t key, InlineChildSlot val) {
        storeSlotRelaxed(children[key], val);
        exactCount.store(exactCount.load(std::memory_order_relaxed) + 1,
                         std::memory_order_relaxed);
    }

    template<class NODE>
    void N256::copyTo(NODE *n) const {
        for (int i = 0; i < 256; ++i) {
            const InlineChildSlot child = loadSlotRelaxed(children[i]);
            if (child != InlineChildSlot::null()) {
                n->insert(i, child);
            }
        }
    }

    bool N256::change(uint8_t key, InlineChildSlot n) {
        // buildBalancedTree populates fresh nodes through change(); keep the
        // exact count correct for both add (slot was empty) and replace.
        if (loadSlotRelaxed(children[key]) == InlineChildSlot::null() &&
            n != InlineChildSlot::null()) {
            exactCount.fetch_add(1, std::memory_order_relaxed);
        }
        storeSlotRelaxed(children[key], n);
        return true;
    }

    InlineChildSlot N256::getChild(const uint8_t k) const {
        return loadSlotRelaxed(children[k]);
    }

    void N256::remove(uint8_t k) {
        storeSlotRelaxed(children[k], InlineChildSlot::null());
        exactCount.store(exactCount.load(std::memory_order_relaxed) - 1,
                         std::memory_order_relaxed);
    }

    InlineChildSlot N256::getAnyChild() const {
        InlineChildSlot anyChild = InlineChildSlot::null();
        for (uint64_t i = 0; i < 256; ++i) {
            const InlineChildSlot child = loadSlotRelaxed(children[i]);
            if (child != InlineChildSlot::null()) {
                if (child.kind() == SlotKind::InlineLeaf) {
                    return child;
                } else {
                    anyChild = child;
                }
            }
        }
        return anyChild;
    }

    uint64_t N256::getChildren(uint8_t start, uint8_t end,
                               std::tuple<uint8_t, InlineChildSlot> *&children,
                               uint32_t &childrenCount) const {
        restart:
        bool needRestart = false;
        uint64_t v;
        v = readLockOrRestart(needRestart);
        if (needRestart) goto restart;
        childrenCount = 0;
        for (unsigned i = start; i <= end; i++) {
            const InlineChildSlot child = loadSlotRelaxed(this->children[i]);
            if (child != InlineChildSlot::null()) {
                children[childrenCount] = std::make_tuple(i, child);
                childrenCount++;
            }
        }
        readUnlockOrRestart(v, needRestart);
        if (needRestart) goto restart;
        return v;
    }

    template void N256::copyTo<N48>(N48 *n) const;
    template void N256::copyTo<N256>(N256 *n) const;
}
