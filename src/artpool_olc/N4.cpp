// Production N4 over InlineChildSlot children. Keys are kept in insertion
// order: insert appends at count and remove swap-deletes with the last
// entry, so the physical key order is not sorted. getChildren filters the
// requested range, sorts the matched one-byte indexes by key with a local
// insertion sort, and emits tuples in unsigned ascending key order within
// one validated version window. The children array carries 16-byte
// InlineChildSlot values. Every access to a slot stored in the node goes
// through loadSlotRelaxed/storeSlotRelaxed (b1-kv Task 2): writers hold the
// node write lock, readers validate the node version before decoding a
// snapshot.

#include <assert.h>
#include <algorithm>
#include <array>

#include "artpool_olc/N.h"

namespace ARTPOOL_OLC {

    bool N4::isFull() const {
        return countLoadRelaxed() == 4;
    }

    bool N4::isUnderfull() const {
        return false;
    }

    void N4::insert(uint8_t key, InlineChildSlot slot) {
        const unsigned pos = countLoadRelaxed();
        keys[pos] = key;
        storeSlotRelaxed(children[pos], slot);
        (void)countBumpSingleWriter();
    }

    template<class NODE>
    void N4::copyTo(NODE *n) const {
        const uint32_t nCount = countLoadRelaxed();
        for (uint32_t i = 0; i < nCount; ++i) {
            n->insert(keys[i], loadSlotRelaxed(children[i]));
        }
    }

    bool N4::change(uint8_t key, InlineChildSlot val) {
        const uint32_t nCount = countLoadRelaxed();
        for (uint32_t i = 0; i < nCount; ++i) {
            if (keys[i] == key) {
                storeSlotRelaxed(children[i], val);
                return true;
            }
        }
        assert(false);
        __builtin_unreachable();
    }

    InlineChildSlot N4::getChild(const uint8_t k) const {
        // Single-slot optimistic read: the caller re-validates the node
        // version before classifying the result (see the N.h contract), so
        // the plain keys[] access races only with a writer that a subsequent
        // version check would reject. The version re-check outside this
        // function is the correctness guard; this leaf is TSan-suppressed.
        // Clamp against active-path append over-bumps (racing fetch_add
        // claims that never publish can leave the count above capacity).
        uint32_t nCount = countLoadRelaxed();
        if (nCount > 4) nCount = 4;
        for (uint32_t i = 0; i < nCount; ++i) {
            if (keys[i] == k) {
                return loadSlotRelaxed(children[i]);
            }
        }
        return InlineChildSlot::null();
    }

    void N4::remove(uint8_t k) {
        const uint32_t nCount = countLoadRelaxed();
        for (unsigned i = 0; i < nCount; ++i) {
            if (keys[i] != k) continue;
            const unsigned last = nCount - 1;
            if (i != last) {
                const InlineChildSlot lastSlot = loadSlotRelaxed(children[last]);
                keys[i] = keys[last];
                storeSlotRelaxed(children[i], lastSlot);
            }
            metaAdmission.fetch_sub(admissionCountUnit, std::memory_order_relaxed);
            return;
        }
    }

    InlineChildSlot N4::getAnyChild() const {
        const uint32_t nCount = countLoadRelaxed();
        InlineChildSlot anyChild = InlineChildSlot::null();
        for (uint32_t i = 0; i < nCount; ++i) {
            const InlineChildSlot child = loadSlotRelaxed(children[i]);
            if (child.kind() == SlotKind::InlineLeaf) {
                return child;
            } else {
                anyChild = child;
            }
        }
        return anyChild;
    }

    std::tuple<InlineChildSlot, uint8_t>
    N4::getSecondChild(const uint8_t key) const {
        const uint32_t nCount = countLoadRelaxed();
        for (uint32_t i = 0; i < nCount; ++i) {
            if (keys[i] != key) {
                return std::make_tuple(loadSlotRelaxed(children[i]), keys[i]);
            }
        }
        return std::make_tuple(InlineChildSlot::null(), 0);
    }

    uint64_t N4::getChildren(
        uint8_t start, uint8_t end,
        std::tuple<uint8_t, InlineChildSlot> *&out,
        uint32_t &childrenCount) const {
    restart:
        bool needRestart = false;
        const uint64_t version = readLockOrRestart(needRestart);
        if (needRestart) goto restart;
        // Optimistic node-data read window: keys[]/count are unversioned, so
        // the walk is TSan-suppressed; the version check below is the actual
        // correctness guard.
        unsigned snapshotCount = countLoadRelaxed();
        if (snapshotCount > 4) snapshotCount = 4;  // active-path over-bump
        std::array<uint8_t, 4> indexes{};
        std::array<InlineChildSlot, 4> slots{};
        unsigned matched = 0;
        if (start <= end) {
            for (unsigned i = 0; i < snapshotCount; ++i) {
                const uint8_t key = keys[i];
                if (key < start || key > end) continue;
                indexes[matched] = static_cast<uint8_t>(i);
                slots[i] = loadSlotRelaxed(this->children[i]);
                ++matched;
            }
        }
        for (unsigned i = 1; i < matched; ++i) {
            const uint8_t index = indexes[i];
            unsigned j = i;
            while (j > 0 && keys[indexes[j - 1]] > keys[index]) {
                indexes[j] = indexes[j - 1];
                --j;
            }
            indexes[j] = index;
        }
        for (unsigned i = 0; i < matched; ++i) {
            const uint8_t index = indexes[i];
            out[i] = std::make_tuple(keys[index], slots[index]);
        }
        readUnlockOrRestart(version, needRestart);
        if (needRestart) goto restart;
        childrenCount = matched;
        return version;
    }

    template void N4::copyTo<N4>(N4 *n) const;
    template void N4::copyTo<N16>(N16 *n) const;
}
