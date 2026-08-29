// Production N48 over InlineChildSlot children. The childIndex indirection is
// unchanged; the children array carries 16-byte InlineChildSlot values and
// remove() clears both slot words. Every access to a slot stored in the node
// goes through loadSlotRelaxed/storeSlotRelaxed (b1-kv Task 2): writers hold
// the node write lock, readers validate the node version before decoding a
// snapshot.

#include <immintrin.h>
#include <assert.h>
#include <algorithm>

#include "artpool_olc/N.h"

namespace ARTPOOL_OLC {

    bool N48::isFull() const {
        return countLoadRelaxed() == 48;
    }

    bool N48::isUnderfull() const {
        return countLoadRelaxed() == 12;
    }

    void N48::insert(uint8_t key, InlineChildSlot slot) {
        unsigned pos = countLoadRelaxed();
        if (loadSlotRelaxed(children[pos]) != InlineChildSlot::null()) {
            for (pos = 0;
                 loadSlotRelaxed(children[pos]) != InlineChildSlot::null();
                 pos++);
        }
        storeSlotRelaxed(children[pos], slot);
        childIndex[key] = (uint8_t) pos;
        (void)countBumpSingleWriter();
    }

    template<class NODE>
    void N48::copyTo(NODE *n) const {
        for (unsigned i = 0; i < 256; i++) {
            if (childIndex[i] != emptyMarker) {
                n->insert(i, loadSlotRelaxed(children[childIndex[i]]));
            }
        }
    }

    bool N48::change(uint8_t key,
                                            InlineChildSlot val) {
        storeSlotRelaxed(children[childIndex[key]], val);
        return true;
    }

    InlineChildSlot N48::getChild(const uint8_t k) const {
        // Optimistic single-slot read; the caller re-validates the version.
        // The active write path reserves a claimed byte with the sentinel
        // 49 before publishing its slot: a brief bounded wait lets the
        // publication land; if it has not, the insert is simply not visible
        // yet and reporting a miss is linearizable.
        uint8_t idx = childIndex[k];
        // The claimer always publishes within a few cycles (it never blocks
        // holding the marker), so an unbounded wait is safe; a bounded wait
        // would report a spurious miss for a key mid-installation.
        while (idx == 49) {
            _mm_pause();
            idx = childIndex[k];
        }
        if (idx == emptyMarker) {
            return InlineChildSlot::null();
        }
        return loadSlotRelaxed(children[idx]);
    }

    void N48::remove(uint8_t k) {
        assert(childIndex[k] != emptyMarker);
        storeSlotRelaxed(children[childIndex[k]], InlineChildSlot::null());
        childIndex[k] = emptyMarker;
        metaAdmission.fetch_sub(admissionCountUnit, std::memory_order_relaxed);
        assert(getChild(k) == InlineChildSlot::null());
    }

    InlineChildSlot N48::getAnyChild() const {
        InlineChildSlot anyChild = InlineChildSlot::null();
        for (unsigned i = 0; i < 256; i++) {
            if (childIndex[i] != emptyMarker) {
                const InlineChildSlot child =
                    loadSlotRelaxed(children[childIndex[i]]);
                if (child.kind() == SlotKind::InlineLeaf) {
                    return child;
                } else {
                    anyChild = child;
                };
            }
        }
        return anyChild;
    }

    uint64_t N48::getChildren(
        uint8_t start, uint8_t end,
        std::tuple<uint8_t, InlineChildSlot> *&children,
        uint32_t &childrenCount) const {
        restart:
        bool needRestart = false;
        uint64_t v;
        v = readLockOrRestart(needRestart);
        if (needRestart) goto restart;
        childrenCount = 0;
        for (unsigned i = start; i <= end; i++) {
            if (this->childIndex[i] != emptyMarker) {
                children[childrenCount] = std::make_tuple(
                    i, loadSlotRelaxed(this->children[this->childIndex[i]]));
                childrenCount++;
            }
        }
        readUnlockOrRestart(v, needRestart);
        if (needRestart) goto restart;
        return v;
    }

    template void N48::copyTo<N16>(N16 *n) const;
    template void N48::copyTo<N256>(N256 *n) const;
}
