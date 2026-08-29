// Production N16 over InlineChildSlot children. Keys are stored flipped via
// flipSign and kept in insertion order: insert appends at count and remove
// swap-deletes with the last entry, so the physical key order is not
// sorted. The SSE key search in getChildPos is unchanged. getChildren
// unflips keys for unsigned comparison, sorts the matched one-byte indexes
// with a local insertion sort, and emits tuples in unsigned ascending key
// order within one validated version window. The children array carries
// 16-byte InlineChildSlot values. Every access to a slot stored in the node
// goes through loadSlotRelaxed/storeSlotRelaxed (b1-kv Task 2): writers
// hold the node write lock, readers validate the node version before
// decoding a snapshot.

#include <assert.h>
#include <algorithm>
#include <array>
#include <emmintrin.h> // x86 SSE intrinsics

#include "artpool_olc/N.h"

namespace ARTPOOL_OLC {

    bool N16::isFull() const {
        return countLoadRelaxed() == 16;
    }

    bool N16::isUnderfull() const {
        return countLoadRelaxed() == 3;
    }

    void N16::insert(uint8_t key, InlineChildSlot slot) {
        const unsigned pos = countLoadRelaxed();
        keys[pos] = flipSign(key);
        storeSlotRelaxed(children[pos], slot);
        (void)countBumpSingleWriter();
    }

    template<class NODE>
    void N16::copyTo(NODE *n) const {
        const uint32_t nCount = countLoadRelaxed();
        for (unsigned i = 0; i < nCount; i++) {
            n->insert(flipSign(keys[i]), loadSlotRelaxed(children[i]));
        }
    }

    bool N16::change(uint8_t key,
                                            InlineChildSlot val) {
        InlineChildSlot *childPos = const_cast<InlineChildSlot *>(getChildPos(key));
        assert(childPos != nullptr);
        storeSlotRelaxed(*childPos, val);
        return true;
    }

    // Returns the ADDRESS of the matching slot without reading it; loads and
    // stores through the returned pointer go through the slot helpers. The
    // SIMD keys[] read is an optimistic node-data read: the caller re-validates
    // the node version before classifying the result, so a raced snapshot
    // restarts. The version re-check outside this function is the correctness
    // guard; this leaf is TSan-suppressed.
    const InlineChildSlot *N16::getChildPos(
        const uint8_t k) const {
#ifdef CHAT_ABL_PLAIN_TREE
        unsigned plainCount = countLoadRelaxed();
        if (plainCount > 16) plainCount = 16;
        for (unsigned i = 0; i < plainCount; ++i) {
            if (keys[i] == flipSign(k)) return &children[i];
        }
        return nullptr;
#else
        const __m128i cmp = _mm_cmpeq_epi8(
            _mm_set1_epi8(flipSign(k)),
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(keys)));
        // Clamp against active-path append over-bumps (a racing claim can
        // leave the count above 16; unclaimed entries are unpublished).
        unsigned nCount = countLoadRelaxed();
        if (nCount > 16) nCount = 16;
        const unsigned liveMask = nCount == 16
            ? 0xFFFFu
            : ((1u << static_cast<unsigned>(nCount)) - 1u);
        const unsigned bitfield =
            static_cast<unsigned>(_mm_movemask_epi8(cmp)) & liveMask;
        return bitfield ? &children[ctz(static_cast<uint16_t>(bitfield))] : nullptr;
#endif
    }

    InlineChildSlot N16::getChild(const uint8_t k) const {
        const InlineChildSlot *childPos = getChildPos(k);
        if (childPos == nullptr) {
            return InlineChildSlot::null();
        } else {
            return loadSlotRelaxed(*childPos);
        }
    }

    void N16::remove(uint8_t k) {
        const InlineChildSlot *found = getChildPos(k);
        assert(found != nullptr);
        const unsigned i = static_cast<unsigned>(found - children);
        const unsigned nCount = countLoadRelaxed();
        const unsigned last = nCount - 1;
        if (i != last) {
            const InlineChildSlot lastSlot = loadSlotRelaxed(children[last]);
            keys[i] = keys[last];
            storeSlotRelaxed(children[i], lastSlot);
        }
        metaAdmission.fetch_sub(admissionCountUnit, std::memory_order_relaxed);
        assert(getChild(k) == InlineChildSlot::null());
    }

    InlineChildSlot N16::getAnyChild() const {
        const uint32_t nCount = countLoadRelaxed();
        for (int i = 0; i < nCount; ++i) {
            const InlineChildSlot child = loadSlotRelaxed(children[i]);
            if (child.kind() == SlotKind::InlineLeaf) {
                return child;
            }
        }
        return loadSlotRelaxed(children[0]);
    }

    uint64_t N16::getChildren(
        uint8_t start, uint8_t end,
        std::tuple<uint8_t, InlineChildSlot> *&out,
        uint32_t &childrenCount) const {
    restart:
        bool needRestart = false;
        const uint64_t version = readLockOrRestart(needRestart);
        if (needRestart) goto restart;
        // Optimistic node-data read window (keys[]/count are unversioned); the
        // version check below is the correctness guard.
        unsigned snapshotCount = countLoadRelaxed();
        if (snapshotCount > 16) snapshotCount = 16;  // active-path over-bump
        std::array<uint8_t, 16> indexes{};
        std::array<uint8_t, 16> rawKeys{};
        std::array<InlineChildSlot, 16> slots{};
        unsigned matched = 0;
        if (start <= end) {
            for (unsigned i = 0; i < snapshotCount; ++i) {
                const uint8_t key = flipSign(keys[i]);
                if (key < start || key > end) continue;
                indexes[matched++] = static_cast<uint8_t>(i);
                rawKeys[i] = key;
                slots[i] = loadSlotRelaxed(this->children[i]);
            }
        }
        for (unsigned i = 1; i < matched; ++i) {
            const uint8_t index = indexes[i];
            unsigned j = i;
            while (j > 0 && rawKeys[indexes[j - 1]] > rawKeys[index]) {
                indexes[j] = indexes[j - 1];
                --j;
            }
            indexes[j] = index;
        }
        for (unsigned i = 0; i < matched; ++i) {
            const uint8_t index = indexes[i];
            out[i] = std::make_tuple(rawKeys[index], slots[index]);
        }
        readUnlockOrRestart(version, needRestart);
        if (needRestart) goto restart;
        childrenCount = matched;
        return version;
    }

    template void N16::copyTo<N4>(N4 *n) const;
    template void N16::copyTo<N48>(N48 *n) const;
}
