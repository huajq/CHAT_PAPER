// Unified same-byte scan for N4/N16 small nodes (P2). One scan, three
// authority rules on top of it: readers and insertActive prefer the LAST
// full-key leaf, then the FIRST internal, then the FIRST leaf (hole-1
// semantics); the single-writer graft path only needs the FIRST byte-equal
// position. N16 keys are prefiltered with one cmpeq+movemask so slot loads
// happen only at byte-equal positions; N4 (at most 4 keys) stays scalar.
// Results are identical to the previous per-path scans by construction
// (candidates are visited in ascending position order).
#pragma once

#include "artpool_olc/N.h"

namespace ARTPOOL_OLC::detail {

    struct SmallNodeScan {
        int fullKeyLeafIdx = -1;
        int firstInternalIdx = -1;
        int firstLeafIdx = -1;
        int firstMatchIdx = -1;
        InlineChildSlot fullKeyLeaf = InlineChildSlot::null();
        InlineChildSlot firstInternal = InlineChildSlot::null();
    };

    template <bool kIsN4>
    inline SmallNodeScan scanSmallNode(const N *node, uint8_t fk,
                                       std::uint64_t key) {
        SmallNodeScan out;
        const uint8_t cap = kIsN4 ? 4 : 16;
        unsigned candidateBits = 0;
        if (kIsN4) {
            const N4 *n4 = static_cast<const N4 *>(node);
            const unsigned rawC = n4->countLoadRelaxed();
            const unsigned c = rawC > cap ? cap : rawC;
            for (unsigned i = 0; i < c; ++i) {
                if (n4->keys[i] == fk) candidateBits |= 1u << i;
            }
        } else {
            const N16 *n16 = static_cast<const N16 *>(node);
            const unsigned rawC = n16->countLoadRelaxed();
            const unsigned c = rawC > cap ? cap : rawC;
#ifdef CHAT_ABL_PLAIN_TREE
            for (unsigned i = 0; i < c; ++i) {
                if (n16->keys[i] == fk) candidateBits |= 1u << i;
            }
#else
            const __m128i cmp = _mm_cmpeq_epi8(
                _mm_set1_epi8(static_cast<char>(fk)),
                _mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(n16->keys)));
            const unsigned liveMask =
                (c >= 16) ? 0xFFFFu : ((1u << c) - 1u);
            candidateBits =
                static_cast<unsigned>(_mm_movemask_epi8(cmp)) & liveMask;
#endif
        }
        while (candidateBits != 0) {
            const unsigned i = kIsN4
                ? static_cast<unsigned>(__builtin_ctz(candidateBits))
                : N16::ctz(static_cast<uint16_t>(candidateBits));
            candidateBits &= candidateBits - 1;
            const InlineChildSlot slot = loadSlotRelaxed(
                kIsN4 ? static_cast<const N4 *>(node)->children[i]
                      : static_cast<const N16 *>(node)->children[i]);
            if (out.firstMatchIdx < 0) {
                out.firstMatchIdx = static_cast<int>(i);
            }
            if (slot.kind() == SlotKind::Internal) {
                if (out.firstInternalIdx < 0) {
                    out.firstInternalIdx = static_cast<int>(i);
                    out.firstInternal = slot;
                }
                continue;
            }
            if (slot.kind() == SlotKind::InlineLeaf) {
                if (out.firstLeafIdx < 0) {
                    out.firstLeafIdx = static_cast<int>(i);
                }
                if (slot.decodeInlineLeaf().key == key) {
                    out.fullKeyLeafIdx = static_cast<int>(i);
                    out.fullKeyLeaf = slot;
                }
            }
        }
        return out;
    }

    struct SmallNodeSlot {
        InlineChildSlot slot;
        const InlineChildSlot *addr = nullptr;
    };

    // Same authority rule as lookupSlotSmallNode, additionally returning the
    // ADDRESS of the chosen slot so the caller's incoming-edge guard can
    // degenerate to one atomic first-word compare instead of a second full
    // scan (the hole-2 guard used to re-run this entire scan per hop).
    inline SmallNodeSlot lookupSlotSmallNodeAddr(const N *node, uint8_t kb,
                                                 std::uint64_t key) {
        const bool isN4 = node->getType() == NTypes::N4;
        const uint8_t fk = isN4 ? kb : N16::flipSign(kb);
        const SmallNodeScan scan = isN4
            ? scanSmallNode<true>(node, fk, key)
            : scanSmallNode<false>(node, fk, key);
        auto addrOf = [&](int i) -> const InlineChildSlot * {
            return isN4
                ? &static_cast<const N4 *>(node)->children[i]
                : &static_cast<const N16 *>(node)->children[i];
        };
        if (scan.fullKeyLeafIdx >= 0) {
            return {scan.fullKeyLeaf, addrOf(scan.fullKeyLeafIdx)};
        }
        if (scan.firstInternalIdx >= 0) {
            return {scan.firstInternal, addrOf(scan.firstInternalIdx)};
        }
        return {InlineChildSlot::null(), nullptr};
    }

    // Reader authority rule (lookupValue/lookupValueStep): the last full-key
    // leaf wins; with no full-key match, the first Internal descends.
    inline InlineChildSlot lookupSlotSmallNode(const N *node, uint8_t kb,
                                               std::uint64_t key) {
        const bool isN4 = node->getType() == NTypes::N4;
        const uint8_t fk = isN4 ? kb : N16::flipSign(kb);
        const SmallNodeScan scan = isN4
            ? scanSmallNode<true>(node, fk, key)
            : scanSmallNode<false>(node, fk, key);
        if (scan.fullKeyLeafIdx >= 0) {
            return scan.fullKeyLeaf;
        }
        if (scan.firstInternalIdx >= 0) {
            return scan.firstInternal;
        }
        return InlineChildSlot::null();
    }

}  // namespace ARTPOOL_OLC::detail
